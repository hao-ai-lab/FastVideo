# SPDX-License-Identifier: Apache-2.0
"""The part of a LoRA adapter that is not a low-rank product.

A LoRA states a weight delta as ``B @ A``, which needs the base checkpoint to contain the parameter and the delta to
be low rank. Distilled video checkpoints break both, so two whole-tensor payloads cover the gap (the weight/bias
spellings follow ComfyUI; the ``*_param`` spellings extend them to standalone FastVideo parameters):

``<module>.diff`` / ``<module>.diff_b`` / ``<parameter>.diff_param``
    An exact additive delta for a parameter the base model has.

``<module>.set_weight`` / ``<parameter>.set_param``
    A whole parameter the base model does not carry, such as MiniMax H3's VSA ``to_gate_compress``, which
    :func:`load_model_from_full_model_state_dict` otherwise zero-initializes.

Both are applied to the *unsharded* tensor while the checkpoint is streaming in. That ordering is not a preference:
``maybe_load_fsdp_model`` shards the model on the meta device before any weight is read, so there is no earlier window,
and patching afterwards would mean gathering and redistributing every affected parameter one at a time.

The adapter therefore has to be known when the transformer loads. Swapping to a different adapter later goes through
:meth:`LoRAPipeline.set_lora_adapter`, which handles the low-rank half only.
"""
from __future__ import annotations

import math
import os
import re
from collections.abc import Callable
from typing import Any

import torch
from safetensors import safe_open

from fastvideo.logger import init_logger

logger = init_logger(__name__)

# Suffix -> the parameter suffix it targets. An empty target suffix preserves the
# full parameter name for standalone nn.Parameters. Ordered longest-first so the
# generic spellings are tested before the shorter weight/bias spellings.
ADDITIVE_SUFFIXES: dict[str, str] = {".diff_param": "", ".diff_b": ".bias", ".diff": ".weight"}
REPLACEMENT_SUFFIXES: dict[str, str] = {".set_weight": ".weight", ".set_param": ""}

_SKIP_LOW_RANK_SUFFIXES = (*ADDITIVE_SUFFIXES, *REPLACEMENT_SUFFIXES, ".dora_scale")
# PEFT writes ``.lora_A.weight`` and interposes a non-default adapter's name (``.lora_A.default.weight``); kohya and
# ComfyUI write ``.lora_down.weight`` with a bare ``.alpha``.
_ADAPTER_NAME_INFIX = re.compile(r"\.(lora_[AB])\.[^.]+\.weight$")
_LOW_RANK_ALIASES = ((".lora_down", ".lora_A"), (".lora_up", ".lora_B"))


def normalize_lora_key(name: str) -> str | None:
    """Rewrite an adapter key to the ``<module>.lora_A|lora_B|lora_alpha`` spelling.

    Returns ``None`` for keys the low-rank merge path deliberately does not handle (the dense payload above and
    ``.dora_scale``), so callers can tell "not mine" apart from "mine and unmatched".
    """
    if name.endswith(_SKIP_LOW_RANK_SUFFIXES):
        return None
    clean = _ADAPTER_NAME_INFIX.sub(r".\1.weight", name.replace("diffusion_model.", ""))
    for src, dst in _LOW_RANK_ALIASES:
        clean = clean.replace(f"{src}.", f"{dst}.")
        if clean.endswith(src):
            clean = clean[: -len(src)] + dst
    if clean.endswith(".alpha"):
        clean = clean[: -len(".alpha")] + ".lora_alpha"
    return clean


def _adapter_files(path: str) -> list[str]:
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        return sorted(os.path.join(path, fn) for fn in os.listdir(path) if fn.endswith(".safetensors"))
    return []


def _map_name(
    raw_target: str,
    lora_param_names_mapping: Callable[[str], tuple[str, Any, Any]] | None,
    param_names_mapping: Callable[[str], tuple[str, Any, Any]] | None,
    source_key: str,
) -> str:
    cur = raw_target.replace("diffusion_model.", "")
    if lora_param_names_mapping is not None:
        cur, merge_idx, _ = lora_param_names_mapping(cur)
        if merge_idx is not None:
            raise NotImplementedError(
                f"LoRA dense key {source_key} resolves to a fused parameter during the "
                "adapter-specific mapping; whole-tensor payloads for fused parameters are not supported"
            )
    if param_names_mapping is None:
        return cur
    mapped, merge_idx, _ = param_names_mapping(cur)
    if merge_idx is not None:
        # Splitting a whole-tensor payload across a fused target (stacked QKV and friends) is not something we can
        # infer, and guessing would corrupt the weight quietly.
        raise NotImplementedError(
            f"LoRA dense key {source_key} resolves to fused parameter {mapped}; "
            "whole-tensor payloads for fused parameters are not supported"
        )
    return mapped


def _resolve(
    key: str,
    lora_param_names_mapping: Callable[[str], tuple[str, Any, Any]] | None,
    param_names_mapping: Callable[[str], tuple[str, Any, Any]] | None,
) -> tuple[str, str] | None:
    """Map a dense payload key to ``(model parameter name, "add" | "set")``, or ``None`` for any other key."""
    # A terminal dense suffix is authoritative even when an ordinary module name
    # contains text such as ``.alpha`` or ``.lora_A``.
    for kind, table in (("add", ADDITIVE_SUFFIXES), ("set", REPLACEMENT_SUFFIXES)):
        for suffix, param_suffix in table.items():
            if key.endswith(suffix):
                target = key[:-len(suffix)] + param_suffix
                return _map_name(target, lora_param_names_mapping, param_names_mapping, key), kind
    return None


class DenseLoRAPatch:
    """Adapter keys that address a whole parameter rather than a factor of one.

    Construction only reads the safetensors headers, so peak host memory stays at a single
    parameter even for adapters whose dense half is several GiB.
    """

    def __init__(
        self,
        files: list[str],
        additive: dict[str, tuple[str, str]],
        replacement: dict[str, tuple[str, str]],
        strength: float = 1.0,
    ) -> None:
        if not math.isfinite(strength):
            raise ValueError(f"LoRA strength must be finite, got {strength}")
        self._files = files
        # target parameter name -> (file, adapter key)
        self._additive = additive
        self._replacement = replacement
        self._strength = float(strength)
        self._applied: set[str] = set()

    @classmethod
    def from_adapter(
        cls,
        lora_path: str | None,
        param_names_mapping: Callable[[str], tuple[str, Any, Any]] | None = None,
        *,
        lora_param_names_mapping: Callable[[str], tuple[str, Any, Any]] | None = None,
        strength: float = 1.0,
    ) -> DenseLoRAPatch | None:
        """Build a patch from an adapter, or ``None`` when it carries no dense payload.

        ``lora_param_names_mapping`` first translates adapter-specific official names into the published checkpoint
        layout; ``param_names_mapping`` then resolves that layout into the model's parameter names.
        """
        if not lora_path:
            return None
        # Deferred: importing fastvideo.utils at module scope would make this helper part of an import cycle.
        from fastvideo.utils import maybe_download_lora

        files = _adapter_files(maybe_download_lora(lora_path))
        if not files:
            logger.warning("LoRA path %s holds no safetensors file; no dense patch applied", lora_path)
            return None

        additive: dict[str, tuple[str, str]] = {}
        replacement: dict[str, tuple[str, str]] = {}
        for fpath in files:
            with safe_open(fpath, framework="pt") as handle:
                for key in handle.keys():  # noqa: SIM118
                    parsed = _resolve(key, lora_param_names_mapping, param_names_mapping)
                    if parsed is None:
                        continue
                    target, kind = parsed
                    dest = additive if kind == "add" else replacement
                    if target in dest:
                        raise ValueError(
                            f"LoRA adapter {lora_path} maps two keys onto parameter {target}; the second is {key}"
                        )
                    dest[target] = (fpath, key)

        if not additive and not replacement:
            return None
        logger.info(
            "LoRA adapter %s carries a dense payload: %d additive, %d replacement parameters",
            lora_path, len(additive), len(replacement))
        return cls(files, additive, replacement, strength)

    def _read(self, loc: tuple[str, str]) -> torch.Tensor:
        fpath, key = loc
        with safe_open(fpath, framework="pt") as handle:
            return handle.get_tensor(key)

    def apply_to(self, param_name: str, tensor: torch.Tensor) -> torch.Tensor:
        """Add this parameter's ``.diff``/``.diff_b`` delta, if the adapter has one; the caller casts back."""
        loc = self._additive.get(param_name)
        if loc is None:
            return tensor
        delta = self._read(loc)
        if delta.shape != tensor.shape:
            raise ValueError(
                f"LoRA diff for {param_name} has shape {tuple(delta.shape)}, "
                f"but the parameter is {tuple(tensor.shape)}"
            )
        self._applied.add(param_name)
        # Sum in float32: bfloat16's 8-bit significand would quantize away a delta three orders of magnitude below the
        # base weight. The delta is read on the CPU, while the base checkpoint can stream directly onto the GPU.
        return tensor.to(torch.float32) + delta.to(device=tensor.device, dtype=torch.float32) * self._strength

    def provides(self, param_name: str) -> bool:
        """Whether the adapter carries this parameter whole, without reading it."""
        return param_name in self._replacement

    @property
    def replacement_parameters(self) -> frozenset[str]:
        """Names of the parameters this adapter supplies outright, so a caller can decide what it needs."""
        return frozenset(self._replacement)

    def replacement_for(self, param_name: str) -> torch.Tensor | None:
        loc = self._replacement.get(param_name)
        if loc is None:
            return None
        self._applied.add(param_name)
        # These parameters are absent from the base checkpoint and initialized to zero, so scaling the supplied value
        # is the same interpolation contract as ``base + strength * delta``.
        return self._read(loc).to(torch.float32) * self._strength

    def report_unapplied(self) -> None:
        """Warn about dense keys that never reached a parameter, rather than silently ignoring them."""
        missing = (set(self._additive) | set(self._replacement)) - self._applied
        if not missing:
            logger.info("LoRA dense payload fully applied: %d parameters", len(self._applied))
            return
        for target in sorted(missing):
            loc = self._additive.get(target) or self._replacement[target]
            logger.warning("LoRA key not loaded: %s (targets %s, absent from the model)", loc[1], target)
        logger.warning("LoRA dense payload: %d of %d parameters applied, %d keys unmatched", len(self._applied),
                       len(self._applied) + len(missing), len(missing))
