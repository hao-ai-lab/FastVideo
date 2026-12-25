# SPDX-License-Identifier: Apache-2.0
"""Convert community MiniMax-H3 LoRAs to FastVideo's native adapter layout.

Community H3 adapters are trained against the original (ComfyUI) layout of the transformer. They differ from the
module tree FastVideo loads in four ways that a rename alone cannot bridge:

``prefixes``
    Trainers wrap the module path: ``diffusion_model.`` (ComfyUI, ai-toolkit, musubi-tuner), ``transformer.`` and
    ``base_model.model.`` (PEFT), ``lora_unet_`` (kohya, which also flattens ``.`` to ``_``).

``fused qkv``
    One ``attn.qkv_proj`` replaces ``to_q``/``to_k``/``to_v``. With ``delta = B @ A``, splitting ``B`` into three row
    blocks (q, k, v in that order) that share ``A`` reproduces each projection's delta exactly.

``swapped SwiGLU halves``
    ``mlp.fc1`` and ``ff.fc_in`` store their two halves in opposite order. Renaming without swapping applies the gate
    delta to the up projection and vice versa, which type-checks and runs and is quietly wrong.

``module names``
    ``out_proj`` -> ``to_out``, ``mlp.fc1/fc2`` -> ``ff.fc_in/fc_out``, ``blocks`` -> ``transformer_blocks``,
    ``token_refiner.blocks`` -> ``token_refiner.refiner_blocks``, and the boundary projections.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

import torch

# Dense payload keys are applied by ``DenseLoRAPatch`` while the checkpoint loads. They are not low-rank, so the
# converter leaves them alone and does not count them as unrecognized.
_DENSE_SUFFIXES = (".diff", ".diff_b", ".diff_param", ".set_weight", ".set_param", ".dora_scale")
_WRAPPER_PREFIXES = (
    "model.diffusion_model.",
    "diffusion_model.",
    "base_model.model.",
    "transformer.",
    "lora_unet_",
    "lora_transformer_",
)
# ``<module><sep>(lora_A|lora_down|...)[.<adapter name>][.weight]``; kohya writes ``<module>.alpha``.
_KEY_RE = re.compile(
    r"^(?P<stem>.+?)\.(?P<role>lora_A|lora_B|lora_down|lora_up|lora_alpha|alpha)(?:\.[A-Za-z0-9_-]+)?(?:\.weight)?$"
)
_ROLES = {"lora_A": "A", "lora_down": "A", "lora_B": "B", "lora_up": "B", "alpha": "alpha", "lora_alpha": "alpha"}

# Kohya flattens ``.`` to ``_``, so every separator accepts both.
_SEP = r"[._]"
_BLOCK_RE = re.compile(
    rf"^(?:(?P<ref>token{_SEP}refiner{_SEP}(?:refiner{_SEP})?blocks)|(?:transformer{_SEP})?blocks)"
    rf"{_SEP}(?P<idx>\d+){_SEP}(?P<tail>.+)$"
)


def _pat(dotted: str) -> re.Pattern[str]:
    return re.compile("^" + dotted.replace(".", _SEP) + "$")


# (pattern in the original layout, FastVideo sublayers, lora_B row transform, layout tag)
_SUBLAYER_RULES: tuple[tuple[re.Pattern[str], tuple[str, ...], str, str], ...] = tuple(
    (_pat(src), dst, mode, layout)
    for src, dst, mode, layout in (
        ("attn.qkv.proj", ("attn.to_q", "attn.to_k", "attn.to_v"), "split3", "comfy-fused"),
        ("attn.out.proj", ("attn.to_out",), "id", "comfy-fused"),
        ("mlp.fc1", ("ff.fc_in",), "swap2", "comfy-fused"),
        ("mlp.fc2", ("ff.fc_out",), "id", "comfy-fused"),
        ("attn.to.q", ("attn.to_q",), "id", "native"),
        ("attn.to.k", ("attn.to_k",), "id", "native"),
        ("attn.to.v", ("attn.to_v",), "id", "native"),
        ("attn.to.out.0", ("attn.to_out",), "id", "native"),
        ("attn.to.out", ("attn.to_out",), "id", "native"),
        ("ff.net.0.proj", ("ff.fc_in",), "id", "native"),
        ("ff.fc.in", ("ff.fc_in",), "id", "native"),
        ("ff.net.2", ("ff.fc_out",), "id", "native"),
        ("ff.fc.out", ("ff.fc_out",), "id", "native"),
        ("adaln.proj.linear", ("adaln_proj.linear",), "id", "native"),
    )
)

_BOUNDARY_RULES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (_pat(src), dst)
    for src, dst in (
        ("video.patch.proj", "proj_in"),
        ("audio.patch.proj", "audio_proj_in"),
        ("condition.proj", "context_embedder"),
        ("final.layer.adaln.proj.linear", "norm_out.linear"),
        ("final.layer.video.out", "proj_out"),
        ("final.layer.audio.out", "audio_proj_out"),
    )
)

_NATIVE_BOUNDARIES = frozenset(dst for _, dst in _BOUNDARY_RULES)


@dataclass(frozen=True)
class H3LoRAConversion:
    """Result of converting one adapter."""

    tensors: dict[str, torch.Tensor]
    source_format: str  # "comfy-fused", "native", "mixed", or "unknown"
    source_modules: int = 0
    target_modules: int = 0
    unrecognized: tuple[str, ...] = field(default_factory=tuple)
    dense_keys: tuple[str, ...] = field(default_factory=tuple)


def _peel_wrappers(name: str) -> tuple[str, bool]:
    """Return ``name`` without trainer wrappers and whether a kohya (flattened) prefix was removed."""
    is_kohya = False
    while True:
        prev = name
        for pfx in _WRAPPER_PREFIXES:
            if name.startswith(pfx):
                is_kohya = is_kohya or pfx.startswith("lora_")
                name = name[len(pfx):]
        if name == prev:
            return name, is_kohya


def _transform_b(b: torch.Tensor, mode: str) -> list[torch.Tensor]:
    if mode == "id":
        return [b]
    rows = b.shape[0]
    if mode == "split3":
        if rows % 3:
            raise ValueError(f"cannot split lora_B with {rows} rows into 3 equal parts")
        step = rows // 3
        return [b[i * step:(i + 1) * step] for i in range(3)]
    # ComfyUI mlp.fc1 stores SwiGLU gate/up halves in opposite order from FastVideo ff.fc_in.
    if rows % 2:
        raise ValueError(f"cannot swap SwiGLU halves of lora_B with {rows} rows")
    half = rows // 2
    return [torch.cat([b[half:], b[:half]], dim=0)]


def _resolve_mapping(stem: str, is_kohya: bool) -> tuple[tuple[str, ...], str, str] | None:
    blk = _BLOCK_RE.match(stem)
    if blk is not None:
        tail = blk.group("tail")
        scope = (
            f"token_refiner.refiner_blocks.{blk.group('idx')}"
            if blk.group("ref")
            else f"transformer_blocks.{blk.group('idx')}"
        )
        for pat, subs, mode, layout in _SUBLAYER_RULES:
            if pat.match(tail):
                return tuple(f"{scope}.{s}" for s in subs), mode, layout
        return None
    for pat, target in _BOUNDARY_RULES:
        if pat.match(stem):
            return (target,), "id", "comfy-fused"
    if not is_kohya and stem in _NATIVE_BOUNDARIES:
        return (stem,), "id", "native"
    return None


def convert_h3_community_lora(tensors: Mapping[str, torch.Tensor]) -> H3LoRAConversion:
    """Convert a community H3 adapter state dict to FastVideo-native, per-projection keys.

    Emits ``<module>.lora_A.weight`` / ``<module>.lora_B.weight`` / ``<module>.alpha``. Keys that match no known layout
    are returned in ``unrecognized`` and are not emitted; the caller decides whether that is fatal.
    """
    by_stem: dict[str, dict[str, torch.Tensor]] = {}
    orig_keys: dict[str, list[str]] = {}
    kohya_stems: set[str] = set()
    unknown: list[str] = []
    dense: list[str] = []

    for key, val in tensors.items():
        if key.endswith(_DENSE_SUFFIXES):
            dense.append(key)
            continue
        clean, is_kohya = _peel_wrappers(key)
        parsed = _KEY_RE.match(clean)
        if parsed is None:
            unknown.append(key)
            continue
        stem, role = parsed.group("stem"), _ROLES[parsed.group("role")]
        if is_kohya:
            kohya_stems.add(stem)
        bucket = by_stem.setdefault(stem, {})
        if role in bucket:
            unknown.append(key)
            continue
        bucket[role] = val
        orig_keys.setdefault(stem, []).append(key)

    out: dict[str, torch.Tensor] = {}
    layouts: set[str] = set()

    for stem, bucket in sorted(by_stem.items()):
        resolved = _resolve_mapping(stem, stem in kohya_stems)
        if resolved is None or "A" not in bucket or "B" not in bucket:
            unknown.extend(orig_keys[stem])
            continue
        targets, mode, layout = resolved
        mat_a, mat_b = bucket["A"], bucket["B"]
        if mat_a.ndim != 2 or mat_b.ndim != 2 or mat_b.shape[1] != mat_a.shape[0]:
            raise ValueError(
                f"{stem}: lora_A {tuple(mat_a.shape)} and lora_B {tuple(mat_b.shape)} do not share a rank"
            )
        layouts.add(layout)
        for target, b_part in zip(targets, _transform_b(mat_b, mode), strict=True):
            out[f"{target}.lora_A.weight"] = mat_a.contiguous()
            out[f"{target}.lora_B.weight"] = b_part.contiguous()
            if "alpha" in bucket:
                out[f"{target}.alpha"] = bucket["alpha"]

    fmt = "unknown" if not layouts else next(iter(layouts)) if len(layouts) == 1 else "mixed"
    return H3LoRAConversion(
        tensors=out,
        source_format=fmt,
        source_modules=len(by_stem),
        target_modules=sum(1 for key in out if key.endswith(".lora_A.weight")),
        unrecognized=tuple(sorted(unknown)),
        dense_keys=tuple(sorted(dense)),
    )
