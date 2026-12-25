# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import os
from itertools import chain
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from safetensors.torch import safe_open

from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.layers.linear import LinearBase, UnquantizedLinearMethod
from fastvideo.layers.quantization.base_config import QuantizationConfig
from fastvideo.models.encoders.base import TextEncoder

if TYPE_CHECKING:
    from fastvideo.configs.models import EncoderConfig


def _resolve_text_encoder_checkpoint_path(
    model_path: str,
    fastvideo_args: FastVideoArgs,
    use_text_encoder_override: bool,
) -> str:
    override = fastvideo_args.override_text_encoder_safetensors if use_text_encoder_override else None
    resolved = override or model_path
    if not os.path.exists(resolved):
        raise FileNotFoundError(f"Text-encoder checkpoint does not exist: {resolved}")
    if not (os.path.isdir(resolved) or os.path.isfile(resolved)):
        raise ValueError(f"Text-encoder checkpoint must be a file or directory: {resolved}")
    return resolved


def _read_text_encoder_checkpoint_quantization_config(checkpoint_path: str) -> dict[str, Any] | None:
    base_dir = checkpoint_path if os.path.isdir(checkpoint_path) else os.path.dirname(checkpoint_path)
    cfg_file = os.path.join(base_dir, "config.json")
    if os.path.isfile(cfg_file):
        try:
            with open(cfg_file, encoding="utf-8") as handle:
                cfg_obj = json.load(handle)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid text-encoder checkpoint config: {cfg_file}") from exc
        qcfg = cfg_obj.get("quantization_config")
        if qcfg is not None:
            if not isinstance(qcfg, dict):
                raise ValueError(f"quantization_config in {cfg_file} must be an object")
            return qcfg

    if not (os.path.isfile(checkpoint_path) and checkpoint_path.endswith(".safetensors")):
        return None
    with safe_open(checkpoint_path, framework="pt", device="cpu") as reader:
        meta = reader.metadata() or {}
    for meta_key in ("quantization_config", "_quantization_metadata"):
        raw = meta.get(meta_key)
        if raw is None:
            continue
        try:
            decoded = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid {meta_key} metadata in {checkpoint_path}") from exc
        if not isinstance(decoded, dict):
            raise ValueError(f"{meta_key} metadata in {checkpoint_path} must decode to an object")
        return decoded
    return None


def _configure_text_encoder_quantization(
    model_config: EncoderConfig,
    model_cls: type[nn.Module],
    checkpoint_path: str,
) -> QuantizationConfig | None:
    if not issubclass(model_cls, TextEncoder):
        return None
    qmeta = _read_text_encoder_checkpoint_quantization_config(checkpoint_path)
    if qmeta is None:
        return None

    method = str(qmeta.get("quant_method", "")).lower()
    if not method:
        raise ValueError(f"Quantized text-encoder checkpoint {checkpoint_path} does not declare quant_method")
    allowed = getattr(model_cls, "supported_checkpoint_quantization_methods", frozenset())
    if method not in allowed:
        supported = ", ".join(sorted(allowed)) or "none"
        raise ValueError(
            f"Text encoder {model_cls.__name__} does not support serialized {method!r} "
            f"checkpoints (supported: {supported})"
        )
    builder = getattr(model_cls, "checkpoint_quantization_config_from_metadata", None)
    if not callable(builder):
        raise ValueError(
            f"Text encoder {model_cls.__name__} advertises serialized {method!r} support "
            "without a checkpoint quantization factory"
        )
    qcfg = builder(qmeta)
    model_config.quant_config = qcfg
    return qcfg


def _module_tensor_device(module: nn.Module) -> torch.device | None:
    devs = {t.device for t in chain(module.parameters(recurse=False), module.buffers(recurse=False))}
    if len(devs) > 1:
        raise ValueError(f"Quantized text-encoder module {type(module).__name__} spans multiple devices: {devs}")
    return next(iter(devs), None)


def _process_quantized_text_encoder_weights(model: nn.Module, process_device: torch.device) -> int:
    count = 0
    for mod in model.modules():
        if not isinstance(mod, LinearBase) or mod.quant_method is None or isinstance(
            mod.quant_method, UnquantizedLinearMethod
        ):
            continue
        prev_dev = _module_tensor_device(mod)
        try:
            mod.to(process_device)
            mod.quant_method.process_weights_after_loading(mod)
        finally:
            if prev_dev is not None:
                mod.to(prev_dev)
        count += 1
    if count == 0:
        raise ValueError("Serialized quantized text-encoder checkpoint selected, but no quantized linear layers exist")
    return count
