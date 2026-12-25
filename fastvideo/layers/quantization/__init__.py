# SPDX-License-Identifier: Apache-2.0
import importlib
from typing import Literal, get_args

from fastvideo.layers.quantization.base_config import QuantizationConfig

QuantizationMethods = Literal[
    None,
    "AbsMaxFP8",
    "FP8",
    "MXFP8",
    "NVFP4",
    "nvfp4_qat",
    "nvfp4_qat_train",
    "fp8_qat_train",
]

QUANTIZATION_METHODS: list[str] = list(get_args(QuantizationMethods))

_CUSTOMIZED_METHOD_TO_QUANT_CONFIG: dict[str, type[QuantizationConfig]] = {}

_BUILTIN_CONFIG_SPECS: dict[str, tuple[str, str]] = {
    "AbsMaxFP8": (".absmax_fp8", "AbsMaxFP8Config"),
    "FP8": (".fp8_config", "FP8Config"),
    "MXFP8": (".mxfp8_config", "MXFP8Config"),
    "NVFP4": (".nvfp4_config", "NVFP4Config"),
    "nvfp4_qat": (".nvfp4_qat_config", "NVFP4QATConfig"),
    "nvfp4_qat_train": (".nvfp4_qat_train_config", "NVFP4QATTrainConfig"),
    "fp8_qat_train": (".fp8_qat_train_config", "FP8QATTrainConfig"),
}


def register_quantization_config(quantization: str):
    def _register(cls: type[QuantizationConfig]) -> type[QuantizationConfig]:
        if quantization in QUANTIZATION_METHODS:
            raise ValueError(f"The quantization method `{quantization}` is already exists.")
        if not issubclass(cls, QuantizationConfig):
            raise ValueError("The quantization config must be a subclass of `QuantizationConfig`.")
        _CUSTOMIZED_METHOD_TO_QUANT_CONFIG[quantization] = cls
        QUANTIZATION_METHODS.append(quantization)
        return cls

    return _register


def get_quantization_config(quantization: str) -> type[QuantizationConfig]:
    if quantization not in QUANTIZATION_METHODS:
        raise ValueError(f"Invalid quantization method: {quantization}")
    if quantization in _CUSTOMIZED_METHOD_TO_QUANT_CONFIG:
        return _CUSTOMIZED_METHOD_TO_QUANT_CONFIG[quantization]
    spec = _BUILTIN_CONFIG_SPECS.get(quantization)
    if spec is None:
        raise KeyError(quantization)
    rel_mod, cls_name = spec
    return getattr(importlib.import_module(rel_mod, __name__), cls_name)


__all__ = [
    "QuantizationMethods",
    "QuantizationConfig",
    "get_quantization_config",
    "QUANTIZATION_METHODS",
]
