# SPDX-License-Identifier: Apache-2.0
"""NVFP4 quantization-aware *training* linear method (straight-through estimator).

The inference ``nvfp4_qat`` config quantizes each weight once at load time and has no
gradient path. Here the weight stays a trainable bf16/fp32 master that ``_LinearFWD4BWD16Fn``
fake-quantizes to FP4 on every forward, with a full-precision backward, so no
``convert_model_to_fp4`` is needed. Wan-style prefixes use the ``nvfp4_qat`` projection
profile; LTX-2 prefixes use the exact curated target set from its ``NVFP4`` deployment config.
"""
import logging
from typing import Any

import torch
from torch.nn.parameter import Parameter

from fastvideo.layers.quantization.base_config import QuantizationConfig, QuantizeMethodBase
from fastvideo.layers.quantization.nvfp4_config import is_ltx2_nvfp4_linear_prefix
from fastvideo.layers.quantization.nvfp4_qat_config import DEFAULT_FP4_LAYERS
from fastvideo.models.utils import set_weight_attrs

logger = logging.getLogger(__name__)


class NVFP4QATTrainQuantizeMethod(QuantizeMethodBase):

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        weight = Parameter(
            torch.empty(sum(output_partition_sizes), input_size_per_partition, dtype=params_dtype),
            requires_grad=True,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, extra_weight_attrs)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        from fastvideo.layers.fp4linear import _LinearFWD4BWD16Fn

        return _LinearFWD4BWD16Fn.apply(x, layer.weight, bias, "cutlass", 16, True)


class NVFP4QATTrainConfig(QuantizationConfig):

    def __init__(self) -> None:
        super().__init__()

    def get_name(self):
        return "nvfp4_qat_train"

    def get_supported_act_dtypes(self):
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls):
        return 100

    @staticmethod
    def get_config_filenames():
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "NVFP4QATTrainConfig":
        return cls()

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        from fastvideo.layers.linear import LinearBase

        if not isinstance(layer, LinearBase):
            return None
        matched = (is_ltx2_nvfp4_linear_prefix(prefix) if prefix.startswith("ltx2.") else any(
            t in prefix for t in DEFAULT_FP4_LAYERS))
        return NVFP4QATTrainQuantizeMethod() if matched else None
