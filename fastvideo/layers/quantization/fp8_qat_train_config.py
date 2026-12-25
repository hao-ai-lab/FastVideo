# SPDX-License-Identifier: Apache-2.0
import logging
from typing import Any

import torch
from torch.nn.parameter import Parameter

from fastvideo.layers.quantization.base_config import QuantizationConfig, QuantizeMethodBase
from fastvideo.models.utils import set_weight_attrs

logger = logging.getLogger(__name__)

_QAT_FP8_TARGETS = ("ffn.fc_in", "ffn.fc_out", "to_q", "to_k", "to_v", "to_out")


class FP8QATTrainQuantizeMethod(QuantizeMethodBase):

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
        from fastvideo.layers.fp8linear import _LinearFWD8BWD16Fn

        return _LinearFWD8BWD16Fn.apply(x, layer.weight, bias, "tensor")


class FP8QATTrainConfig(QuantizationConfig):

    def __init__(self) -> None:
        super().__init__()

    def get_name(self):
        return "fp8_qat_train"

    def get_supported_act_dtypes(self):
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls):
        return 89

    @staticmethod
    def get_config_filenames():
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FP8QATTrainConfig":
        return cls()

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        from fastvideo.layers.linear import LinearBase

        if isinstance(layer, LinearBase) and any(t in prefix for t in _QAT_FP8_TARGETS):
            return FP8QATTrainQuantizeMethod()
        return None
