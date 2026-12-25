# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import gc
import logging
from typing import Any

import torch
from torch.nn.parameter import Parameter

from fastvideo.layers.quantization.base_config import QuantizationConfig, QuantizeMethodBase
from fastvideo.layers.quantization.nvfp4_config import _mm_fp4, _nvfp4_quantize, _require_flashinfer
from fastvideo.models.utils import set_weight_attrs

logger = logging.getLogger(__name__)

DEFAULT_FP4_LAYERS = (
    "ffn.fc_in",
    "ffn.fc_out",
    "to_q",
    "to_k",
    "to_v",
    "to_out",
    "self_attention.out_layer",
    "cross_attention.out_layer",
    "feed_forward.mlp.fc_in",
    "feed_forward.mlp.fc_out",
)


class NVFP4QATQuantizeMethod(QuantizeMethodBase):

    def __init__(self) -> None:
        super().__init__()
        self.weight_fp4 = None
        self.weight_scale = None
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.x_global_sf = torch.tensor(1.0, device=dev, dtype=torch.float32)

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        weight = Parameter(
            torch.empty(sum(output_partition_sizes), input_size_per_partition, dtype=params_dtype),
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, extra_weight_attrs)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        assert x.dtype in (torch.bfloat16, torch.float16), f"only allow bf16/fp16 inputs to fp4 linear, got {x.dtype}"
        SfLayout, _, _ = _require_flashinfer()
        out_dim = layer._fp4_weight.shape[0]
        orig_shape = x.shape
        x_q, x_s = _nvfp4_quantize(
            x.view(-1, x.shape[-1]),
            self.x_global_sf,
            sfLayout=SfLayout.layout_128x4,
            do_shuffle=False,
        )
        y = _mm_fp4(
            x_q,
            layer._fp4_weight.T,
            x_s,
            layer._fp4_weight_scale.T,
            1.0 / (self.x_global_sf * layer._weight_global_sf),
            torch.bfloat16,
            None,
            backend="cutlass",
        )
        if bias is not None:
            y = y + bias
        return y.view(*orig_shape[:-1], out_dim)


class NVFP4QATConfig(QuantizationConfig):

    def __init__(self, target_layers: tuple[str, ...] | None = None) -> None:
        super().__init__()
        self.target_layers = tuple(target_layers) if target_layers else DEFAULT_FP4_LAYERS

    def get_name(self) -> str:
        return "nvfp4_qat"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 100

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> NVFP4QATConfig:
        targets = config.get("target_layers")
        return cls(target_layers=None if targets is None else tuple(targets))

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        from fastvideo.layers.linear import LinearBase

        if isinstance(layer, LinearBase) and any(t in prefix for t in self.target_layers):
            return NVFP4QATQuantizeMethod()
        return None


def convert_model_to_fp4(model: torch.nn.Module) -> None:
    SfLayout, _, _ = _require_flashinfer()
    from torch.distributed.tensor import DTensor

    with torch.no_grad():
        for mod in model.modules():
            if not isinstance(getattr(mod, "quant_method", None), NVFP4QATQuantizeMethod):
                continue
            weight = getattr(mod, "weight", None)
            if weight is None:
                continue
            local_w = weight.to_local() if isinstance(weight, DTensor) else weight
            peak = local_w.detach().abs().nan_to_num().amax().to(dtype=torch.float32)
            w_gsf = (448 * 6) / peak
            q_w, s_w = _nvfp4_quantize(local_w, w_gsf, sfLayout=SfLayout.layout_128x4, do_shuffle=False)
            mod.register_buffer("_fp4_weight", q_w, persistent=False)
            mod.register_buffer("_fp4_weight_scale", s_w, persistent=False)
            mod.register_buffer("_weight_global_sf", w_gsf.to(dtype=torch.bfloat16), persistent=False)
            popped = mod._parameters.pop("weight", None)
            if popped is not None:
                popped.grad = None
    gc.collect()
    torch.cuda.empty_cache()


__all__ = ["NVFP4QATConfig", "NVFP4QATQuantizeMethod", "convert_model_to_fp4", "DEFAULT_FP4_LAYERS"]
