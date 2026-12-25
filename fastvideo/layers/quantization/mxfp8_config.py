# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import re
from typing import Any

import torch
from torch.nn.parameter import Parameter

from fastvideo.layers.quantization.base_config import QuantizationConfig, QuantizeMethodBase
from fastvideo.logger import init_logger
from fastvideo.models.utils import set_weight_attrs

logger = init_logger(__name__)

_MINIMAX_H3_FF_PREFIX = re.compile(r"(?:^|\.)transformer_blocks\.\d+\.ff\.(?:fc_in|fc_out)$")
_MINIMAX_H3_ATTN_PREFIX = re.compile(r"(?:^|\.)transformer_blocks\.\d+\.attn\.(?:to_q|to_k|to_v|to_out)$")


class MXFP8QuantizeMethod(QuantizeMethodBase):

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        weight = Parameter(
            torch.empty(sum(output_partition_sizes), input_size_per_partition, dtype=params_dtype),
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, extra_weight_attrs)
        layer.register_buffer("_mxfp8_weight", None, persistent=False)
        layer.register_buffer("_mxfp8_weight_scale", None, persistent=False)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from fastvideo.layers.mxfp8linear import quantize_mxfp8_weight_blockwise

        q_w, s_w = quantize_mxfp8_weight_blockwise(layer.weight.detach())
        layer._mxfp8_weight = q_w
        layer._mxfp8_weight_scale = s_w

    def apply(
        self,
        layer: torch.nn.Module,
        hidden_states: torch.Tensor,
        bias: torch.Tensor | None = None,
        pre_quantized: tuple[torch.Tensor, torch.Tensor, None] | None = None,
    ) -> torch.Tensor:
        from fastvideo.layers.mxfp8linear import quantize_mxfp8_blockwise

        orig_shape = hidden_states.shape
        # ``pre_quantized`` lets Q/K/V share one activation quantization. A producer kernel (e.g. the
        # fused H3 RMSNorm+modulation) may also have emitted the MXFP8 image of this activation already;
        # reuse it instead of re-quantizing from DRAM.
        cached = pre_quantized if pre_quantized is not None else getattr(hidden_states, "_mxfp8_prequantized", None)
        if cached is not None:
            act_q, act_s, _ = cached
            if act_q.dim() > 2:
                act_q = act_q.reshape(-1, act_q.shape[-1])
            if act_s.dim() > 2:
                act_s = act_s.reshape(-1, act_s.shape[-1])
        else:
            act_q, act_s = quantize_mxfp8_blockwise(hidden_states.reshape(-1, hidden_states.shape[-1]))
        y_2d = self.apply_quantized(layer, act_q, act_s, bias)
        return y_2d.reshape(*orig_shape[:-1], layer.output_size)

    def quantize_input(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        from fastvideo.layers.mxfp8linear import quantize_mxfp8_blockwise

        cached = getattr(x, "_mxfp8_prequantized", None)
        if cached is not None:
            return cached
        act_q, act_s = quantize_mxfp8_blockwise(x.reshape(-1, x.shape[-1]))
        return act_q, act_s, None

    def wants_prequantized_input(self) -> bool:
        return True

    def apply_quantized(
        self,
        layer: torch.nn.Module,
        activation_values: torch.Tensor,
        activation_scales: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from fastvideo.layers.mxfp8linear import mxfp8_scaled_mm

        if layer._mxfp8_weight is None or layer._mxfp8_weight_scale is None:
            raise RuntimeError(f"MXFP8 weight buffers are not initialized for {layer.prefix}.")
        return mxfp8_scaled_mm(
            activation_values,
            activation_scales,
            layer._mxfp8_weight,
            layer._mxfp8_weight_scale,
            bias,
        )


class MXFP8Config(QuantizationConfig):

    def get_name(self) -> str:
        return "MXFP8"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 100

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> MXFP8Config:
        return cls()

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> QuantizeMethodBase | None:
        from fastvideo.layers.linear import LinearBase

        if not isinstance(layer, LinearBase):
            return None
        if _MINIMAX_H3_FF_PREFIX.search(prefix):
            return MXFP8QuantizeMethod()
        if _MINIMAX_H3_ATTN_PREFIX.search(prefix):
            # Opt-in extension to the attention projections (NVlabs' full "six big
            # Linears"). Kept separate from the FFN set so the quality ladder can
            # measure FFN-only and FFN+attention independently.
            import fastvideo.envs as envs

            if envs.FASTVIDEO_H3_MXFP8_ATTN.get():
                return MXFP8QuantizeMethod()
        return None


def convert_model_to_mxfp8(model: torch.nn.Module) -> int:
    import fastvideo.envs as envs

    release_bf16 = envs.FASTVIDEO_H3_MXFP8_RELEASE_BF16.get()
    count = 0
    with torch.no_grad():
        for mod in model.modules():
            qm = getattr(mod, "quant_method", None)
            if not isinstance(qm, MXFP8QuantizeMethod):
                continue
            if count == 0 and (not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10):
                raise RuntimeError("MXFP8 inference requires an NVIDIA Blackwell GPU with compute capability 10.0+.")
            qm.process_weights_after_loading(mod)
            count += 1
            if release_bf16 and mod.weight is not None and mod.weight.numel():
                # Exact-tier memory win: the quantized buffers are the only tensors used by
                # ``MXFP8QuantizeMethod.apply`` from here on, so hand the BF16 storage back.
                # Keep a zero-element Parameter (not None) so ``.weight.dtype`` reads stay valid.
                mod.weight.data = torch.empty(0, dtype=mod.weight.dtype, device=mod.weight.device)
    if count:
        logger.info("Prequantized %d MiniMax-H3 feed-forward linear weights to MXFP8", count)
        torch.cuda.empty_cache()
    return count


__all__ = ["MXFP8Config", "MXFP8QuantizeMethod", "convert_model_to_mxfp8"]
