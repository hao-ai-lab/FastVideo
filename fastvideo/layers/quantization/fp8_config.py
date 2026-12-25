# SPDX-License-Identifier: Apache-2.0
"""Generic FP8 quantization backed by ``torch._scaled_mm``.

Matches linear layers by suffix (``to_q/k/v/to_out``, ``ffn.fc_in/fc_out``).
Supports per-tensor (default, fast) and per-channel (higher accuracy) granularity.
On sm89 the per-channel path runs the per-tensor GEMM plus a Triton scale epilogue
(``fp8_kernels``), since torch's rowwise-scaled kernel there is slower than bf16.
Falls back to bf16 dequant on GPUs older than sm89.
"""
from __future__ import annotations

import gc
import logging
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from fastvideo.layers.quantization.base_config import QuantizationConfig, QuantizeMethodBase
from fastvideo.layers.quantization.fp8_quant_kernels import (
    quantize_rowwise_fused,
    quantize_tensorwise_fused,
    triton_quant_available,
)
from fastvideo.models.utils import set_weight_attrs

logger = logging.getLogger(__name__)

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = float(torch.finfo(FP8_DTYPE).max)  # 448.0
FP8_MIN_SCALE = 1.0 / (FP8_MAX * 512.0)

# Wan's "to_q"/"to_k"/"to_v" also substring-match Kandinsky5's "to_query"/
# "to_key"/"to_value", so only Kandinsky5's out-projection and FFN names need
# to be listed explicitly below.
_FP8_SUFFIXES = (
    "ffn.fc_in",
    "ffn.fc_out",
    # MiniMax-H3 blocks name their MLP ``ff``.
    "ff.fc_in",
    "ff.fc_out",
    "to_q",
    "to_k",
    "to_v",
    "to_out",
    # Kandinsky5
    "self_attention.out_layer",
    "cross_attention.out_layer",
    "feed_forward.mlp.fc_in",
    "feed_forward.mlp.fc_out",
)

# ROCm parts whose hipBLASLt exposes an OCP ``float8_e4m3fn`` scaled GEMM. CDNA3
# (MI300, gfx942) only has the ``fnuz`` FP8 formats, which this module does not
# produce, so it takes the bf16 dequant fallback like a pre-sm89 CUDA GPU.
_ROCM_FP8_ARCHES = frozenset({"gfx950"})


def _supports_fp8_compute() -> bool:
    """Whether the active device supports FP8 ``_scaled_mm``.

    CUDA needs sm89+. On ROCm ``torch.cuda.get_device_capability`` reports the
    GFX generation (gfx942 -> (9, 4), gfx950 -> (9, 5)), so the sm89 test would
    admit every CDNA part; the e4m3fn ``_scaled_mm`` only runs on CDNA4.
    """
    if not torch.cuda.is_available():
        return False
    if getattr(torch.version, "hip", None):
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        return str(getattr(props, "gcnArchName", "")).split(":", 1)[0] in _ROCM_FP8_ARCHES
    major, minor = torch.cuda.get_device_capability()
    return major > 8 or (major == 8 and minor >= 9)


def _rowwise_scaled_mm_is_slow() -> bool:
    if getattr(torch.version, "hip", None) or not torch.cuda.is_available():
        return False
    from fastvideo.layers.quantization.fp8_kernels import rowwise_scaled_mm_is_slow

    return rowwise_scaled_mm_is_slow()


def _quantize_tensorwise(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns ``(x_fp8 [M, K], x_scale [1] float32)``."""
    if triton_quant_available(x_2d):
        return quantize_tensorwise_fused(x_2d)
    scale = (x_2d.abs().amax().float() / FP8_MAX).clamp(min=FP8_MIN_SCALE)
    q = (x_2d / scale.to(x_2d.dtype)).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
    return q, scale.view(1)


def _quantize_rowwise(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns ``(x_fp8 [M, K], x_scale [M, 1] float32)``."""
    # The NaN-preserving fused kernel runs on every GPU with a recent Triton; the
    # sm89 kernel from fp8_kernels stays as the fast path where it cannot run.
    if triton_quant_available(x_2d):
        return quantize_rowwise_fused(x_2d)
    if x_2d.is_cuda and _rowwise_scaled_mm_is_slow():
        from fastvideo.layers.quantization.fp8_kernels import quantize_rowwise_fp8

        return quantize_rowwise_fp8(x_2d)
    scale = (x_2d.abs().amax(dim=-1, keepdim=True).float() / FP8_MAX).clamp(min=FP8_MIN_SCALE)
    q = (x_2d / scale.to(x_2d.dtype)).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
    return q, scale


class FP8QuantizeMethod(QuantizeMethodBase):
    """``'tensor'``: per-tensor weight and activation scales, the fast tensorwise ``_scaled_mm`` path.
    ``'channel'``: per-output-channel weight and per-token activation scales, more accurate but slower."""

    def __init__(self, granularity: str = "tensor"):
        super().__init__()
        self.granularity = granularity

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
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, extra_weight_attrs)

    def quantize_input(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        assert x.dtype in (torch.bfloat16, torch.float16), f"only allow bf16/fp16 inputs to fp8 linear, got {x.dtype}"
        x_2d = x.view(-1, x.shape[-1])
        q, s = _quantize_rowwise(x_2d) if self.granularity == "channel" else _quantize_tensorwise(x_2d)
        return q, s, None

    def wants_prequantized_input(self) -> bool:
        return True

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        pre_quantized: tuple[torch.Tensor, torch.Tensor, Any] | None = None,
    ) -> torch.Tensor:
        if not _supports_fp8_compute():
            return self._apply_dequant(layer, x, bias)

        out_dim = layer._fp8_weight.shape[0]
        orig_shape = x.shape
        if pre_quantized is not None:
            x_q, x_s, _ = pre_quantized
            if x_q.dim() > 2:
                x_q = x_q.reshape(-1, x_q.shape[-1])
            if x_s.dim() > 2:
                x_s = x_s.reshape(-1, x_s.shape[-1])
        else:
            flat = x.reshape(-1, x.shape[-1])
            x_q, x_s = _quantize_rowwise(flat) if self.granularity == "channel" else _quantize_tensorwise(flat)

        w_q = layer._fp8_weight
        w_s = layer._fp8_weight_scale
        if self.granularity == "channel" and _rowwise_scaled_mm_is_slow():
            from fastvideo.layers.quantization.fp8_kernels import scaled_mm_token_channel

            y = scaled_mm_token_channel(x_q, x_s, w_q.t(), w_s)
        else:
            sb = w_s.view(1, -1) if self.granularity == "channel" else w_s
            res = torch._scaled_mm(x_q, w_q.t(), scale_a=x_s, scale_b=sb, out_dtype=torch.bfloat16)
            y = res[0] if isinstance(res, tuple) else res
        if bias is not None:
            y = y + bias
        return y.view(*orig_shape[:-1], out_dim)

    def _apply_dequant(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out_dim = layer._fp8_weight.shape[0]
        w = layer._fp8_weight.to(x.dtype) * layer._fp8_weight_scale.to(x.dtype).unsqueeze(1)
        return F.linear(x, w, bias).view(*x.shape[:-1], out_dim)


class FP8Config(QuantizationConfig):

    def __init__(self, granularity: str = "tensor"):
        super().__init__()
        if granularity not in ("tensor", "channel"):
            raise ValueError(f"granularity must be 'tensor' or 'channel', got {granularity!r}")
        self.granularity = granularity

    def get_name(self) -> str:
        return "FP8"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 89

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> FP8Config:
        return cls(granularity=config.get("granularity", "tensor"))

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        from fastvideo.layers.linear import LinearBase

        if isinstance(layer, LinearBase) and any(s in prefix for s in _FP8_SUFFIXES):
            return FP8QuantizeMethod(granularity=self.granularity)
        return None


def convert_model_to_fp8(model: torch.nn.Module) -> None:
    from torch.distributed.tensor import DTensor  # type: ignore

    with torch.no_grad():
        for mod in model.modules():
            qm = getattr(mod, "quant_method", None)
            if not isinstance(qm, FP8QuantizeMethod):
                continue
            weight = getattr(mod, "weight", None)
            if weight is None:
                continue
            local_w = weight.to_local() if isinstance(weight, DTensor) else weight  # type: ignore[arg-type]
            if getattr(qm, "granularity", "tensor") == "channel":
                peak = local_w.detach().abs().amax(dim=1).nan_to_num().float()
                scale = (peak / FP8_MAX).clamp(min=FP8_MIN_SCALE)
                q_w = (local_w / scale.to(local_w.dtype).unsqueeze(1)).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
            else:
                peak = local_w.detach().abs().amax().nan_to_num().to(torch.float32)
                scale = (peak / FP8_MAX).clamp(min=FP8_MIN_SCALE).view(1)
                q_w = (local_w / scale.to(local_w.dtype)).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
            mod.register_buffer("_fp8_weight", q_w.contiguous(), persistent=False)
            mod.register_buffer("_fp8_weight_scale", scale.to(torch.float32), persistent=False)
            popped = mod._parameters.pop("weight", None)
            if popped is not None:
                popped.grad = None
            # Drop every reference now so no dense weight outlives its layer or the empty_cache below.
            del popped, weight, local_w, peak, scale, q_w

    gc.collect()
    torch.cuda.empty_cache()


__all__ = ["FP8Config", "FP8QuantizeMethod", "convert_model_to_fp8"]
