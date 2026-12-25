# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/model_executor/layers/layernorm.py
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fastvideo.layers.custom_op import CustomOp


def _broadcast_affine(x: torch.Tensor, factor: torch.Tensor | float, bias: torch.Tensor | None = None) -> torch.Tensor:
    # 4D modulation tensors have shape [B, F, 1, D] over [B, F*S, D].
    if isinstance(factor, torch.Tensor) and factor.dim() == 4:
        frames = factor.shape[1]
        out = x.unflatten(1, (frames, x.shape[1] // frames)) * factor
        return (out + bias if bias is not None else out).flatten(1, 2)
    out = x * factor
    return out + bias if bias is not None else out


def _make_norm(hidden_size: int, norm_type: str, eps: float, affine: bool, dtype: torch.dtype,
               compute_dtype: torch.dtype | None, rms_dtype: torch.dtype) -> nn.Module:
    if norm_type == "rms":
        return RMSNorm(hidden_size, eps=eps, dtype=rms_dtype, has_weight=affine)
    if norm_type == "layer":
        if compute_dtype == torch.float32:
            return FP32LayerNorm(hidden_size, eps=eps, elementwise_affine=affine)
        return nn.LayerNorm(hidden_size, eps=eps, elementwise_affine=affine, dtype=dtype)
    raise NotImplementedError(f"Norm type {norm_type} not implemented")


@CustomOp.register("rms_norm")
class RMSNorm(CustomOp):

    def __init__(self,
                 hidden_size: int,
                 eps: float = 1e-6,
                 dtype: torch.dtype = torch.float32,
                 var_hidden_size: int | None = None,
                 has_weight: bool = True) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.variance_epsilon = eps
        self.variance_size_override = None if var_hidden_size == hidden_size else var_hidden_size
        self.has_weight = has_weight

        from fastvideo.platforms import current_platform
        w = torch.ones(hidden_size) if current_platform.is_cuda_alike() else torch.ones(hidden_size, dtype=dtype)
        self.weight = nn.Parameter(w) if has_weight else w

    def forward_native(self,
                       x: torch.Tensor,
                       residual: torch.Tensor | None = None) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        in_dtype = x.dtype
        work = x.to(torch.float32)
        if residual is not None:
            work = work + residual.to(torch.float32)
            residual = work.to(in_dtype)

        width = work.shape[-1]
        if width != self.hidden_size:
            raise ValueError(f"Expected hidden_size to be {self.hidden_size}, but found: {width}")
        if self.variance_size_override is None:
            var_src = work
        else:
            if width < self.variance_size_override:
                raise ValueError(
                    f"Expected hidden_size to be at least {self.variance_size_override}, but found: {width}")
            var_src = work[:, :, :self.variance_size_override]

        out = (work * torch.rsqrt(var_src.square().mean(dim=-1, keepdim=True) + self.variance_epsilon)).to(in_dtype)
        if self.has_weight:
            out = out * self.weight
        return (out, residual) if residual is not None else out

    def extra_repr(self) -> str:
        return f"hidden_size={self.weight.data.size(0)}, eps={self.variance_epsilon}"


class ScaleResidual(nn.Module):

    def __init__(self, prefix: str = ""):
        super().__init__()

    def forward(self, residual: torch.Tensor, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return residual + _broadcast_affine(x, gate)


# adapted from Diffusers: https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/normalization.py
# NOTE(will): Needed to match behavior of diffusers and wan2.1 even while using
# FSDP's MixedPrecisionPolicy
class FP32LayerNorm(nn.LayerNorm):

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        w = None if self.weight is None else self.weight.float()
        b = None if self.bias is None else self.bias.float()
        return F.layer_norm(inputs.float(), self.normalized_shape, w, b, self.eps).to(inputs.dtype)


class ScaleResidualLayerNormScaleShift(nn.Module):

    def __init__(self,
                 hidden_size: int,
                 norm_type: str = "rms",
                 eps: float = 1e-6,
                 elementwise_affine: bool = False,
                 dtype: torch.dtype = torch.float32,
                 compute_dtype: torch.dtype | None = None,
                 prefix: str = "",
                 fuse_inference: bool = False):
        super().__init__()
        self.fuse_inference = fuse_inference
        self.norm = _make_norm(hidden_size, norm_type, eps, elementwise_affine, dtype, compute_dtype, rms_dtype=dtype)

    def forward(self,
                residual: torch.Tensor,
                x: torch.Tensor,
                gate: torch.Tensor | int,
                shift: torch.Tensor | None,
                scale: torch.Tensor | None,
                convert_modulation_dtype: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        if (shift is None) != (scale is None):
            raise ValueError("shift and scale must be None together or both be tensors")

        if self.fuse_inference:
            from fastvideo.layers.triton_fused_norm import fused_path_supported, fused_residual_norm_mod
            if fused_path_supported(residual, x, gate, shift, scale, self.norm):
                return fused_residual_norm_mod(residual, x, gate, shift, scale, self.norm)

        if isinstance(gate, int):
            assert gate == 1
            res_out = residual + x
        elif isinstance(gate, torch.Tensor):
            res_out = residual + _broadcast_affine(x, gate)
        else:
            raise ValueError(f"Gate type {type(gate)} not supported")

        normed = self.norm(res_out)
        if shift is None or scale is None:
            return normed, res_out
        if convert_modulation_dtype:
            scale, shift = scale.to(normed.dtype), shift.to(normed.dtype)
        return _broadcast_affine(normed, 1.0 + scale, shift), res_out


class LayerNormScaleShift(nn.Module):

    def __init__(self,
                 hidden_size: int,
                 norm_type: str = "rms",
                 eps: float = 1e-6,
                 elementwise_affine: bool = False,
                 dtype: torch.dtype = torch.float32,
                 compute_dtype: torch.dtype | None = None,
                 prefix: str = ""):
        super().__init__()
        self.compute_dtype = compute_dtype
        self.norm = _make_norm(hidden_size,
                               norm_type,
                               eps,
                               elementwise_affine,
                               dtype,
                               compute_dtype,
                               rms_dtype=torch.float32)

    def forward(self,
                x: torch.Tensor,
                shift: torch.Tensor,
                scale: torch.Tensor,
                convert_modulation_dtype: bool = False) -> torch.Tensor:
        normed = self.norm(x)
        if self.compute_dtype == torch.float32:
            normed = normed.float()
        if convert_modulation_dtype:
            scale, shift = scale.to(normed.dtype), shift.to(normed.dtype)
        out = _broadcast_affine(normed, 1.0 + scale, shift)
        return out.to(x.dtype) if self.compute_dtype == torch.float32 else out
