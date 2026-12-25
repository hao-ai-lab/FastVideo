# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/model_executor/layers/layernorm.py
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fastvideo.layers.custom_op import CustomOp


def _split_frames(x: torch.Tensor, modulation: torch.Tensor) -> torch.Tensor:
    """[B, F*S, D] -> [B, F, S, D] so per-frame [B, F, 1, D] modulation broadcasts."""
    num_frames = modulation.shape[1]
    return x.unflatten(dim=1, sizes=(num_frames, x.shape[1] // num_frames))


def _apply_gate(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if gate.dim() == 4:
        return (_split_frames(x, gate) * gate).flatten(1, 2)
    return x * gate


def _apply_scale_shift(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, per_frame: bool) -> torch.Tensor:
    if per_frame:
        return (_split_frames(x, scale) * (1.0 + scale) + shift).flatten(1, 2)
    return x * (1.0 + scale) + shift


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
    """Root mean square normalization.

    Computes x -> w * x / sqrt(E[x^2] + eps) where w is the learned weight.
    Refer to https://arxiv.org/abs/1910.07467
    """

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

    # if we do fully_shard(model.layer_norm), and we call layer_form.forward_native(input) instead of layer_norm(input),
    # we need to call model.layer_norm.register_fsdp_forward_method(model, "forward_native") to make sure fsdp2 hooks are triggered
    # for mixed precision and cpu offloading

    # the even better way might be fully_shard(model.layer_norm, mp_policy=, cpu_offloading=), and call model.layer_norm(input). everything should work out of the box
    # because fsdp2 hooks will be triggered with model.layer_norm.__call__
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

        out = (work * torch.rsqrt(var_src.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)).to(in_dtype)
        if self.has_weight:
            out = out * self.weight
        return (out, residual) if residual is not None else out

    def extra_repr(self) -> str:
        return f"hidden_size={self.weight.data.size(0)}, eps={self.variance_epsilon}"


class ScaleResidual(nn.Module):

    def __init__(self, prefix: str = ""):
        super().__init__()

    def forward(self, residual: torch.Tensor, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return residual + _apply_gate(x, gate)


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
        # Opt-in Triton fusion for the no-grad path. Off by default: the fused
        # kernel returns both outputs in the *stream* dtype (so caller-side
        # .to(orig_dtype) casts become no-ops), which changes the return dtype
        # contract relative to eager type promotion. Only callers that follow
        # every call with a cast to the stream dtype (e.g. Wan) should enable.
        self.fuse_inference = fuse_inference
        self.norm = _make_norm(hidden_size, norm_type, eps, elementwise_affine, dtype, compute_dtype, rms_dtype=dtype)

    def forward(self,
                residual: torch.Tensor,
                x: torch.Tensor,
                gate: torch.Tensor | int,
                shift: torch.Tensor | None,
                scale: torch.Tensor | None,
                convert_modulation_dtype: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Gated residual, then norm, then scale/shift; returns ``(modulated, residual before the norm)``.

        Pass ``shift=None, scale=None`` (both, not just one) to skip the
        modulation entirely and return the normalized tensor as-is.
        """
        if (shift is None) != (scale is None):
            raise ValueError("shift and scale must be None together or both be tensors")

        if self.fuse_inference:
            from fastvideo.layers.triton_fused_norm import fused_path_supported, fused_residual_norm_mod
            if fused_path_supported(residual, x, gate, shift, scale, self.norm):
                return fused_residual_norm_mod(residual, x, gate, shift, scale, self.norm)

        if isinstance(gate, int):
            # used by cross-attention, should be 1
            assert gate == 1
            res_out = residual + x
        elif isinstance(gate, torch.Tensor):
            res_out = residual + _apply_gate(x, gate)
        else:
            raise ValueError(f"Gate type {type(gate)} not supported")

        normed = self.norm(res_out)
        if shift is None or scale is None:
            return normed, res_out
        if convert_modulation_dtype:
            scale, shift = scale.to(normed.dtype), shift.to(normed.dtype)
        per_frame = isinstance(scale, torch.Tensor) and scale.dim() == 4
        return _apply_scale_shift(normed, scale, shift, per_frame), res_out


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
        out = _apply_scale_shift(normed, scale, shift, scale.dim() == 4)
        return out.to(x.dtype) if self.compute_dtype == torch.float32 else out
