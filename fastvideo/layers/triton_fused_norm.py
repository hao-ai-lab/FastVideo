# SPDX-License-Identifier: Apache-2.0
"""Triton-fused residual + LayerNorm + scale/shift for inference.

Collapses the eager chain

    residual_out = residual + x * gate        (or residual + x)
    normalized   = FP32LayerNorm(residual_out)
    modulated    = normalized * (1 + scale) + shift        (optional)

into one kernel. Both outputs are already in the stream dtype; all arithmetic is fp32.

Numerics: a fp32 tensor gate keeps the eager chain in fp32 with one final round, and the
kernel does the same. With the scalar gate 1 and a bf16 stream, eager materializes the
residual sum and the norm output in bf16, so the kernel round-trips through bf16 at the same
two points. A bf16 *tensor* gate with a bf16 stream is only half-modelled: eager also rounds
the product ``x * gate`` before the add, so the residual can differ by up to one bf16 ulp of
the product. Otherwise only the reduction order inside mean/variance differs (last-ulp fp32).

Inference-only: callers must gate on ``torch.is_grad_enabled()``; there is no
backward. Enable with FASTVIDEO_ENABLE_FUSED_NORM=1; the default preserves the
eager numerical path. FASTVIDEO_DISABLE_FUSED_NORM=1 overrides the opt-in.
"""

from __future__ import annotations

import torch

import fastvideo.envs as envs

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only installs
    _HAS_TRITON = False

_SUPPORTED_STREAM_DTYPES = (torch.bfloat16, torch.float32)
_MAX_HIDDEN = 8192

if _HAS_TRITON:

    @triton.jit
    def _fused_residual_norm_mod_kernel(X, RES, GATE, W, B, SHIFT, SCALE, OUT, RES_OUT, S, H, x_sb, x_ss, r_sb, r_ss,
                                        g_sb, g_ss, sh_sb, sh_ss, sc_sb, sc_ss, o_sb, o_ss, ro_sb, ro_ss, eps,
                                        HAS_GATE_TENSOR: tl.constexpr, INTERMEDIATE_ROUND: tl.constexpr,
                                        HAS_AFFINE: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_MOD: tl.constexpr,
                                        OUT_BF16: tl.constexpr, BLOCK_H: tl.constexpr):
        row = tl.program_id(0)
        b = row // S
        s = row % S
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H

        x = tl.load(X + b * x_sb + s * x_ss + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(RES + b * r_sb + s * r_ss + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_GATE_TENSOR:
            x = x * tl.load(GATE + b * g_sb + s * g_ss + cols, mask=mask, other=0.0).to(tl.float32)
        acc = r + x

        if OUT_BF16:
            res_bf16 = acc.to(tl.bfloat16)
            tl.store(RES_OUT + b * ro_sb + s * ro_ss + cols, res_bf16, mask=mask)
            if INTERMEDIATE_ROUND:
                # eager produced a bf16 residual tensor here; the norm consumed
                # the rounded values.
                acc = res_bf16.to(tl.float32)
        else:
            tl.store(RES_OUT + b * ro_sb + s * ro_ss + cols, acc, mask=mask)

        mean = tl.sum(tl.where(mask, acc, 0.0), axis=0) / H
        diff = tl.where(mask, acc - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / H
        xhat = diff * tl.rsqrt(var + eps)
        if HAS_AFFINE:
            xhat = xhat * tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_BIAS:
                xhat = xhat + tl.load(B + cols, mask=mask, other=0.0).to(tl.float32)

        if HAS_MOD:
            if INTERMEDIATE_ROUND and OUT_BF16:
                # eager rounded the norm output to bf16 before modulating.
                xhat = xhat.to(tl.bfloat16).to(tl.float32)
            sc = tl.load(SCALE + b * sc_sb + s * sc_ss + cols, mask=mask, other=0.0).to(tl.float32)
            sh = tl.load(SHIFT + b * sh_sb + s * sh_ss + cols, mask=mask, other=0.0).to(tl.float32)
            xhat = xhat * (1.0 + sc) + sh

        if OUT_BF16:
            xhat = xhat.to(tl.bfloat16)
        tl.store(OUT + b * o_sb + s * o_ss + cols, xhat, mask=mask)


def _broadcast_strides(t: torch.Tensor, batch: int, seq: int, hidden: int) -> tuple[int, int] | None:
    """(batch_stride, seq_stride) for a [B|1, S|1, H] tensor, or None if unsupported.

    The last dim must equal ``hidden`` exactly: the kernel indexes columns ``0..hidden-1``, so any other
    size would silently read the wrong elements instead of raising.
    """
    if t.dim() != 3 or t.stride(-1) != 1 or t.shape[-1] != hidden:
        return None
    tb, ts, _ = t.shape
    if tb not in (1, batch) or ts not in (1, seq):
        return None
    return (t.stride(0) if tb == batch else 0, t.stride(1) if ts == seq else 0)


def _modulation_supported(t: torch.Tensor, residual: torch.Tensor) -> bool:
    return (t.dtype in (torch.float32, residual.dtype) and t.is_cuda
            and _broadcast_strides(t, *residual.shape) is not None)


def fused_path_supported(
    residual: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor | int,
    shift: torch.Tensor | None,
    scale: torch.Tensor | None,
    norm: torch.nn.Module,
) -> bool:
    """Cheap eligibility check; any False falls back to the eager path."""
    if not _HAS_TRITON or not envs.FASTVIDEO_ENABLE_FUSED_NORM.get() or envs.FASTVIDEO_DISABLE_FUSED_NORM.get():
        return False
    if torch.is_grad_enabled():
        return False
    if torch.compiler.is_compiling():
        # Dynamo must not trace into the Triton launcher. Until this kernel is a
        # torch.library.custom_op + register_fake like those in
        # fastvideo/models/dits/minimax_h3_fusions/modulation.py, compiled
        # forwards take the eager path.
        return False
    # LayerNorm family only (RMS keeps its own path); weight/bias fp32 as
    # FP32LayerNorm guarantees after .float().
    if not isinstance(norm, torch.nn.LayerNorm):
        return False
    if residual.dim() != 3 or residual.shape != x.shape:
        return False
    if residual.dtype != x.dtype or residual.dtype not in _SUPPORTED_STREAM_DTYPES:
        return False
    if not (residual.is_cuda and x.is_cuda and residual.is_contiguous() and x.is_contiguous()):
        return False
    hidden = residual.shape[-1]
    if hidden > _MAX_HIDDEN or norm.normalized_shape != (hidden, ):
        return False
    if not (_modulation_supported(gate, residual) if isinstance(gate, torch.Tensor) else gate == 1):
        return False
    if shift is None or scale is None:
        return shift is scale
    return _modulation_supported(shift, residual) and _modulation_supported(scale, residual)


def fused_residual_norm_mod(
    residual: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor | int,
    shift: torch.Tensor | None,
    scale: torch.Tensor | None,
    norm: torch.nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the fused kernel. Caller must have checked fused_path_supported().

    Returns (modulated_or_normalized, residual_out), both in the stream dtype.
    """
    batch, seq, hidden = residual.shape
    out_bf16 = residual.dtype == torch.bfloat16
    out = torch.empty_like(residual)
    res_out = torch.empty_like(residual)

    gate_is_tensor = isinstance(gate, torch.Tensor)
    has_mod = shift is not None
    # Eager promotion keeps the chain fp32 (no intermediate rounding) exactly
    # when the gate is a fp32 tensor; the scalar-1 gate path materializes
    # stream-dtype intermediates.
    intermediate_round = (not gate_is_tensor or gate.dtype == residual.dtype) and out_bf16

    gate_strides = _broadcast_strides(gate, batch, seq, hidden) if gate_is_tensor else (0, 0)
    shift_strides = _broadcast_strides(shift, batch, seq, hidden) if has_mod else (0, 0)  # type: ignore[arg-type]
    scale_strides = _broadcast_strides(scale, batch, seq, hidden) if has_mod else (0, 0)  # type: ignore[arg-type]
    weight, bias = norm.weight, norm.bias
    block_h = triton.next_power_of_2(hidden)
    # The residual is an unused placeholder pointer for every absent input.
    kernel = _fused_residual_norm_mod_kernel[(batch * seq, )]
    kernel(x,
           residual,
           gate if gate_is_tensor else residual,
           residual if weight is None else weight,
           residual if bias is None else bias,
           shift if has_mod else residual,
           scale if has_mod else residual,
           out,
           res_out,
           seq,
           hidden,
           *x.stride()[:2],
           *residual.stride()[:2],
           *gate_strides,
           *shift_strides,
           *scale_strides,
           *out.stride()[:2],
           *res_out.stride()[:2],
           norm.eps,
           HAS_GATE_TENSOR=gate_is_tensor,
           INTERMEDIATE_ROUND=intermediate_round,
           HAS_AFFINE=weight is not None,
           HAS_BIAS=bias is not None,
           HAS_MOD=has_mod,
           OUT_BF16=out_bf16,
           BLOCK_H=block_h,
           num_warps=4 if block_h <= 2048 else 8)
    return out, res_out
