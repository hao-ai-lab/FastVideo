# SPDX-License-Identifier: Apache-2.0
"""Fused FP8 (e4m3fn) activation quantization for the generic FP8 linear path.

Same math as the eager formulas in ``fp8_config`` in one pass (rowwise) or an
``aminmax`` reduction plus one pass (tensorwise), 3-5x faster at MiniMax-H3 shapes.

A NaN anywhere in a row (rowwise) or in the tensor (tensorwise) makes its scale and
FP8 values NaN, as in the eager formulas. Triton's default ``maximum``/``minimum``
and ``tl.max`` return the non-NaN operand, so every max, min and clamp below asks
for NaN propagation.
"""
from __future__ import annotations

import torch

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = float(torch.finfo(FP8_DTYPE).max)  # 448.0
FP8_MIN_SCALE = 1.0 / (FP8_MAX * 512.0)

try:
    import triton
    import triton.language as tl
    # The kernels need propagate_nan= on tl.maximum/minimum (tl.PropagateNan),
    # which older Tritons lack; without it fall back to the eager formulas.
    _HAS_TRITON = hasattr(tl, "PropagateNan")
except Exception:  # noqa: BLE001
    _HAS_TRITON = False

if _HAS_TRITON:

    @triton.jit
    def _max_keep_nan(a, b):
        return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)

    @triton.jit
    def _clamp_keep_nan(x, FP8_MAX: tl.constexpr):
        return tl.minimum(_max_keep_nan(x, -FP8_MAX), FP8_MAX, propagate_nan=tl.PropagateNan.ALL)

    @triton.jit
    def _rowwise_quant_kernel(x_ptr, out_ptr, scale_ptr, K, stride_x, stride_out, FP8_MAX: tl.constexpr,
                              MIN_SCALE: tl.constexpr, BLOCK: tl.constexpr):
        """One program per row: amax, then scale/clamp/cast. Re-reading the row keeps K free of the register tile."""
        # int64 offsets: M * K can pass 2^31 elements on long videos.
        row = tl.program_id(0).to(tl.int64)
        x_row = x_ptr + row * stride_x
        amax = tl.zeros([BLOCK], dtype=tl.float32)
        for start in range(0, K, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            x = tl.load(x_row + offs, mask=offs < K, other=0.0).to(tl.float32)
            amax = _max_keep_nan(amax, tl.abs(x))
        scale = _max_keep_nan(tl.reduce(amax, 0, _max_keep_nan) / FP8_MAX, MIN_SCALE)
        inv = 1.0 / scale
        out_row = out_ptr + row * stride_out
        for start in range(0, K, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            x = tl.load(x_row + offs, mask=offs < K, other=0.0).to(tl.float32)
            y = _clamp_keep_nan(x * inv, FP8_MAX)
            tl.store(out_row + offs, y.to(out_ptr.dtype.element_ty), mask=offs < K)
        tl.store(scale_ptr + row, scale)

    @triton.jit
    def _scale_cast_kernel(x_ptr, out_ptr, inv_scale_ptr, n_elements, FP8_MAX: tl.constexpr, BLOCK: tl.constexpr):
        """Tensorwise second pass: one read, one FP8 write."""
        # int64 offsets: n can pass 2^31 elements.
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = _clamp_keep_nan(x * tl.load(inv_scale_ptr), FP8_MAX)
        tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


def triton_quant_available(x: torch.Tensor) -> bool:
    return _HAS_TRITON and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)


def quantize_rowwise_fused(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns ``(x_fp8 [M, K], x_scale [M, 1] float32)``; one kernel launch."""
    x = x_2d.contiguous()
    m, k = x.shape
    out = torch.empty((m, k), dtype=FP8_DTYPE, device=x.device)
    scale = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    constants = {"FP8_MAX": FP8_MAX, "MIN_SCALE": FP8_MIN_SCALE, "BLOCK": min(4096, triton.next_power_of_2(k))}
    if m:
        _rowwise_quant_kernel[(m, )](x, out, scale, k, x.stride(0), out.stride(0), **constants, num_warps=8)
    return out, scale


def quantize_tensorwise_fused(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns ``(x_fp8 [M, K], x_scale [1] float32)``; an ``aminmax`` reduction + one pass."""
    x = x_2d.contiguous()
    # aminmax, maximum and clamp all propagate NaN, as the eager amax does.
    lo, hi = torch.aminmax(x)
    scale = (torch.maximum(lo.abs(), hi.abs()).float() / FP8_MAX).clamp(min=FP8_MIN_SCALE).view(1)
    out = torch.empty_like(x, dtype=FP8_DTYPE)
    n, block = x.numel(), 4096
    grid = (triton.cdiv(n, block), )
    _scale_cast_kernel[grid](x, out, 1.0 / scale, n, FP8_MAX=FP8_MAX, BLOCK=block, num_warps=8)
    return out, scale
