# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

FP8_MAX = 448.0
FP8_MIN_SCALE = 1.0 / (FP8_MAX * 512.0)


@functools.cache
def rowwise_scaled_mm_is_slow() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 9)


@triton.jit
def _rowwise_fp8_kernel(src_ptr, dst_ptr, scale_ptr, width, src_stride, dst_stride, TILE_K: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    src_row = src_ptr + r * src_stride
    peak = tl.zeros((TILE_K, ), dtype=tl.float32)
    for col0 in range(0, width, TILE_K):
        c = col0 + tl.arange(0, TILE_K)
        vals = tl.load(src_row + c, mask=c < width, other=0.0).to(tl.float32)
        peak = tl.maximum(peak, tl.abs(vals))
    row_scale = tl.maximum(tl.max(peak, axis=0) / 448.0, 1.0 / (448.0 * 512.0))
    tl.store(scale_ptr + r, row_scale)
    rcp = 1.0 / row_scale
    dst_row = dst_ptr + r * dst_stride
    for col0 in range(0, width, TILE_K):
        c = col0 + tl.arange(0, TILE_K)
        scaled = tl.load(src_row + c, mask=c < width, other=0.0).to(tl.float32) * rcp
        clamped = tl.minimum(tl.maximum(scaled, -448.0), 448.0)
        tl.store(dst_row + c, clamped.to(tl.float8e4nv), mask=c < width)


def quantize_rowwise_fp8(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    src = x_2d.contiguous()
    rows, cols = src.shape
    q = torch.empty((rows, cols), device=src.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((rows, 1), device=src.device, dtype=torch.float32)
    if rows > 0:
        _rowwise_fp8_kernel[(rows, )](src, q, s, cols, src.stride(0), q.stride(0), TILE_K=1024, num_warps=4)
    return q, s


@triton.jit
def _epilogue_scale_kernel(mat_ptr, row_s_ptr, col_s_ptr, rows, cols, TILE_M: tl.constexpr, TILE_N: tl.constexpr):
    r = tl.program_id(0).to(tl.int64) * TILE_M + tl.arange(0, TILE_M)
    c = tl.program_id(1) * TILE_N + tl.arange(0, TILE_N)
    valid = (r[:, None] < rows) & (c[None, :] < cols)
    addrs = mat_ptr + r[:, None] * cols + c[None, :]
    cur = tl.load(addrs, mask=valid, other=0.0).to(tl.float32)
    rs = tl.load(row_s_ptr + r, mask=r < rows, other=0.0)
    cs = tl.load(col_s_ptr + c, mask=c < cols, other=0.0)
    tl.store(addrs, (cur * rs[:, None] * cs[None, :]).to(mat_ptr.dtype.element_ty), mask=valid)


def scaled_mm_token_channel(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    w_fp8_t: torch.Tensor,
    w_scale: torch.Tensor,
) -> torch.Tensor:
    unit = torch.ones((), device=x_fp8.device, dtype=torch.float32)
    res = torch._scaled_mm(x_fp8, w_fp8_t, scale_a=unit, scale_b=unit, out_dtype=torch.bfloat16)
    mat = res[0] if isinstance(res, tuple) else res
    rows, cols = mat.shape
    _epilogue_scale_kernel[(triton.cdiv(rows, 64), triton.cdiv(cols, 128))](mat,
                                                                            x_scale.reshape(-1),
                                                                            w_scale.reshape(-1),
                                                                            rows,
                                                                            cols,
                                                                            TILE_M=64,
                                                                            TILE_N=128)
    return mat
