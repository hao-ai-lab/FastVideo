# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _int8_dequant_bias_kernel(
    acc_ptr,
    row_scale_ptr,
    col_scale_ptr,
    bias_ptr,
    out_ptr,
    n_rows: tl.constexpr,
    n_cols: tl.constexpr,
    row_scale_stride: tl.constexpr,
    col_scale_stride: tl.constexpr,
    add_bias: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    r = idx // n_cols
    c = idx % n_cols
    in_bounds = r < n_rows

    val = tl.load(acc_ptr + idx, mask=in_bounds, other=0).to(tl.float32)
    rs = tl.load(row_scale_ptr + r * row_scale_stride, mask=in_bounds, other=0).to(tl.float32)
    cs = tl.load(col_scale_ptr + c * col_scale_stride).to(tl.float32)

    # Separate RN ops preserve the exact FP32 rounding boundaries of the reference epilogue.
    res = libdevice.mul_rn(libdevice.mul_rn(val, rs), cs)
    if add_bias:
        res = libdevice.add_rn(res, tl.load(bias_ptr + c).to(tl.float32))
    tl.store(out_ptr + idx, res, mask=in_bounds)


def fused_int8_dequant_bias(
    acc: torch.Tensor,
    x_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    dtype: torch.dtype,
) -> torch.Tensor:
    if not (acc.is_cuda and acc.dtype == torch.int32 and acc.is_contiguous()):
        raise ValueError("INT8 VAE epilogue requires a contiguous CUDA INT32 matrix")
    rows, cols = acc.shape
    if x_scale.shape != (rows, 1) or weight_scale.shape != (cols, 1):
        raise ValueError("INT8 VAE epilogue requires per-row and per-output-channel scales")
    if x_scale.device != acc.device or weight_scale.device != acc.device:
        raise ValueError("INT8 VAE epilogue scales must be on the accumulator device")
    if bias is not None and (bias.device != acc.device or bias.shape != (cols,) or not bias.is_contiguous()):
        raise ValueError("INT8 VAE epilogue bias must be contiguous on the accumulator device")
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("INT8 VAE epilogue supports FP32, FP16 and BF16 outputs")

    result = torch.empty((rows, cols), device=acc.device, dtype=dtype)
    total = rows * cols
    if total > 0:
        _int8_dequant_bias_kernel[(triton.cdiv(total, 1024),)](
            acc,
            x_scale,
            weight_scale,
            acc if bias is None else bias,
            result,
            rows,
            cols,
            x_scale.stride(0),
            weight_scale.stride(0),
            bias is not None,
            BLOCK_SIZE=1024,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return result
