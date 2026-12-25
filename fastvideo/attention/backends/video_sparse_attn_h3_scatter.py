# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

HAVE_TRITON = triton is not None
_TILE_S = 64

if HAVE_TRITON:

    @triton.jit
    def _heads_first_scatter_kernel(
        src_ptr,
        dst_ptr,
        slot_ptr,
        seq_len,
        sb,
        ss,
        sh,
        db,
        dh,
        ds,
        HEAD_DIM: tl.constexpr,
        TILE_S: tl.constexpr,
    ):
        r = tl.program_id(0) * TILE_S + tl.arange(0, TILE_S)
        head = tl.program_id(1).to(tl.int64)
        batch = tl.program_id(2).to(tl.int64)
        valid = r < seq_len
        dst_r = tl.load(slot_ptr + r, mask=valid, other=0).to(tl.int64)
        d = tl.arange(0, HEAD_DIM)
        vals = tl.load(src_ptr + batch * sb + r[:, None].to(tl.int64) * ss + head * sh + d[None, :], mask=valid[:, None])
        tl.store(dst_ptr + batch * db + head * dh + dst_r[:, None] * ds + d[None, :], vals, mask=valid[:, None])


def supports_heads_first_scatter(x: torch.Tensor, slots: torch.Tensor) -> bool:
    d = x.shape[-1]
    return (
        HAVE_TRITON
        and x.is_cuda
        and x.dim() == 4
        and x.stride(-1) == 1
        and d > 0
        and (d & (d - 1)) == 0
        and slots.is_cuda
        and slots.dim() == 1
        and slots.shape[0] == x.shape[1]
        and slots.is_contiguous()
    )


def scatter_rows_heads_first(x: torch.Tensor, slots: torch.Tensor, buffer: torch.Tensor) -> None:
    b, s, h, d = x.shape
    _heads_first_scatter_kernel[(triton.cdiv(s, _TILE_S), h, b)](
        x,
        buffer,
        slots,
        s,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        buffer.stride(0),
        buffer.stride(1),
        buffer.stride(2),
        HEAD_DIM=d,
        TILE_S=_TILE_S,
    )


__all__ = ["HAVE_TRITON", "scatter_rows_heads_first", "supports_heads_first_scatter"]
