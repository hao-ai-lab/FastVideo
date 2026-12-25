# SPDX-License-Identifier: Apache-2.0
"""Share the value read between exact tile pooling and transposed Sage FP4 packing.

For BF16 tile-64/128 pooling, ATen uses four accumulators on each of four warp rows. Keep that addition order,
including the final (0+2)+(1+3) reduction, instead of a tree sum. Quantization independently reduces the maximum of
16 consecutive tokens and uses Sage's transposed 64-row scale layout. The Sage helpers are shared by the K/Q kernels.
"""
import torch
import triton
import triton.language as tl

from .swiglu_quant import _pack_fp4, _rcp


@triton.jit
def _left_four(x, BLOCK: tl.constexpr):
    even, odd = tl.split(tl.reshape(x, (BLOCK, 2, 2)))
    a0, a2 = tl.split(even)
    a1, a3 = tl.split(odd)
    return ((a0 + a1) + a2) + a3


@triton.jit
def _aten_sum(acc, BLOCK: tl.constexpr):
    # Combine ATen's [4 accumulators x 4 warps, BLOCK] partial sums.
    even, odd = tl.split(tl.reshape(tl.trans(acc), (BLOCK, 4, 2, 2)))
    y0, y2 = tl.split(even)
    y1, y3 = tl.split(odd)
    y0, y1 = _left_four(y0, BLOCK), _left_four(y1, BLOCK)
    y2, y3 = _left_four(y2, BLOCK), _left_four(y3, BLOCK)
    return (y0 + y2) + (y1 + y3)


@triton.jit
def _sage_scale(maximum):
    sf = (maximum * (1.0 / 6.0)).to(tl.float8e4nv)
    return sf, tl.where(sf.to(tl.float32) == 0, 0, _rcp(sf.to(tl.float32)))


@triton.jit
def _sage_rows(x, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    # Q/K layout: groups of 16 features per row.
    groups = tl.reshape(x, (ROWS, WIDTH // 16, 16))
    sf, inverse = _sage_scale(tl.max(tl.abs(groups), 2))
    return _pack_fp4(tl.reshape(groups * inverse[:, :, None], (ROWS, WIDTH // 2, 2))), sf


@triton.jit
def _sage_tokens(x, WIDTH: tl.constexpr):
    # Transposed V layout: one group of 16 tokens per feature.
    sf, inverse = _sage_scale(tl.max(tl.abs(x), 0))
    return _pack_fp4(tl.trans(tl.reshape(x * inverse[None, :], (8, 2, WIDTH)), (0, 2, 1))), sf


@triton.jit
def _sage_scale_index(row, group, WIDTH: tl.constexpr):
    # Sage's 64-row scale swizzle; the transposed V layout passes (feature, token group, sequence length).
    return ((row // 64) * (64 * WIDTH // 16) + (group // 4) * 256 + group % 4 + (row % 64 // 16) * 4
            + (row % 16) * 16)


@triton.jit
def _pool_and_quantize(X, VALID, POOL, CODES, SCALES,
                       SB: tl.constexpr, SS: tl.constexpr, SH: tl.constexpr,
                       S: tl.constexpr, H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, WIDE: tl.constexpr,
                       INPUT_INDEX=None, GATHER_INPUT: tl.constexpr = False, TILE: tl.constexpr = 64):
    tile, batch = tl.program_id(1), tl.program_id(2)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if WIDE:
        tile, batch, col = tile.to(tl.int64), batch.to(tl.int64), col.to(tl.int64)
    row = tl.arange(0, 16)
    head, dim = col // D, col % D
    acc = tl.full((16, BLOCK), 0, tl.float32)
    for i in tl.static_range(TILE // 16):
        token = tile * TILE + i * 16 + row
        source = tl.load(INPUT_INDEX + token) if GATHER_INPUT else token
        x = tl.load(X + batch * SB + source[:, None] * SS + head[None, :] * SH + dim[None, :],
                    (col[None, :] < H * D) & (source[:, None] >= 0), other=0).to(tl.float32)
        acc = acc + x
        codes, sf = _sage_tokens(x, BLOCK)
        offset = (((batch * H + head[None, :]) * D + dim[None, :]) * (S // 2)
                  + tile * (TILE // 2) + i * 8 + tl.arange(0, 8)[:, None])
        tl.store(CODES + offset, codes, col[None, :] < H * D)
        offset = (batch * H + head) * D * (S // 16) + _sage_scale_index(dim, tile * (TILE // 16) + i, S)
        tl.store(SCALES + offset, sf, col < H * D)
    count = tl.load(VALID + tile).to(tl.float32)
    tl.store(POOL + ((batch * (S // TILE) + tile) * H * D) + col, tl.div_rn(_aten_sum(acc, BLOCK), count), col < H * D)


def _is_row_map(index: torch.Tensor, rows: int, device: torch.device) -> bool:
    return (index.shape == (rows,) and index.device == device and index.dtype in (torch.int32, torch.int64)
            and index.is_contiguous())


def pool_quantize_values(
    value: torch.Tensor, valid: torch.Tensor, input_index: torch.Tensor | None = None, *, tile_elems: int = 64,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Return FP32 tile means and contiguous native FP4 V codes/scales.

    All logical rows must be present. Values must have unit feature stride and 128-wide heads; token rows and heads
    may be strided. This is an eager, inference-only Blackwell path.
    """
    if (value.ndim != 4 or not value.is_cuda or value.dtype != torch.bfloat16
            or value.shape[-1] != 128 or value.stride(-1) != 1
            or (input_index is None and value.shape[1] % 128)):
        raise ValueError("Value preparation requires CUDA BF16 BSHD, head-128 and padded token rows")
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        raise RuntimeError("Value preparation requires eager inference")
    if tile_elems not in (64, 128):
        raise ValueError("Value preparation supports 64- and 128-token tiles")
    batch, seq_len, heads, dim = value.shape
    if input_index is not None:
        seq_len = input_index.numel()
        if seq_len % 128 or not _is_row_map(input_index, seq_len, value.device):
            raise ValueError("Compact values require a contiguous aligned integer row map")
    if not _is_row_map(valid, seq_len // tile_elems, value.device):
        raise ValueError("Value preparation requires contiguous integer tile validity counts")
    pooled = torch.empty((batch, seq_len // tile_elems, heads, dim), device=value.device, dtype=torch.float32)
    codes = torch.empty((batch, heads, dim, seq_len // 2), device=value.device, dtype=torch.uint8)
    scales = torch.empty((batch, heads, dim, seq_len // 16), device=value.device, dtype=torch.float8_e4m3fn)
    # Keep wide indexing for large/strided batches without charging small clips
    # for 64-bit vector arithmetic on every packed value.
    span = 1 + sum((size - 1) * stride for size, stride in zip(value.shape, value.stride(), strict=True))
    span = max(span, batch * seq_len * heads * dim)
    block = 128 if input_index is not None else 32
    _pool_and_quantize[(triton.cdiv(heads * dim, block), seq_len // tile_elems, batch)](
        value, valid, pooled, codes, scales, *value.stride()[:3], seq_len, heads, dim, block, span >= 2**31,
        INPUT_INDEX=input_index, GATHER_INPUT=input_index is not None, TILE=tile_elems, num_warps=4,
    )
    return pooled.permute(0, 2, 1, 3), (codes, scales)
