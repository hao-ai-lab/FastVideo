# SPDX-License-Identifier: Apache-2.0
"""Prepare exact pooled/FP4 queries while retaining BF16 only for dense prefix attention."""
import torch
import triton
import triton.language as tl

from .key_quant import _fp8_round_trip
from .tile_pool import _tile_sum
from .value_quant import _is_row_map, _sage_rows, _sage_scale_index


@triton.jit
def _norm_rope(x, W, C, S, row, valid, eps, ROTARY: tl.constexpr, ROWS: tl.constexpr):
    """RMSNorm and partial RoPE of ``[ROWS, 128]`` FP32 heads in the scalar-row kernel's four-warp sum order.

    That kernel reduces the offsets 16..1 within each 32-lane warp, then its four warp sums at 64 and 32. A plain
    ``tl.sum`` picks another tree and changes BF16 rounding at a few inputs.
    """
    cols = tl.arange(0, 128)[None, :]
    squared = x * x
    for shift in tl.static_range(5):
        squared = squared + tl.gather(squared, tl.broadcast_to(cols ^ (16 >> shift), (ROWS, 128)), axis=1)
    for shift in tl.static_range(2):
        squared = squared + tl.gather(squared, tl.broadcast_to(cols ^ (64 >> shift), (ROWS, 128)), axis=1)
    variance = tl.gather(squared, tl.full((ROWS, 1), 0, tl.int32), axis=1) / 128
    normalized = x * tl.rsqrt(variance + eps) * tl.load(W + cols).to(tl.float32)
    first_half = cols < ROTARY // 2
    partner = tl.where(first_half, cols + ROTARY // 2, cols - ROTARY // 2)
    partner_normalized = tl.gather(normalized, tl.broadcast_to(partner, (ROWS, 128)), axis=1)
    rotated = tl.where(first_half, -partner_normalized, partner_normalized)
    rotary_mask = valid & (cols < ROTARY)
    cos = tl.load(C + row * ROTARY + cols, rotary_mask, other=1).to(tl.float32)
    sin = tl.load(S + row * ROTARY + cols, rotary_mask, other=0).to(tl.float32)
    return tl.where(cols < ROTARY, normalized * cos + rotated * sin, normalized)


@triton.jit
def _query_pool_kernel(Prefix, X, W, C, S, Index, Pool, Valid, Codes, Scales, eps, HEADS: tl.constexpr,
                       ROWS: tl.constexpr, INPUT_ROWS: tl.constexpr, ROTARY: tl.constexpr, R: tl.constexpr,
                       TILE_START: tl.constexpr, GATHER_INPUT: tl.constexpr, PREFIX: tl.constexpr,
                       PREFIX_FP8: tl.constexpr, PACK_FP4: tl.constexpr, PACK_PREFIX_FP8: tl.constexpr,
                       START: tl.constexpr, PACK_STRIDE: tl.constexpr):
    # int64, like the sibling kernels: with int32 program ids, the flattened
    # offsets wrap once the input reaches 2**31 elements (H3's 56 heads x 128
    # head_dim crosses that at batch*seq >= 299_593 tokens per rank) and the
    # loads/stores below become out-of-bounds.
    tile = tl.program_id(0).to(tl.int64) + TILE_START
    head = tl.program_id(1)
    batch = tl.program_id(2).to(tl.int64)
    row = tile * R + tl.arange(0, R)[:, None]
    cols = tl.arange(0, 128)[None, :]
    if GATHER_INPUT:
        source = tl.load(Index + row, row < ROWS, other=-1).to(tl.int64)
    else:
        source = row
    x = tl.load(X + ((batch * INPUT_ROWS + source) * HEADS + head) * 128 + cols, (row < ROWS) & (source >= 0),
                other=0.0).to(tl.float32)
    output = _norm_rope(x, W, C, S, row, row < ROWS, eps, ROTARY, R).to(tl.bfloat16)
    rounded = output.to(tl.float32)
    if PREFIX > 0:
        if tile * R < PREFIX:
            prefix_value = _fp8_round_trip(rounded).to(tl.bfloat16) if PREFIX_FP8 else output
            tl.store(Prefix + ((batch * PREFIX + row) * HEADS + head) * 128 + cols, prefix_value, row < PREFIX)
    count = tl.load(Valid + tile).to(tl.float32)
    pool_offset = ((batch * (ROWS // R) + tile) * HEADS + head) * 128
    tl.store(Pool + pool_offset + tl.arange(0, 128), tl.div_rn(_tile_sum(rounded, R), count))
    if PACK_FP4:
        if PACK_PREFIX_FP8:
            # The dense-prefix kernel consumes the FP8-roundtripped BF16 prefix the
            # caller stores in ``Prefix``; quantize that same rounded value here so the
            # codes match ``scale_and_quant_fp4(prefix.transpose(1, 2))`` bit-for-bit
            # (verified against fp4quant_cuda.scaled_fp4_quant on the real shape).
            rounded = _fp8_round_trip(rounded).to(tl.bfloat16).to(tl.float32)
        packed, sf = _sage_rows(rounded, R, 128)
        qrow = row - START
        base = (batch * HEADS + head) * PACK_STRIDE
        tl.store(Codes + (base + qrow) * 64 + tl.arange(0, 64)[None, :], packed, qrow >= 0)
        tl.store(Scales + base * 8 + _sage_scale_index(qrow, tl.arange(0, 8)[None, :], 128), sf, qrow >= 0)


def prepare_pooled_queries(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float,
    input_index: torch.Tensor | None, valid: torch.Tensor, prefix_rows: int, *, tile_elems: int = 64,
    prefix_fp8: bool = False, split_prefix: bool = False, prefix_fp4: bool = False,
    skip_prefix_store: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor,
           tuple[torch.Tensor, torch.Tensor] | None]:
    """Return BF16 prefix queries, FP4 video queries, exact FP32 tile means and optional FP4 prefix.

    The native suffix starts at the preceding 128-token boundary, so its FP4
    data also includes a half-prefix block when the prefix ends on tile 64.
    An absent row map reads padded projection rows directly.
    Omni tile-128 callers may also fuse the existing prefix FP8 round trip.
    Splitting the prefix and suffix launches specializes away unused packing
    and prefix stores while retaining every consumed value and tile sum.
    Pooling and native codes always use the original BF16-normalized queries.
    No BF16 video-query intermediate is needed by either attention branch.

    ``prefix_fp4`` additionally emits the dense-prefix FP4 query codes/scales
    (``[B, H, prefix_rows, 64]`` + ``[B, H, prefix_rows, 8]``) from the same
    kernel, bit-identical to ``scale_and_quant_fp4(prefix.transpose(1, 2))``,
    so the dense Omni prefix path no longer re-quantizes Q in the consumer.
    """
    from .qknorm_rope import _validate_inputs

    if x.ndim != 4 or (input_index is not None and input_index.ndim != 1):
        raise ValueError("Pooled queries require BSHD input and a one-dimensional row map")
    rows = x.shape[1] if input_index is None else input_index.numel()
    shape_view = x[:, :1].expand(-1, rows, -1, -1)
    batch, _, heads, dim, rotary_dim = _validate_inputs(shape_view, weight, cos, sin, eps)
    if (not x.is_cuda or x.dtype != torch.bfloat16 or dim != 128 or rows % 128
            or tile_elems not in (64, 128) or (prefix_fp8 and tile_elems != 128)
            or (input_index is not None and not _is_row_map(input_index, rows, x.device))):
        raise ValueError("Pooled queries require CUDA BF16 head-128 and an aligned integer row map")
    if (not _is_row_map(valid, rows // tile_elems, x.device) or prefix_rows <= 0 or prefix_rows >= rows
            or prefix_rows % tile_elems):
        raise ValueError("Pooled queries require tile validity and a nonempty aligned prefix")
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        raise RuntimeError("Pooled query preparation requires eager inference")
    if split_prefix and (tile_elems != 128 or not prefix_fp8):
        raise ValueError("Split query preparation requires tile-128 FP8 prefix queries")
    if prefix_fp4 and (not split_prefix or not prefix_fp8):
        raise ValueError("Prefix FP4 query packing requires split tile-128 FP8 prefix queries")
    if skip_prefix_store and not prefix_fp4:
        raise ValueError("Skipping the BF16 prefix store requires the FP4 prefix query emission")
    x, weight, cos, sin = (t.contiguous() for t in (x, weight, cos, sin))
    start = prefix_rows // 128 * 128

    def fp4_buffers(length: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (torch.empty((batch, heads, length, 64), device=x.device, dtype=torch.uint8),
                torch.empty((batch, heads, length, 8), device=x.device, dtype=torch.float8_e4m3fn))

    tiles, stored_rows = rows // tile_elems, 0 if skip_prefix_store else prefix_rows
    prefix = torch.empty((batch, prefix_rows, heads, dim), device=x.device, dtype=x.dtype)
    video = fp4_buffers(rows - start)
    pooled = torch.empty((batch, tiles, heads, dim), device=x.device, dtype=torch.float32)
    packed_prefix = fp4_buffers(prefix_rows) if prefix_fp4 else None
    # (first_tile, tiles, stored_prefix_rows, prefix_fp8, pack, pack_prefix_fp8, pack_start, pack_stride, outputs)
    launches = ((0, tiles, stored_rows, prefix_fp8, True, False, start, rows - start, video),)
    if split_prefix:
        split = prefix_rows // tile_elems
        launches = ((0, split, stored_rows, True, prefix_fp4, prefix_fp4, 0, prefix_rows, packed_prefix or video),
                    (split, tiles - split, 0, False, True, False, start, rows - start, video))
    for first_tile, count, stored, fp8, pack, pack_prefix_fp8, pack_start, pack_stride, outputs in launches:
        _query_pool_kernel[(count, heads, batch)](
            prefix, x, weight, cos, sin, input_index, pooled, valid, *outputs, eps, HEADS=heads, ROWS=rows,
            INPUT_ROWS=x.shape[1], ROTARY=rotary_dim, R=tile_elems, TILE_START=first_tile,
            GATHER_INPUT=input_index is not None, PREFIX=stored, PREFIX_FP8=fp8, PACK_FP4=pack,
            PACK_PREFIX_FP8=pack_prefix_fp8, START=pack_start, PACK_STRIDE=pack_stride, num_warps=8,
        )
    return prefix, video, pooled.permute(0, 2, 1, 3), packed_prefix
