# SPDX-License-Identifier: Apache-2.0
"""Share SP FP8 receive reads across BF16 expansion, tile pooling and Q/V FP4 packing."""
import torch
import triton
import triton.language as tl

from fastvideo.distributed.async_collectives import PeerSlices

from .value_quant import _aten_sum, _sage_rows, _sage_scale_index, _sage_tokens


@triton.jit
def _receive_all(Payload, Scale, Inverse, Valid, Out, Pool, Codes, Scales, QCodes, QScales, ROWS: tl.constexpr,
                 S: tl.constexpr, H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, START: tl.constexpr,
                 Remote=None, PAIR: tl.constexpr = False, RANK: tl.constexpr = 0,
                 QUERY_ROWS: tl.constexpr = -1, PrefixOut=None, PrefixInverse=None,
                 PREFIX_VALUES: tl.constexpr = False, STORE_KEYS: tl.constexpr = True):
    tile = tl.program_id(1)
    projection = tl.program_id(2)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.arange(0, 16)
    head = col // D
    acc = tl.full((16, BLOCK), 0, tl.float32)
    for i in tl.static_range(4):
        token = tile * 64 + i * 16 + row
        source = tl.load(Inverse + token)
        packed = (source // ROWS * 3 + projection) * ROWS + source % ROWS
        valid = (col[None, :] < H * D) & (source[:, None] >= 0)
        if PAIR:
            local_offset = (projection * ROWS + source % ROWS)[:, None] * H * D + col[None, :]
            pointer = tl.where((source // ROWS)[:, None] == RANK, Payload + local_offset, Remote + local_offset)
        else:
            pointer = Payload + packed[:, None] * H * D + col[None, :]
        value = tl.load(pointer, valid, other=0.0).to(tl.float32)
        scale = tl.load(Scale + packed[:, None] * H + head[None, :], valid, other=0)
        x = (value * scale).to(tl.bfloat16).to(tl.float32)
        store_mask = (col[None, :] < H * D) & (STORE_KEYS | (projection != 1))
        if QUERY_ROWS >= 0:
            store_mask = store_mask & ((projection != 0) | (token[:, None] < QUERY_ROWS))
        if PREFIX_VALUES and projection == 2:
            destination = tl.load(PrefixInverse + token)
            tl.store(PrefixOut + destination[:, None] * H * D + col[None, :], x,
                     (col[None, :] < H * D) & (destination[:, None] >= 0))
        else:
            tl.store(Out + (projection * S + token[:, None]) * H * D + col[None, :], x, store_mask)
        acc = acc + x
        if projection == 2:
            codes, sf = _sage_tokens(x, BLOCK)
            offset = col[None, :] * (S // 2) + tile * 32 + i * 8 + tl.arange(0, 8)[:, None]
            tl.store(Codes + offset, codes, col[None, :] < H * D)
            offset = head * D * (S // 16) + _sage_scale_index(col % D, tile * 4 + i, S)
            tl.store(Scales + offset, sf, col < H * D)
        elif projection == 0:
            packed_q, sf = _sage_rows(x, 16, BLOCK)
            qrow = token - START
            qseq: tl.constexpr = S - START
            qcol = tl.program_id(0) * (BLOCK // 2) + tl.arange(0, BLOCK // 2)
            qhead, qdim = qcol // (D // 2), qcol % (D // 2)
            tl.store(QCodes + (qhead[None, :] * qseq + qrow[:, None]) * (D // 2) + qdim[None, :], packed_q,
                     (qrow[:, None] >= 0) & (qcol[None, :] < H * D // 2))
            group = tl.program_id(0) * (BLOCK // 16) + tl.arange(0, BLOCK // 16)
            qhead, qdim = group // (D // 16), group % (D // 16)
            offset = qhead[None, :] * qseq * (D // 16) + _sage_scale_index(qrow[:, None], qdim[None, :], D)
            tl.store(QScales + offset, sf, (qrow[:, None] >= 0) & (group[None, :] < H * D // 16))
    count = tl.load(Valid + tile).to(tl.float32)
    mean = tl.div_rn(_aten_sum(acc, BLOCK), count)
    tl.store(Pool + (projection * (S // 64) + tile) * H * D + col, mean, col < H * D)


def unpack_pool_quantize_fp8(
    payload: torch.Tensor | PeerSlices, scale: torch.Tensor, inverse: torch.Tensor,
    valid: torch.Tensor, output: torch.Tensor, query_start: int, *, query_rows: int | None = None,
    prefix_values: tuple[torch.Tensor, torch.Tensor] | None = None, store_keys: bool = True,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Expand FP8 QKV and prepare exact tile means plus native Q/V FP4 inputs.

    By default every tile row is written, including zero padding. When the
    caller consumes native FP4 queries, ``query_rows`` may limit BF16 query
    stores to the dense prefix. The omitted suffix is untouched and must not
    be read; pooling and native query codes still cover every row. K/V stores
    remain complete by default. ``prefix_values=(inverse, output)`` instead
    writes BF16 values directly into dense-prefix order; the entire raw V
    tensor is then untouched and must not be read. Native V codes and pooling
    still cover every row. Pooling keeps ATen's
    tile-64 accumulation order and reads the rounded BF16 expansion. Query
    scales use Sage's native suffix layout; value scales use its transposed
    layout. With ``store_keys=False``, raw K is untouched; the caller must
    prepare keys directly from these packets. Prefix values use the
    caller's inverse map, whose entries are -1 or in-bounds output row indices.
    """
    pair = payload if isinstance(payload, PeerSlices) else None
    payload = pair.template if pair is not None else payload
    start, block, seq = query_start, 256, inverse.numel()
    _, projections, rows, heads, dim = payload.shape
    assert payload.dtype == torch.float8_e4m3fn and scale.dtype == torch.float32
    assert projections == 3 and dim == 128 and output.dtype == torch.bfloat16
    assert seq % 128 == 0 and 0 <= start < seq and start % 128 == 0
    assert output.shape == (3, seq, heads, dim) and scale.shape == payload.shape[:-1]
    assert valid.shape == (seq // 64,)
    assert all(t.is_contiguous() for t in (payload, scale, inverse, valid, output))
    assert inverse.dtype in (torch.int32, torch.int64) and valid.dtype in (torch.int32, torch.int64)
    assert all(t.device == payload.device for t in (scale, inverse, valid, output))
    assert payload.is_cuda and not torch.is_grad_enabled()
    prefix_inverse, prefix_output = (None, None) if prefix_values is None else prefix_values
    if prefix_values is not None:
        if (prefix_inverse.shape != inverse.shape or prefix_inverse.dtype not in (torch.int32, torch.int64)
                or prefix_inverse.device != payload.device or not prefix_inverse.is_contiguous()
                or prefix_output.ndim != 4 or prefix_output.shape[0] != 1
                or prefix_output.shape[2:] != (heads, dim) or prefix_output.dtype != torch.bfloat16
                or prefix_output.device != payload.device or not prefix_output.is_contiguous()):
            raise ValueError("Prefix values require a tile inverse and contiguous BF16 [1, valid, heads, 128] output")
    if query_rows is not None and not 0 <= query_rows <= seq:
        raise ValueError("BF16 query rows must lie within the tile sequence")
    pool = torch.empty((3, seq // 64, heads, dim), device=payload.device, dtype=torch.float32)
    codes = torch.empty((1, heads, dim, seq // 2), device=payload.device, dtype=torch.uint8)
    scales = torch.empty((1, heads, dim, seq // 16), device=payload.device, dtype=torch.float8_e4m3fn)
    qcodes = torch.empty((1, heads, seq - start, dim // 2), device=payload.device, dtype=torch.uint8)
    qscales = torch.empty((1, heads, seq - start, dim // 16), device=payload.device, dtype=torch.float8_e4m3fn)
    local, remote, rank = (payload, payload, 0) if pair is None else (pair.local, pair.remote, pair.rank)
    _receive_all[(triton.cdiv(heads * dim, block), seq // 64, 3)](
        local, scale, inverse, valid, output, pool, codes, scales, qcodes, qscales, rows, seq, heads, dim, block, start,
        Remote=remote, PAIR=pair is not None, RANK=rank, QUERY_ROWS=-1 if query_rows is None else query_rows,
        PrefixOut=prefix_output, PrefixInverse=prefix_inverse, PREFIX_VALUES=prefix_values is not None,
        STORE_KEYS=store_keys, num_warps=4,
    )
    return pool.permute(0, 2, 1, 3), (codes, scales), (qcodes, qscales)
