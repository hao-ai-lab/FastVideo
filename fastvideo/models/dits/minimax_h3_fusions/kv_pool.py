# SPDX-License-Identifier: Apache-2.0
"""Share the compact value read across prefix attention, pooling and native FP4 packing."""
import torch
import triton
import triton.language as tl

from .key_quant import _fp8_round_trip, _is_token_mean, _sage_key_row
from .swiglu_quant import _pack_fp4
from .tile_pool import _tile_sum
from .value_quant import _is_row_map, _sage_rows, _sage_scale, _sage_scale_index, _sage_tokens


@triton.jit
def _smooth_pack(K, V, MEAN, INV, K4, S4, K8, V8, KB: tl.constexpr, KS: tl.constexpr, KH: tl.constexpr,
                 VB: tl.constexpr, VS: tl.constexpr, VH: tl.constexpr,
                 N: tl.constexpr, H: tl.constexpr, VALID: tl.constexpr, R: tl.constexpr,
                 VALUE_INDEX=None, GATHER_VALUE: tl.constexpr = False,
                 POOL=None, TILE_VALID=None, VP=None, V4=None, VS4=None, K4D=None, S4D=None,
                 EMIT_BF16: tl.constexpr = True, EMIT_BF16_V: tl.constexpr = True, DENSE_K: tl.constexpr = False):
    tile, batch, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = tile.to(tl.int64) * R + tl.arange(0, R)
    col, c4, g = tl.arange(0, 128), tl.arange(0, 64), tl.arange(0, 8)
    destination4 = _sage_key_row(row)
    mask = row[:, None] < N
    key = tl.load(K + batch * KB + row[:, None] * KS + head * KH + col[None, :], mask, other=0).to(tl.float32)
    count = tl.load(TILE_VALID + tile).to(tl.float32)
    pool_offset = ((batch * (N // R) + tile) * H + head) * 128 + col
    tl.store(POOL + pool_offset, tl.div_rn(_tile_sum(key, R), count))
    mean = tl.load(MEAN + (batch * H + head) * 128 + col).to(tl.float32)
    key = (key - mean[None, :]).to(tl.bfloat16).to(tl.float32)
    packed, sf = _sage_rows(key, R, 128)
    tl.store(K4 + ((batch * H + head) * N + destination4[:, None]) * 64 + c4[None, :], packed, mask)
    tl.store(S4 + (batch * H + head) * N * 8 + _sage_scale_index(destination4[:, None], g[None, :], 128), sf, mask)

    destination = tl.load(INV + row, row < N, other=-1).to(tl.int64)
    valid = mask & (destination[:, None] >= 0)
    offset = ((batch * H + head) * VALID + destination[:, None]) * 128 + col[None, :]
    k8v = _fp8_round_trip(key).to(tl.bfloat16)
    if EMIT_BF16:
        tl.store(K8 + offset, k8v, valid)
    # Emit the dense-prefix FP4 K (codes + 128x4-swizzled e4m3 scales) directly
    # so the sm_12x dense kernel no longer re-reads and re-quantizes K8. The
    # quantizer here is bit-identical to fp4quant_cuda.scaled_fp4_quant_permute
    # on the same bf16 input (per-16-element e2m1/e4m3, 32-row permuted store).
    if DENSE_K:
        packed8, sf8 = _sage_rows(k8v.to(tl.float32), R, 128)
        token = _sage_key_row(tl.where(destination >= 0, destination, 0))
        tl.store(K4D + ((batch * H + head) * VALID + token[:, None]) * 64 + c4[None, :], packed8, valid)
        tl.store(S4D + (batch * H + head) * VALID * 8 + _sage_scale_index(token[:, None], g[None, :], 128), sf8, valid)
    value_source = tl.load(VALUE_INDEX + row, row < N, other=-1) if GATHER_VALUE else row
    value = tl.load(V + batch * VB + value_source[:, None] * VS + head * VH + col[None, :],
                    mask & (value_source[:, None] >= 0), other=0)
    if EMIT_BF16_V:
        tl.store(V8 + offset, value, valid)

    # V was already gathered for dense prefix attention; keep its rounded bits.
    vf = value.to(tl.float32)
    vg = tl.reshape(vf, (R // 16, 16, 128))
    sfv, invv = _sage_scale(tl.max(tl.abs(vg), 1))
    vcodes = _pack_fp4(tl.trans(tl.reshape(vg * invv[:, None, :], (R // 2, 2, 128)), (0, 2, 1)))
    vr = tl.arange(0, R // 2)
    tl.store(V4 + ((batch * H + head) * 128 + col[None, :]) * (N // 2) + tile * (R // 2) + vr[:, None], vcodes)
    group_v = tile * (R // 16) + tl.arange(0, R // 16)
    tl.store(VS4 + (batch * H + head) * 128 * (N // 16) + _sage_scale_index(col[None, :], group_v[:, None], N), sfv)
    tl.store(VP + pool_offset, tl.div_rn(_tile_sum(vf, R), count))


@triton.jit
def _dense_v_pack(V, VALID, V4D, VS4D, VB: tl.constexpr, VS: tl.constexpr, VH: tl.constexpr,
                  H: tl.constexpr, N: tl.constexpr, N_VALID: tl.constexpr,
                  VALUE_INDEX=None, GATHER_VALUE: tl.constexpr = False):
    """Gather-quantize V into the dense-prefix transposed FP4 layout.

    Program ``dg`` handles the 16 destination tokens ``[dg*16, (dg+1)*16)``:
    it gathers their source rows through ``VALID`` (destination -> source), quantizes
    with the same per-16-token e4m3 scale / e2m1 codes as
    ``fp4quant_cuda.scaled_fp4_quant_trans`` on the destination-ordered BF16 V, and
    stores into the ``[B, H, 128, N/2]`` codes / ``[B, H, 128, N/16]`` scale layout.
    Tokens past ``N_VALID`` read as zero, matching the zero tail of that BF16 V.
    """
    dg, batch, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    d = tl.arange(0, 128)
    tok = dg * 16 + tl.arange(0, 16)
    row = tl.load(VALID + tok, tok < N_VALID, other=-1).to(tl.int64)
    if GATHER_VALUE:
        vsrc = tl.load(VALUE_INDEX + row, (tok < N_VALID) & (row >= 0), other=-1).to(tl.int64)
    else:
        vsrc = row
    valid = (tok < N_VALID) & (vsrc >= 0)
    v = tl.load(V + batch * VB + vsrc[:, None] * VS + head * VH + d[None, :],
                valid[:, None], other=0).to(tl.float32)
    codes, sf = _sage_tokens(v, 128)
    voffset = ((batch * H + head) * 128 + d[None, :]) * (N // 2) + dg * 8 + tl.arange(0, 8)[:, None]
    tl.store(V4D + voffset, codes)
    soffset = (batch * H + head) * 128 * (N // 16) + _sage_scale_index(d, dg, N)
    tl.store(VS4D + soffset, sf)


def pool_quantize_prefix_kv(
    k: torch.Tensor, v: torch.Tensor, mean: torch.Tensor, inverse: torch.Tensor,
    n_valid: int, valid: torch.Tensor, value_index: torch.Tensor | None, *, tile_elems: int = 64,
    dense_k: bool = False, emit_bf16_k: bool = True,
    dense_v: bool = False, emit_bf16_v: bool = True, valid_index: torch.Tensor | None = None,
) -> tuple[
    tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor | None, torch.Tensor | None, torch.Tensor,
          tuple[torch.Tensor, torch.Tensor] | None],
    tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor] | None],
]:
    """Return exact pooled/native KV plus dense-prefix KV with contiguous head sequences.

    Keys are already normalized in tile order. Values remain in compact projection
    order with a row map, or padded projection order without one. A row map
    zero-fills missing source rows; direct inputs retain every padded value. Each value is read
    once for the prefix BF16 tensor, FP32 tile mean, and transposed FP4 codes/scales.
    """
    if (not k.is_cuda or k.ndim != 4 or v.ndim != 4 or k.dtype != torch.bfloat16
            or v.dtype != k.dtype or v.device != k.device or k.shape[0] != v.shape[0]
            or k.shape[2:] != v.shape[2:] or k.shape[-1] != 128 or k.shape[1] % 128
            or tile_elems not in (64, 128) or (value_index is None and v.shape[1] != k.shape[1])
            or k.stride(-1) != 1 or v.stride(-1) != 1):
        raise ValueError("Combined KV preparation requires CUDA BF16 BSHD with aligned head-128 keys")
    batch, rows, heads, _ = k.shape
    if not _is_token_mean(mean, k) or not 0 < n_valid <= rows:
        raise ValueError("Combined KV preparation requires a BF16 key mean and valid prefix extent")
    for index, size in ((inverse, rows), (value_index, rows), (valid, rows // tile_elems),
                        (valid_index, n_valid)):
        if index is not None and not _is_row_map(index, size, k.device):
            raise ValueError("Combined KV preparation requires contiguous integer row maps and tile counts")
    if dense_v and valid_index is None:
        raise ValueError("Dense-prefix value packing requires a destination-to-source row map")
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        raise RuntimeError("Combined KV preparation requires eager inference")

    def alloc(*shape: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(shape, device=k.device, dtype=dtype)

    bf16, fp8, u8 = torch.bfloat16, torch.float8_e4m3fn, torch.uint8
    k4, s4 = alloc(batch, heads, rows, 64, dtype=u8), alloc(batch, heads, rows, 8, dtype=fp8)
    # The dense-prefix K/V are padded with zero rows to the FP4 kernel's 128-row block; the kernel
    # masks keys past n_valid, and the SDPA fallback trims them.
    padded = ((n_valid + 127) // 128) * 128

    def prefix_buffer() -> torch.Tensor:
        buffer = alloc(batch, heads, padded, 128, dtype=bf16)
        if padded > n_valid:
            buffer[:, :, n_valid:].zero_()
        return buffer.transpose(1, 2)

    v8 = prefix_buffer() if emit_bf16_v else None
    k4d = s4d = None
    if dense_k:
        # Zero only the swizzled tail. Both dense layouts permute within a fixed token block (32 rows
        # for the codes, 64 for the 128x4-swizzled scales), so tail destinations of a partial block
        # can sit below n_valid: zero whole blocks from the first one that can hold a tail slot.
        k4d, s4d = alloc(batch, heads, padded, 64, dtype=u8), alloc(batch, heads, padded, 8, dtype=fp8)
        if padded > n_valid:
            k4d[:, :, (n_valid // 32) * 32:].zero_()
            s4d[:, :, (n_valid // 64) * 64:].zero_()
    k8 = prefix_buffer() if emit_bf16_k else None
    unused = alloc(1, dtype=bf16)  # Pointer for a BF16 store that EMIT_BF16/EMIT_BF16_V compile out.
    kp = alloc(batch, rows // tile_elems, heads, 128, dtype=torch.float32)
    vp = torch.empty_like(kp)
    v4, vs4 = alloc(batch, heads, 128, rows // 2, dtype=u8), alloc(batch, heads, 128, rows // 16, dtype=fp8)
    _smooth_pack[(rows // tile_elems, batch, heads)](
        k, v, mean, inverse, k4, s4, unused if k8 is None else k8, unused if v8 is None else v8,
        *k.stride()[:3], *v.stride()[:3], rows, heads, padded, tile_elems,
        VALUE_INDEX=value_index, GATHER_VALUE=value_index is not None,
        POOL=kp, TILE_VALID=valid, VP=vp, V4=v4, VS4=vs4, K4D=k4d, S4D=s4d,
        EMIT_BF16=emit_bf16_k, EMIT_BF16_V=emit_bf16_v, DENSE_K=dense_k,
        num_warps=4 if tile_elems == 64 else 8,
    )
    v4d = vs4d = None
    if dense_v:
        v4d = alloc(batch, heads, 128, padded // 2, dtype=u8)
        vs4d = alloc(batch, heads, 128, padded // 16, dtype=fp8)
        _dense_v_pack[(padded // 16, batch, heads)](
            v, valid_index, v4d, vs4d, *v.stride()[:3], heads, padded, n_valid,
            VALUE_INDEX=value_index, GATHER_VALUE=value_index is not None, num_warps=4,
        )
    return (((k4, s4), k8, v8, kp.permute(0, 2, 1, 3), (k4d, s4d) if dense_k else None),
            (vp.permute(0, 2, 1, 3), (v4, vs4), (v4d, vs4d) if dense_v else None))
