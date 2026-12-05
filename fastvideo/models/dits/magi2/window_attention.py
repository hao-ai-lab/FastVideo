# SPDX-License-Identifier: Apache-2.0
# Adapted from SandAI-org/MAGI-2-preview (Apache-2.0), revision 073c84f2,
# inference/pipeline/refiner_data_proxy.py (``_build_block_order``,
# ``BlockGridLocalAttn``, ``_build_window_local_attn_handler``).
"""3D block-window attention of the MAGI-2 refiner, as a FlexAttention mask.

The release groups the video latent grid ``(T, H, W)`` into blocks of
``block_size`` latents, reorders the video tokens block by block (blocks in
``(t, h, w)`` raster order, tokens inside a block in raster order too) and
hands MagiAttention a list of ``(q_range, k_range)`` pairs:

* each video block attends to the video blocks whose block coordinates are
  within ``radius`` of its own, and to every non-video token;
* every non-video (text/audio) token attends to the whole sequence.

The pairs never overlap for one query, so this is ordinary softmax attention
under a boolean mask. Here the same mask is a FlexAttention ``BlockMask``
whose tile-level sparsity is computed analytically from the block grid, so
the ``L x L`` mask is never materialized (``L`` is about 514k tokens at
1080p). The sequence is padded to a multiple of the tile size; padding keys
are masked out for real queries and padding queries see only padding keys.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.nn.attention.flex_attention import BlockMask, flex_attention

TILE = 128
# Padded attention lengths are multiples of this (see ``padded_length``).
ATTN_LENGTH_BUCKET = 2048

_KIND_VIDEO = 0
_KIND_OTHER = 1
_KIND_PAD = 2


@dataclass(frozen=True)
class Magi2WindowLayout:
    """Token layout of one refiner sequence.

    The first ``T * H * W`` tokens are the video latents in block order (see
    ``video_block_order``); the remaining ``num_tokens - T * H * W`` are
    non-video tokens (text, and audio if any).
    """

    video_shape: tuple[int, int, int]
    block_size: tuple[int, int, int]
    radius: tuple[int, int, int]
    num_tokens: int

    @property
    def num_video_tokens(self) -> int:
        return math.prod(self.video_shape)

    def block_grid(self) -> tuple[int, int, int]:
        return tuple(math.ceil(n / b) for n, b in zip(self.video_shape, self.block_size))  # type: ignore[return-value]


def video_block_order(video_shape: tuple[int, int, int], block_size: tuple[int, int, int]) -> torch.Tensor:
    """Raster video token index of every position in block order (``[T*H*W]`` int64)."""
    T, H, W = video_shape
    bt, bh, bw = block_size
    grid = tuple(math.ceil(n / b) * b for n, b in zip(video_shape, block_size))
    padded = torch.full(grid, -1, dtype=torch.int64)
    padded[:T, :H, :W] = torch.arange(T * H * W, dtype=torch.int64).view(T, H, W)
    padded = padded.view(grid[0] // bt, bt, grid[1] // bh, bh, grid[2] // bw, bw).permute(0, 2, 4, 1, 3, 5).reshape(-1)
    return padded[padded >= 0]


def _token_tables(layout: Magi2WindowLayout, padded_len: int,
                  device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-token kind and block coordinates (``[padded_len]`` int32 each)."""
    T, H, W = layout.video_shape
    bt, bh, bw = layout.block_size
    nv = layout.num_video_tokens
    order = video_block_order(layout.video_shape, layout.block_size).to(device)
    t_idx = order // (H * W)
    h_idx = (order // W) % H
    w_idx = order % W
    kind = torch.full((padded_len, ), _KIND_PAD, dtype=torch.int32, device=device)
    kind[:nv] = _KIND_VIDEO
    kind[nv:layout.num_tokens] = _KIND_OTHER
    coords = []
    for idx, block in ((t_idx, bt), (h_idx, bh), (w_idx, bw)):
        table = torch.zeros(padded_len, dtype=torch.int32, device=device)
        table[:nv] = (idx // block).to(torch.int32)
        coords.append(table)
    return kind, coords[0], coords[1], coords[2]


def _segments(kind: torch.Tensor, bt: torch.Tensor, bh: torch.Tensor,
              bw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split every tile into runs of tokens with the same (kind, block).

    Returns ``seg [num_tiles, S, 4]`` (kind, bt, bh, bw) and ``valid
    [num_tiles, S]``, where ``S`` is the largest number of runs in a tile.
    """
    n = kind.numel()
    key = torch.stack([kind, bt, bh, bw], dim=1)
    pos = torch.arange(n, device=kind.device)
    starts = torch.ones(n, dtype=torch.bool, device=kind.device)
    starts[1:] = (key[1:] != key[:-1]).any(dim=1)
    starts |= (pos % TILE) == 0
    start_pos = pos[starts]
    tile_of = start_pos // TILE
    num_tiles = n // TILE
    counts = torch.bincount(tile_of, minlength=num_tiles)
    max_segs = int(counts.max().item())
    first = torch.cumsum(counts, 0) - counts
    rank = torch.arange(start_pos.numel(), device=kind.device) - first[tile_of]
    seg = torch.zeros(num_tiles, max_segs, 4, dtype=torch.int32, device=kind.device)
    valid = torch.zeros(num_tiles, max_segs, dtype=torch.bool, device=kind.device)
    seg[tile_of, rank] = key[start_pos]
    valid[tile_of, rank] = True
    return seg, valid


def _rule(kq, tq, hq, wq, kk, tk, hk, wk, radius: tuple[int, int, int]):
    """Mask rule on (kind, block t, block h, block w) of a query and a key."""
    near = ((tq - tk).abs() <= radius[0]) & ((hq - hk).abs() <= radius[1]) & ((wq - wk).abs() <= radius[2])
    real = (kq != _KIND_PAD) & (kk != _KIND_PAD)
    video_pair = (kq == _KIND_VIDEO) & (kk == _KIND_VIDEO)
    return (real & (~video_pair | near)) | ((kq == _KIND_PAD) & (kk == _KIND_PAD))


def _allowed(q: torch.Tensor, k: torch.Tensor, radius: tuple[int, int, int]) -> torch.Tensor:
    """``_rule`` on stacked ``[..., 4]`` descriptors broadcast against each other."""
    return _rule(*q.unbind(-1), *k.unbind(-1), radius)


def padded_length(num_tokens: int, multiple: int = 1) -> int:
    step = math.lcm(TILE, multiple)
    return -(-num_tokens // step) * step


def build_window_block_mask(layout: Magi2WindowLayout,
                            padded_len: int,
                            device: torch.device,
                            q_chunk_tiles: int = 512) -> BlockMask:
    """FlexAttention ``BlockMask`` for ``layout`` over ``padded_len`` tokens."""
    if padded_len % TILE or padded_len < layout.num_tokens:
        raise ValueError(f"padded_len {padded_len} must be a multiple of {TILE} and >= {layout.num_tokens}")
    kind, bt, bh, bw = _token_tables(layout, padded_len, device)
    seg, valid = _segments(kind, bt, bh, bw)
    num_tiles = seg.shape[0]
    partial_rows, full_rows = [], []
    for start in range(0, num_tiles, q_chunk_tiles):
        sq, vq = seg[start:start + q_chunk_tiles], valid[start:start + q_chunk_tiles]
        # [q_tiles, k_tiles, Sq, Sk]
        allowed = _allowed(sq[:, None, :, None, :], seg[None, :, None, :, :], layout.radius)
        pair_valid = vq[:, None, :, None] & valid[None, :, None, :]
        any_allowed = (allowed & pair_valid).flatten(2).any(-1)
        all_allowed = (allowed | ~pair_valid).flatten(2).all(-1)
        partial_rows.append(any_allowed & ~all_allowed)
        full_rows.append(all_allowed)
    partial = torch.cat(partial_rows)
    full = torch.cat(full_rows)

    def to_indices(dense: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        num = dense.sum(-1, dtype=torch.int32)
        # Stable argsort of ~dense lists the selected columns first, ascending.
        idx = torch.argsort((~dense).to(torch.int8), dim=-1, stable=True).to(torch.int32)
        return num[None, None].contiguous(), idx[None, None].contiguous()

    kv_num, kv_idx = to_indices(partial)
    full_num, full_idx = to_indices(full)
    radius = layout.radius

    def mask_mod(b, h, q_idx, kv_idx_):
        del b, h
        return _rule(kind[q_idx], bt[q_idx], bh[q_idx], bw[q_idx], kind[kv_idx_], bt[kv_idx_], bh[kv_idx_],
                     bw[kv_idx_], radius)

    return BlockMask.from_kv_blocks(kv_num,
                                    kv_idx,
                                    full_num,
                                    full_idx,
                                    BLOCK_SIZE=TILE,
                                    mask_mod=mask_mod,
                                    seq_lengths=(padded_len, padded_len))


def dense_window_mask(layout: Magi2WindowLayout, padded_len: int, device: torch.device) -> torch.Tensor:
    """The same mask as a dense ``[padded_len, padded_len]`` bool tensor (tests only)."""
    kind, bt, bh, bw = _token_tables(layout, padded_len, device)
    key = torch.stack([kind, bt, bh, bw], dim=-1)
    return _allowed(key[:, None], key[None, :], layout.radius)


_compiled_flex = None
_block_mask_cache: dict[tuple, BlockMask] = {}


def window_block_mask(layout: Magi2WindowLayout, padded_len: int, device: torch.device) -> BlockMask:
    """Cached ``build_window_block_mask`` (the mask is shared by every layer and step)."""
    key = (layout, padded_len, str(device))
    mask = _block_mask_cache.get(key)
    if mask is None:
        if len(_block_mask_cache) >= 4:
            _block_mask_cache.clear()
        mask = build_window_block_mask(layout, padded_len, device)
        _block_mask_cache[key] = mask
    return mask


def flex_window_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_mask: BlockMask) -> torch.Tensor:
    """``q [1, Hq, L, D]``, ``k``/``v`` ``[1, Hkv, L, D]`` -> ``[1, Hq, L, D]`` (GQA by head groups).

    Compiled on CUDA (the eager FlexAttention materializes the score matrix).
    """
    global _compiled_flex
    fn = flex_attention
    if q.is_cuda:
        if _compiled_flex is None:
            _compiled_flex = torch.compile(flex_attention, dynamic=False)
        fn = _compiled_flex
    return fn(q, k, v, block_mask=block_mask, enable_gqa=q.shape[1] != k.shape[1])


__all__ = [
    "ATTN_LENGTH_BUCKET",
    "Magi2WindowLayout",
    "TILE",
    "build_window_block_mask",
    "dense_window_mask",
    "flex_window_attention",
    "padded_length",
    "video_block_order",
    "window_block_mask",
]
