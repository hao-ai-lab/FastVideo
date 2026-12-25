# SPDX-License-Identifier: Apache-2.0
"""
Bidirectional Sparse Attention (BSA) backend for FastVideo.

Pure-PyTorch reference implementation from:
"Bidirectional Sparse Attention for Faster Video Diffusion Training"
(arXiv:2509.01085)

BSA sparsifies both queries (pruning redundant tokens per block) and
key-value pairs (keeping only relevant KV blocks per query block).

This is a training-free inference backend: it works with any model
trained with full attention by applying BSA sparsity at inference time.
"""

import functools
import itertools
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from fastvideo.attention.backends.abstract import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
)
from fastvideo.distributed import get_sp_group
from fastvideo.logger import init_logger

try:
    from fastvideo.attention.utils.flash_attn_no_pad import flash_attn_varlen_func_impl

    FLASH_ATTN_AVAILABLE = True
except ImportError:
    flash_attn_varlen_func_impl = None
    FLASH_ATTN_AVAILABLE = False

logger = init_logger(__name__)

BSA_TILE_SIZE = (4, 4, 4)


@functools.lru_cache(maxsize=10)
def get_tile_partition_indices(
    dit_seq_shape: tuple[int, int, int],
    tile_size: tuple[int, int, int],
    device: torch.device,
) -> torch.LongTensor:
    """Map raster-order tokens to tile-contiguous order."""
    T, H, W = dit_seq_shape
    ts, hs, ws = tile_size
    indices = torch.arange(T * H * W, device=device, dtype=torch.long).reshape(T, H, W)
    return torch.cat([
        indices[t:t + ts, h:h + hs, w:w + ws].flatten() for t in range(0, T, ts) for h in range(0, H, hs)
        for w in range(0, W, ws)
    ])


@functools.lru_cache(maxsize=10)
def get_reverse_tile_partition_indices(
    dit_seq_shape: tuple[int, int, int],
    tile_size: tuple[int, int, int],
    device: torch.device,
) -> torch.LongTensor:
    """Inverse mapping: tile-contiguous order back to raster order."""
    return torch.argsort(get_tile_partition_indices(dit_seq_shape, tile_size, device))


# Shapes below: B batch, H heads, N blocks, S tokens per block (Sq kept query tokens, Sk key tokens), D head dim.


def _prune_queries(q_blocks: torch.Tensor, keep_ratio: float) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Keep the tokens of each block that are LEAST similar (cosine) to the block center, i.e. the most informative.

    ``[B, H, N, S, D]`` -> (``[B, H, N, keep_size, D]``, sorted kept indices ``[B, H, N, keep_size]``, keep_size).
    """
    B, H, N, S, D = q_blocks.shape
    keep_size = max(1, int(S * keep_ratio))
    if keep_size >= S:
        return q_blocks, torch.arange(S, device=q_blocks.device).view(1, 1, 1, S).expand(B, H, N, S), S

    center = q_blocks[:, :, :, S // 2:S // 2 + 1, :]
    similarity = (F.normalize(q_blocks, dim=-1) * F.normalize(center, dim=-1)).sum(dim=-1)
    indices = similarity.topk(keep_size, dim=-1, largest=False).indices.sort(dim=-1).values
    return torch.gather(q_blocks, 3, indices.unsqueeze(-1).expand(-1, -1, -1, -1, D)), indices, keep_size


def _select_kv_blocks(
    sparse_q: torch.Tensor,
    k_blocks: torch.Tensor,
    cumulative_threshold: float,
    min_kv_blocks: int,
) -> torch.Tensor:
    """``[B, H, N, N]`` bool mask of the KV blocks each query block attends to.

    Blocks are scored on mean-pooled queries and keys and admitted in descending order until their cumulative
    attention mass exceeds the threshold, with at least ``min_kv_blocks`` kept.
    """
    N, D = sparse_q.shape[2], sparse_q.shape[-1]
    scores = torch.matmul(sparse_q.mean(dim=3), k_blocks.mean(dim=3).transpose(-1, -2)) / (D**0.5)
    sorted_attn, sorted_idx = F.softmax(scores, dim=-1).sort(dim=-1, descending=True)

    keep_sorted = torch.ones_like(sorted_attn, dtype=torch.bool)
    keep_sorted[..., 1:] = sorted_attn.cumsum(dim=-1)[..., :-1] < cumulative_threshold
    keep_sorted[..., :min(min_kv_blocks, N)] = True
    return torch.zeros_like(keep_sorted).scatter_(-1, sorted_idx, keep_sorted)


def _compute_sparse_attention(
    sparse_q: torch.Tensor,
    k_blocks: torch.Tensor,
    v_blocks: torch.Tensor,
    kv_mask: torch.Tensor,
) -> torch.Tensor:
    """Attention of each query block over its selected KV blocks, ``[B, H, N, Sq, D]``; masks are per batch and head.

    FlashAttention when available on GPU, else the pure-PyTorch reference.
    """
    if FLASH_ATTN_AVAILABLE and sparse_q.is_cuda:
        return _compute_sparse_attention_flash(sparse_q, k_blocks, v_blocks, kv_mask)
    return _compute_sparse_attention_reference(sparse_q, k_blocks, v_blocks, kv_mask)


def _compute_sparse_attention_reference(
    sparse_q: torch.Tensor,
    k_blocks: torch.Tensor,
    v_blocks: torch.Tensor,
    kv_mask: torch.Tensor,
) -> torch.Tensor:
    B, H, N, _, D = sparse_q.shape
    output = torch.zeros_like(sparse_q)
    for b, h, qb in itertools.product(range(B), range(H), range(N)):
        sel_idx = kv_mask[b, h, qb].nonzero(as_tuple=True)[0]
        if sel_idx.shape[0] == 0:
            continue
        sel_k = k_blocks[b, h, sel_idx].reshape(-1, D)
        sel_v = v_blocks[b, h, sel_idx].reshape(-1, D)
        scores = torch.matmul(sparse_q[b, h, qb], sel_k.transpose(-1, -2)) / (D**0.5)
        output[b, h, qb] = torch.matmul(F.softmax(scores, dim=-1), sel_v)
    return output


def _compute_sparse_attention_flash(
    sparse_q: torch.Tensor,
    k_blocks: torch.Tensor,
    v_blocks: torch.Tensor,
    kv_mask: torch.Tensor,
) -> torch.Tensor:
    """One FlashAttention call per batch element when all heads share the same mask, else one per head."""
    B, H = sparse_q.shape[:2]
    output = torch.zeros_like(sparse_q)
    for b in range(B):
        if all(torch.equal(kv_mask[b, h], kv_mask[b, 0]) for h in range(1, H)):
            head_groups = [slice(0, H)]
        else:
            head_groups = [slice(h, h + 1) for h in range(H)]
        for heads in head_groups:
            _flash_attn_shared_mask(sparse_q[b, heads], k_blocks[b, heads], v_blocks[b, heads], kv_mask[b, heads.start],
                                    output[b, heads])
    return output


def _flash_attn_shared_mask(
        sparse_q: torch.Tensor,  # [H, N, Sq, D]
        k_blocks: torch.Tensor,  # [H, N, Sk, D]
        v_blocks: torch.Tensor,  # [H, N, Sk, D]
        mask: torch.Tensor,  # [N, N] boolean
        output: torch.Tensor,  # [H, N, Sq, D] (modified in-place)
) -> None:
    """Run FlashAttention for heads sharing the same KV mask."""
    H, N, Sq, D = sparse_q.shape
    q_list, k_list, v_list = [], [], []
    kv_lengths = []
    active_blocks = []
    for qb in range(N):
        sel_idx = mask[qb].nonzero(as_tuple=True)[0]
        if sel_idx.shape[0] == 0:
            continue
        active_blocks.append(qb)
        # [H, Sq, D] -> [Sq, H, D] and [H, num_sel, Sk, D] -> [num_sel * Sk, H, D]
        q_list.append(sparse_q[:, qb].permute(1, 0, 2))
        k_list.append(k_blocks[:, sel_idx].permute(1, 2, 0, 3).reshape(-1, H, D))
        v_list.append(v_blocks[:, sel_idx].permute(1, 2, 0, 3).reshape(-1, H, D))
        kv_lengths.append(sel_idx.shape[0] * k_blocks.shape[2])
    if not q_list:
        return

    # Lengths stay Python ints: a `.item()` round-trip would force a host/device sync.
    cu_seqlens_q = torch.arange(len(q_list) + 1, dtype=torch.int32, device=output.device) * Sq
    cu_seqlens_k = torch.tensor([0, *itertools.accumulate(kv_lengths)], dtype=torch.int32, device=output.device)

    flat_qkv = [torch.cat(blocks, dim=0) for blocks in (q_list, k_list, v_list)]
    if sparse_q.dtype not in (torch.float16, torch.bfloat16):
        flat_qkv = [x.to(torch.bfloat16) for x in flat_qkv]
    flat_out = flash_attn_varlen_func_impl(*flat_qkv, cu_seqlens_q, cu_seqlens_k, Sq, max(kv_lengths), causal=False)
    flat_out = flat_out.to(sparse_q.dtype)
    for i, qb in enumerate(active_blocks):
        output[:, qb] = flat_out[i * Sq:(i + 1) * Sq].permute(1, 0, 2)


def _reconstruct_pruned(sparse_output: torch.Tensor, keep_indices: torch.Tensor, block_size: int) -> torch.Tensor:
    """Expand ``[B, H, N, keep_size, D]`` to full blocks: pruned positions get the nearest kept token's output."""
    B, H, N, keep_size, D = sparse_output.shape
    if keep_size >= block_size:
        return sparse_output
    full_output = sparse_output.new_zeros(B, H, N, block_size, D)
    full_output.scatter_(3, keep_indices.unsqueeze(-1).expand(-1, -1, -1, -1, D), sparse_output)

    positions = torch.arange(block_size, device=sparse_output.device).view(-1, 1)
    for b, h, n in itertools.product(range(B), range(H), range(N)):
        kept = keep_indices[b, h, n]
        is_pruned = torch.ones(block_size, dtype=torch.bool, device=sparse_output.device)
        is_pruned[kept] = False
        pruned = is_pruned.nonzero(as_tuple=True)[0]
        nearest = (positions[pruned] - kept).abs().argmin(dim=1)
        full_output[b, h, n, pruned] = sparse_output[b, h, n, nearest]
    return full_output


class BSAAttentionBackend(AttentionBackend):

    accept_output_buffer: bool = False

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [64, 128]

    @staticmethod
    def get_name() -> str:
        return "BSA_ATTN"

    @staticmethod
    def get_impl_cls() -> type["BSAAttentionImpl"]:
        return BSAAttentionImpl

    @staticmethod
    def get_metadata_cls() -> type["BSAAttentionMetadata"]:
        return BSAAttentionMetadata

    @staticmethod
    def get_builder_cls() -> type["BSAAttentionMetadataBuilder"]:
        return BSAAttentionMetadataBuilder


@dataclass
class BSAAttentionMetadata(AttentionMetadata):
    current_timestep: int
    dit_seq_shape: tuple[int, int, int]
    total_seq_length: int
    num_blocks: int
    block_size: int
    tile_partition_indices: torch.LongTensor
    reverse_tile_partition_indices: torch.LongTensor
    # BSA-specific config
    query_keep_ratio: float
    kv_cumulative_threshold: float
    min_kv_blocks: int


class BSAAttentionMetadataBuilder(AttentionMetadataBuilder):

    def __init__(self):
        pass

    def prepare(self):
        pass

    def build(
        self,
        current_timestep: int,
        raw_latent_shape: tuple[int, int, int],
        patch_size: tuple[int, int, int],
        device: torch.device,
        bsa_query_keep_ratio: float = 0.5,
        bsa_kv_cumulative_threshold: float = 0.9,
        bsa_min_kv_blocks: int = 4,
        **kwargs: dict[str, Any],
    ) -> "BSAAttentionMetadata":
        # Ensure patching does not drop tokens silently.
        assert all(r % p == 0 for r, p in zip(raw_latent_shape, patch_size, strict=False)), (
            "raw_latent_shape must be divisible by patch_size for BSA", )

        t, h, w = (raw_latent_shape[axis] // patch_size[axis] for axis in range(3))
        dit_seq_shape = (t, h, w)
        total_seq_length = math.prod(dit_seq_shape)
        block_size = math.prod(BSA_TILE_SIZE)
        # Require exact tiling to avoid reshape failures later.
        assert all(d % t == 0 for d, t in zip(dit_seq_shape, BSA_TILE_SIZE, strict=False)), (
            "dit_seq_shape must be divisible by BSA_TILE_SIZE", )
        return BSAAttentionMetadata(
            current_timestep=current_timestep,
            dit_seq_shape=dit_seq_shape,
            total_seq_length=total_seq_length,
            num_blocks=total_seq_length // block_size,
            block_size=block_size,
            tile_partition_indices=get_tile_partition_indices(dit_seq_shape, BSA_TILE_SIZE, device),
            reverse_tile_partition_indices=get_reverse_tile_partition_indices(dit_seq_shape, BSA_TILE_SIZE, device),
            query_keep_ratio=bsa_query_keep_ratio,
            kv_cumulative_threshold=bsa_kv_cumulative_threshold,
            min_kv_blocks=bsa_min_kv_blocks,
        )


class BSAAttentionImpl(AttentionImpl):

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        causal: bool,
        softmax_scale: float,
        num_kv_heads: int | None = None,
        prefix: str = "",
        **extra_impl_args,
    ) -> None:
        self.prefix = prefix
        self.num_heads = num_heads
        self.head_size = head_size
        if num_kv_heads is not None and num_kv_heads != num_heads:
            raise ValueError("BSA backend does not support grouped-query attention")
        if causal:
            raise ValueError("BSA backend is bidirectional; causal=True is unsupported")
        if softmax_scale is not None:
            expected_scale = 1.0 / math.sqrt(self.head_size)
            if not math.isclose(softmax_scale, expected_scale, rel_tol=1e-4, abs_tol=1e-5):
                raise ValueError("softmax_scale must be default (1/sqrt(d)) for BSA")
        try:
            self.sp_size = get_sp_group().world_size
        except (AssertionError, RuntimeError):
            self.sp_size = 1

    def preprocess_qkv(self, qkv: torch.Tensor, attn_metadata: BSAAttentionMetadata) -> torch.Tensor:
        return qkv[:, attn_metadata.tile_partition_indices]

    def postprocess_output(self, output: torch.Tensor, attn_metadata: BSAAttentionMetadata) -> torch.Tensor:
        return output[:, attn_metadata.reverse_tile_partition_indices]

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: BSAAttentionMetadata,
    ) -> torch.Tensor:
        """``[B, L, num_heads, D]`` in and out, already in tile-contiguous order from preprocess_qkv."""
        B, L, H, D = query.shape
        block_size = attn_metadata.block_size
        num_blocks = attn_metadata.num_blocks
        assert num_blocks * block_size == L, "Sequence length must match tiling"

        q_blocks, k_blocks, v_blocks = (x.transpose(1, 2).contiguous().view(B, H, num_blocks, block_size, D)
                                        for x in (query, key, value))
        sparse_q, keep_indices, _ = _prune_queries(q_blocks, attn_metadata.query_keep_ratio)
        kv_mask = _select_kv_blocks(sparse_q, k_blocks, attn_metadata.kv_cumulative_threshold,
                                    attn_metadata.min_kv_blocks)
        sparse_output = _compute_sparse_attention(sparse_q, k_blocks, v_blocks, kv_mask)
        full_output = _reconstruct_pruned(sparse_output, keep_indices, block_size)
        return full_output.view(B, H, L, D).transpose(1, 2)
