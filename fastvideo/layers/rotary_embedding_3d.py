# SPDX-License-Identifier: Apache-2.0
"""
3D Rotary Position Embedding (RoPE) for video transformers.

Reference: https://arxiv.org/pdf/2104.09864.pdf
"""

import torch
import torch.nn as nn
from einops import rearrange


def broadcast(tensors: list[torch.Tensor], dim: int = -1) -> torch.Tensor:
    """Broadcast and concatenate tensors along a dimension."""
    num_tensors = len(tensors)
    shape_lens = set(len(t.shape) for t in tensors)
    assert len(shape_lens) == 1, "tensors must all have the same number of dimensions"

    shape_len = list(shape_lens)[0]
    dim = (dim + shape_len) if dim < 0 else dim

    dims = list(zip(*[list(t.shape) for t in tensors], strict=False))
    expandable_dims = [(i, val) for i, val in enumerate(dims) if i != dim]

    assert all(len(set(t[1])) <= 2 for t in expandable_dims), "invalid dimensions for broadcastable concatenation"

    max_dims = [(t[0], max(t[1])) for t in expandable_dims]
    expanded_dims = [(t[0], (t[1], ) * num_tensors) for t in max_dims]
    expanded_dims.insert(dim, (dim, dims[dim]))
    expandable_shapes = list(zip(*[t[1] for t in expanded_dims], strict=False))
    tensors = [t[0].expand(*t[1]) for t in zip(tensors, expandable_shapes, strict=False)]

    return torch.cat(tensors, dim=dim)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Map each consecutive pair (a, b) of the last dimension to (-b, a)."""
    x = rearrange(x, "... (d r) -> ... d r", r=2)
    x1, x2 = x.unbind(dim=-1)
    x = torch.stack((-x2, x1), dim=-1)
    return rearrange(x, "... d r -> ... (d r)")


class RotaryPositionalEmbedding3D(nn.Module):
    """Splits the head dimension across temporal, height and width, with separate rotary embeddings for each."""

    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        assert self.head_dim % 8 == 0, "head_dim must be a multiple of 8 for 3D RoPE"
        self.base = base
        self.freqs_dict: dict[tuple, torch.Tensor] = {}

    def register_grid_size(self, grid_size: tuple[int, int, int]) -> None:
        """Precompute and cache frequencies for a (T, H, W) grid."""
        if grid_size not in self.freqs_dict:
            self.freqs_dict[grid_size] = self.precompute_freqs_3d(grid_size)

    def _axis_freqs(self, length: int, dim: int) -> torch.Tensor:
        inv_freq = 1.0 / (self.base**(torch.arange(0, dim, 2)[:(dim // 2)].float() / dim))
        freqs = torch.einsum("..., f -> ... f", torch.arange(length, dtype=torch.float32), inv_freq)
        return freqs.repeat_interleave(2, dim=-1)  # Duplicate for complex pair representation

    def precompute_freqs_3d(self, grid_size: tuple[int, int, int]) -> torch.Tensor:
        """Return the [T*H*W, head_dim] frequencies of a (T, H, W) grid."""
        num_frames, height, width = grid_size
        # Temporal gets the remainder to ensure exact division
        dim_hw = 2 * (self.head_dim // 6)
        freqs = broadcast([
            self._axis_freqs(num_frames, self.head_dim - 2 * dim_hw)[:, None, None, :],
            self._axis_freqs(height, dim_hw)[None, :, None, :],
            self._axis_freqs(width, dim_hw)[None, None, :, :],
        ])
        return freqs.flatten(0, 2)

    def forward(self, q: torch.Tensor, k: torch.Tensor, grid_size: tuple[int, int,
                                                                         int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate ``q`` and ``k``, each [B, num_heads, T*H*W, head_dim], in float32."""
        self.register_grid_size(grid_size)
        freqs = self.freqs_dict[grid_size].to(q.device).float()
        cos, sin = freqs.cos()[None, None], freqs.sin()[None, None]
        q_, k_ = q.float(), k.float()
        q_ = (q_ * cos) + (rotate_half(q_) * sin)
        k_ = (k_ * cos) + (rotate_half(k_) * sin)
        return q_.type_as(q), k_.type_as(k)


def apply_rotary_emb_3d(q: torch.Tensor, k: torch.Tensor, rope_module: RotaryPositionalEmbedding3D,
                        grid_size: tuple[int, int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Convenience function to apply 3D RoPE."""
    return rope_module(q, k, grid_size)
