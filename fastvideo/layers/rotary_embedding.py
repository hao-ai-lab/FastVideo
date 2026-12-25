# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/model_executor/layers/rotary_embedding.py

# Adapted from
# https://github.com/huggingface/transformers/blob/v4.33.2/src/transformers/models/llama/modeling_llama.py
# Copyright 2023 The vLLM team.
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Rotary Positional Embeddings."""
from typing import Any

import torch

from fastvideo.distributed.parallel_state import get_sp_group
from fastvideo.layers.custom_op import CustomOp
from fastvideo.logger import init_logger

logger = init_logger(__name__)


def _rotate_neox(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _rotate_gptj(x: torch.Tensor) -> torch.Tensor:
    return torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)


def apply_rotary_emb(
    x: torch.Tensor,
    freqs_cis: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    use_real: bool = True,
    use_real_unbind_dim: int = -1,
    sequence_dim: int = 2,
) -> torch.Tensor:
    """Apply rotary embeddings to a query or key tensor.

    Args:
        x: [B, H, S, D] if sequence_dim=2, [B, S, H, D] if sequence_dim=1.
        freqs_cis: ``(cos, sin)``, each [S, D], or one complex tensor if ``use_real`` is False.
        use_real_unbind_dim: -1 rotates interleaved pairs (flux, cogvideox, hunyuan-dit); -2 rotates halves
            (Stable Audio, OmniGen, CogView4, Cosmos).
    """
    if not use_real:
        # used for lumina
        x_rotated = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        return torch.view_as_real(x_rotated * freqs_cis.unsqueeze(2)).flatten(3).type_as(x)

    cos, sin = freqs_cis  # [S, D]
    cos, sin = cos.to(x.device), sin.to(x.device)
    if sequence_dim == 2:
        cos, sin = cos[None, None, :, :], sin[None, None, :, :]
    elif sequence_dim == 1:
        cos, sin = cos[None, :, None, :], sin[None, :, None, :]
    else:
        raise ValueError(f"sequence_dim must be 1 or 2, got {sequence_dim}")

    if use_real_unbind_dim == -1:
        x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
        x_rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(3)
    elif use_real_unbind_dim == -2:
        x_real, x_imag = x.reshape(*x.shape[:-1], 2, -1).unbind(-2)
        x_rotated = torch.cat([-x_imag, x_real], dim=-1)
    else:
        raise ValueError(f"`use_real_unbind_dim={use_real_unbind_dim}` but should be -1 or -2.")
    return (x.float() * cos + x_rotated.float() * sin).to(x.dtype)


def _apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, is_neox_style: bool) -> torch.Tensor:
    """Rotate ``x`` [num_tokens, num_heads, head_size] by cos/sin [num_tokens, rope_dim].

    ``rope_dim == head_size`` uses the rotate_half style (HunyuanVideo); ``head_size // 2`` uses the Neox/GPT-J
    style selected by ``is_neox_style``.
    """
    full_dim = cos.shape[-1] == x.shape[-1]
    cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    if full_dim:
        x_real, x_imag = x.float().reshape(*x.shape[:-1], -1, 2).unbind(-1)
        x_rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(-2)
        return (x.float() * cos + x_rotated * sin).type_as(x)
    x1, x2 = torch.chunk(x, 2, dim=-1) if is_neox_style else (x[..., ::2], x[..., 1::2])
    o1 = (x1.float() * cos - x2.float() * sin).type_as(x)
    o2 = (x2.float() * cos + x1.float() * sin).type_as(x)
    if is_neox_style:
        return torch.cat((o1, o2), dim=-1)
    return torch.stack((o1, o2), dim=-1).flatten(-2)


@CustomOp.register("rotary_embedding")
class RotaryEmbedding(CustomOp):
    """Original rotary positional embedding."""

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: int | float,
        is_neox_style: bool,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.head_size = head_size
        self.rotary_dim = rotary_dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        self.is_neox_style = is_neox_style
        self.dtype = dtype

        self.cos_sin_cache: torch.Tensor
        self.register_buffer("cos_sin_cache", self._compute_cos_sin_cache().to(dtype), persistent=False)

    def _compute_inv_freq(self, base: int | float) -> torch.Tensor:
        # NOTE(woosuk): To exactly match the HF implementation, we need to
        # use CPU to compute the cache and then move it to GPU. However, we
        # create the cache on GPU for faster initialization. This may cause
        # a slight numerical difference between the HF implementation and ours.
        return 1.0 / (base**(torch.arange(0, self.rotary_dim, 2, dtype=torch.float) / self.rotary_dim))

    def _compute_cos_sin_cache(self) -> torch.Tensor:
        t = torch.arange(self.max_position_embeddings, dtype=torch.float)
        freqs = torch.einsum("i,j -> ij", t, self._compute_inv_freq(self.base))
        return torch.cat((freqs.cos(), freqs.sin()), dim=-1)

    def forward_native(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if offsets is not None:
            positions = positions + offsets
        positions = positions.flatten()
        cos, sin = self.cos_sin_cache.index_select(0, positions).chunk(2, dim=-1)

        def rotate(x: torch.Tensor) -> torch.Tensor:
            tokens = x.view(positions.shape[0], -1, self.head_size)
            rotated = _apply_rotary_emb(tokens[..., :self.rotary_dim], cos, sin, self.is_neox_style)
            return torch.cat((rotated, tokens[..., self.rotary_dim:]), dim=-1).reshape(x.shape)

        return rotate(query), rotate(key)

    def extra_repr(self) -> str:
        return (f"head_size={self.head_size}, rotary_dim={self.rotary_dim}"
                f", max_position_embeddings={self.max_position_embeddings}"
                f", base={self.base}, is_neox_style={self.is_neox_style}")


def _to_tuple(x: int | tuple[int, ...], dim: int = 2) -> tuple[int, ...]:
    if isinstance(x, int):
        return (x, ) * dim
    if len(x) == dim:
        return x
    raise ValueError(f"Expected length {dim} or int, but got {x}")


def get_meshgrid_nd(start: int | tuple[int, ...], *args: int | tuple[int, ...], dim: int = 2) -> torch.Tensor:
    """Get an n-D meshgrid of shape [dim, ...].

    ``(num)`` covers 0..num, ``(start, stop)`` uses step 1, and ``(start, stop, num)`` takes num points without the
    endpoint. Each is an int or an n-tuple; the grid is stacked in tuple order.
    """
    if len(args) == 0:
        num = _to_tuple(start, dim=dim)
        start, stop = (0, ) * dim, num
    elif len(args) == 1:
        start, stop = _to_tuple(start, dim=dim), _to_tuple(args[0], dim=dim)
        num = tuple(stop[i] - start[i] for i in range(dim))
    elif len(args) == 2:
        start, stop, num = (_to_tuple(value, dim=dim) for value in (start, *args))
    else:
        raise ValueError(f"len(args) should be 0, 1 or 2, but got {len(args)}")

    # PyTorch implement of np.linspace(start[i], stop[i], num[i], endpoint=False)
    axis_grid = [torch.linspace(start[i], stop[i], num[i] + 1, dtype=torch.float32)[:num[i]] for i in range(dim)]
    return torch.stack(torch.meshgrid(*axis_grid, indexing="ij"), dim=0)


def get_1d_rotary_pos_embed(
    dim: int,
    pos: torch.FloatTensor | int,
    theta: float = 10000.0,
    theta_rescale_factor: float = 1.0,
    interpolation_factor: float = 1.0,
    dtype: torch.dtype = torch.float32,
    use_real: bool = True,
    freqs_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return 1-D rotary (cos, sin) for ``pos``, each [S, D] if ``use_real`` else [S, D/2].

    ``pos`` is a position tensor [S] or an int S for 0..S-1. ``theta_rescale_factor`` rescales theta and
    ``interpolation_factor`` scales the positions.
    """
    if isinstance(pos, int):
        pos = torch.arange(pos).float()

    # freqs_dtype is an alias for dtype (Diffusers-compatible calling convention).
    if freqs_dtype is not None:
        dtype = freqs_dtype

    # proposed by reddit user bloc97, to rescale rotary embeddings to longer sequence length without fine-tuning
    # has some connection to NTK literature
    if theta_rescale_factor != 1.0:
        theta *= theta_rescale_factor**(dim / (dim - 2))

    freqs = 1.0 / (theta**(torch.arange(0, dim, 2, device=pos.device)[:(dim // 2)].to(dtype) / dim))  # [D/2]
    freqs = torch.outer(pos * interpolation_factor, freqs)  # [S, D/2]
    freqs_cos, freqs_sin = freqs.cos(), freqs.sin()
    if use_real:
        # rotate_half works on consecutive PAIRS: (x0,x1), (x2,x3)..., so cos/sin must be
        # interleaved: [c0,c0,c1,c1,...]. Using torch.cat would produce [c0,c1,...,c0,c1,...] which is WRONG.
        freqs_cos = freqs_cos.repeat_interleave(2, dim=-1)  # [S, D]
        freqs_sin = freqs_sin.repeat_interleave(2, dim=-1)  # [S, D]
    return freqs_cos, freqs_sin


def _per_axis(value: float | list[float], ndim: int, name: str) -> list[float]:
    if isinstance(value, int | float):
        value = [value] * ndim
    elif isinstance(value, list) and len(value) == 1:
        value = value * ndim
    assert len(value) == ndim, f"len({name}) should equal to len(rope_dim_list)"
    return value


def get_nd_rotary_pos_embed(
    rope_dim_list,
    start,
    *args,
    theta=10000.0,
    theta_rescale_factor: float | list[float] = 1.0,
    interpolation_factor: float | list[float] = 1.0,
    shard_dim: int = 0,
    sp_rank: int = 0,
    sp_world_size: int = 1,
    dtype: torch.dtype = torch.float32,
    start_frame: int = 0,
    use_real: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """n-D RoPE: (cos, sin) of shape [prod(grid), D] if ``use_real`` else [prod(grid), D/2].

    Args:
        rope_dim_list: Dimension of each axis' rope; should sum to the attention head_dim.
        start, *args: See :func:`get_meshgrid_nd`.
        theta_rescale_factor, interpolation_factor: One value, or one per axis; see :func:`get_1d_rotary_pos_embed`.
        shard_dim: The axis split over the ``sp_world_size`` sequence-parallel ranks.
        start_frame: Offset added to the first axis.
    """
    ndim = len(rope_dim_list)
    grid = get_meshgrid_nd(start, *args, dim=ndim)  # [3, W, H, D] / [2, W, H]
    if start_frame > 0:
        grid[0] += start_frame

    assert shard_dim < ndim, f"shard_dim {shard_dim} must be less than number of dimensions {ndim}"
    if sp_world_size > 1:
        size = grid.shape[1:][shard_dim]
        assert size % sp_world_size == 0, (f"Dimension {shard_dim} with size {size} is not divisible "
                                           f"by sequence parallel world size {sp_world_size}")
        shard_size = size // sp_world_size
        grid = grid.narrow(1 + shard_dim % ndim, sp_rank * shard_size, shard_size)

    theta_rescale_factor = _per_axis(theta_rescale_factor, ndim, "theta_rescale_factor")
    interpolation_factor = _per_axis(interpolation_factor, ndim, "interpolation_factor")
    embs = [
        get_1d_rotary_pos_embed(
            rope_dim_list[i],
            grid[i].reshape(-1),
            theta,
            theta_rescale_factor=theta_rescale_factor[i],
            interpolation_factor=interpolation_factor[i],
            dtype=dtype,
            use_real=use_real,
        ) for i in range(ndim)
    ]
    cos = torch.cat([emb[0] for emb in embs], dim=1)
    sin = torch.cat([emb[1] for emb in embs], dim=1)
    return cos, sin


_ROTARY_POS_EMBED_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
# Bound the table cache so long-running servers / causal models (which vary
# start_frame per frame) cannot grow it without limit; entries are large float64
# tensors. Least-recently-used eviction keeps the active resolution(s) hot while
# capping memory.
_ROTARY_POS_EMBED_CACHE_MAXSIZE = 16


def _hashable(value: Any) -> Any:
    return tuple(value) if isinstance(value, list | tuple) else value


def get_rotary_pos_embed(
    rope_sizes,
    hidden_size,
    heads_num,
    rope_dim_list,
    rope_theta,
    theta_rescale_factor=1.0,
    interpolation_factor=1.0,
    shard_dim: int = 0,
    do_sp_sharding: bool = False,
    dtype: torch.dtype = torch.float32,
    start_frame: int = 0,
    use_real: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cached (cos, sin) for a (t, h, w) grid, each [S, D] if ``use_real`` else [S, D/2].

    ``rope_dim_list=None`` splits the head dimension evenly over the axes. ``do_sp_sharding`` returns only this
    sequence-parallel rank's part of axis ``shard_dim``. See :func:`get_nd_rotary_pos_embed` for the rest.
    """
    head_dim = hidden_size // heads_num
    if rope_dim_list is None:
        rope_dim_list = [head_dim // 3] * 3
    assert sum(rope_dim_list) == head_dim, "sum(rope_dim_list) should equal to head_dim of attention layer"

    sp_rank, sp_world_size = 0, 1
    if do_sp_sharding:
        sp_group = get_sp_group()
        sp_rank, sp_world_size = sp_group.rank_in_group, sp_group.world_size

    # Memoize on every output-affecting argument; the table is constant across
    # denoising steps, so this avoids recomputing the float64 cos/sin tables.
    cache_key = (
        _hashable(rope_sizes),
        tuple(rope_dim_list),
        rope_theta,
        _hashable(theta_rescale_factor),
        _hashable(interpolation_factor),
        shard_dim,
        sp_rank,
        sp_world_size,
        dtype,
        start_frame,
        use_real,
    )
    cached = _ROTARY_POS_EMBED_CACHE.get(cache_key)
    if cached is not None:
        # Move to most-recently-used position so the active table is not evicted
        # when several resolutions / buckets share the process (LRU recency).
        # Pop with a default: a concurrent eviction between the get() above and
        # here would otherwise raise KeyError on the hit path.
        if _ROTARY_POS_EMBED_CACHE.pop(cache_key, None) is not None:
            _ROTARY_POS_EMBED_CACHE[cache_key] = cached
        return cached

    freqs = get_nd_rotary_pos_embed(
        rope_dim_list,
        rope_sizes,
        theta=rope_theta,
        theta_rescale_factor=theta_rescale_factor,
        interpolation_factor=interpolation_factor,
        shard_dim=shard_dim,
        sp_rank=sp_rank,
        sp_world_size=sp_world_size,
        dtype=dtype,
        start_frame=start_frame,
        use_real=use_real,
    )
    # The returned tensors are shared cache entries: callers must never mutate
    # them in place. Note .to(device) is an identity alias when the tensor is
    # already on the target device (e.g. CPU runs), so it does NOT guarantee a
    # copy — treat the tables as read-only and copy before any in-place op.
    # Reached only on a miss, so evict the least-recently-used entry at capacity.
    if len(_ROTARY_POS_EMBED_CACHE) >= _ROTARY_POS_EMBED_CACHE_MAXSIZE:
        _ROTARY_POS_EMBED_CACHE.pop(next(iter(_ROTARY_POS_EMBED_CACHE)))
    _ROTARY_POS_EMBED_CACHE[cache_key] = freqs
    return freqs


_ROPE_DICT: dict[tuple, RotaryEmbedding] = {}


def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: int | float,
    is_neox_style: bool = True,
    rope_scaling: dict[str, Any] | None = None,
    dtype: torch.dtype | None = None,
    partial_rotary_factor: float = 1.0,
) -> RotaryEmbedding:
    if dtype is None:
        dtype = torch.get_default_dtype()
    rope_scaling_args = None
    if rope_scaling is not None:
        # Transforms every value that is a list into a tuple for caching calls
        rope_scaling_args = tuple((k, tuple(v) if isinstance(v, list) else v) for k, v in rope_scaling.items())
    if partial_rotary_factor < 1.0:
        rotary_dim = int(rotary_dim * partial_rotary_factor)
    key = (head_size, rotary_dim, max_position, base, is_neox_style, rope_scaling_args, dtype)
    if key not in _ROPE_DICT:
        if rope_scaling is not None:
            raise ValueError(f"Unknown RoPE scaling {rope_scaling}")
        _ROPE_DICT[key] = RotaryEmbedding(head_size, rotary_dim, max_position, base, is_neox_style, dtype)
    return _ROPE_DICT[key]
