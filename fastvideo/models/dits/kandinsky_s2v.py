# SPDX-License-Identifier: Apache-2.0
"""Native FastVideo implementation of the Kandinsky S2V 1.0 speech-to-video transformer.

Ported from the reference ``diffusers.models.transformers.transformer_kandinsky_s2v``
(huggingface/diffusers#15164), which the training code's parameter names match;
this file keeps every one of them, so a published checkpoint loads with an empty
``param_names_mapping``.

The model shares Kandinsky5's text-conditioned DiT layout and adds:

* an audio tower (two plain pre-norm blocks over Qwen2.5-Omni speech features)
  and a frame-aligned speech cross-attention ``cross_attention_v2a`` on a subset
  of the visual blocks: latent frame ``i`` attends only to its own speech tokens;
* one packed visual sequence ``[memory | ref | visual]``: FramePack memory of the
  previous chunk at three temporal scales (at negative temporal RoPE positions),
  the reference frame, and the noisy latent;
* per-token time modulation: ``memory`` and ``ref`` are clean and modulated at
  ``t = 0``, the noisy latent at ``t``.

Inference is batch size 1, as in the reference: the sequence is packed and the
speech cross-attention is frame-aligned, so ``forward`` takes a leading batch axis
of 1 and squeezes it.

Sequence parallelism shards the packed visual sequence (tail-padded to an even
split) across the SP ranks, as Wan does: the visual self-attention is Ulysses
(``DistributedAttention``), the text cross-attention and the speech
cross-attention stay local to each rank's rows. The speech cross-attention is
masked block-diagonal attention over unequal groups, run with raw SDPA (no
FastVideo primitive takes a mask); a rank's slice may start and end mid-frame,
so its noisy rows are scattered onto the frames they touch
(``FrameAlignedPlan``). The text and audio towers are short and run replicated.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from fastvideo.attention import DistributedAttention, LocalAttention
from fastvideo.configs.models.dits import KandinskyS2VConfig
from fastvideo.distributed.communication_op import (sequence_model_parallel_all_gather_with_unpad,
                                                    sequence_model_parallel_shard)
from fastvideo.forward_context import get_forward_context
from fastvideo.distributed.parallel_state import (get_sp_parallel_rank, get_sp_world_size,
                                                  model_parallel_is_initialized)
from fastvideo.layers.linear import ReplicatedLinear
from fastvideo.logger import init_logger
from fastvideo.models.dits.base import BaseDiT
from fastvideo.platforms import AttentionBackendEnum

logger = init_logger(__name__)

_ARCH_CONFIG_DEFAULTS = KandinskyS2VConfig().arch_config

# The first latent frame takes a single audio token, so the rest need at least one frame.
_MIN_DURATION = 2

# Parameter-name components kept in fp32. The checkpoint stores the time embedding
# and every normalisation in fp32, and the reference keeps the AdaLN modulation in
# fp32 too (its ``_keep_in_fp32_modules``): together, every name containing one of these.
_FP32_NAME_PARTS = ("time_embeddings", "modulation", "norm")


def _sp_world_size() -> int:
    # Standalone use (parity tests) runs without a process group.
    return get_sp_world_size() if model_parallel_is_initialized() else 1


def _sp_rank() -> int:
    return get_sp_parallel_rank() if model_parallel_is_initialized() else 0


def get_freqs(dim: int, max_period: float = 10000.0, device: torch.device | None = None) -> torch.Tensor:
    return torch.exp(-math.log(max_period) * torch.arange(start=0, end=dim, dtype=torch.float32, device=device) / dim)


def apply_rotary(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """RoPE apply in fp32 (rope tables are fp32), cast back to ``x.dtype``."""
    x_ = x.reshape(*x.shape[:-1], -1, 1, 2).float()
    return (rope.float() * x_).sum(dim=-1).reshape(*x.shape).to(dtype=x.dtype)


def audio_group_lengths(num_audio_tokens: int, duration: int) -> list[int]:
    """First latent frame gets one audio token, the remaining frames split the rest evenly."""
    if duration < _MIN_DURATION:
        raise ValueError(f"duration must be >= {_MIN_DURATION} to split audio tokens, got {duration}")
    # Fewer tokens than frames leaves empty groups, whose attention rows are fully
    # masked; SDPA returns NaN for those and it spreads through every later block.
    if num_audio_tokens < duration:
        raise ValueError(
            f"{num_audio_tokens} audio tokens cannot cover {duration} latent frames: every frame needs at least one")
    rest = num_audio_tokens - 1
    bounds = [rest * i // (duration - 1) for i in range(duration)]
    return [1] + [end - start for start, end in zip(bounds[:-1], bounds[1:], strict=True)]


def audio_group_index(num_audio_tokens: int, duration: int,
                      device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather index ``(duration, max_len)`` of each latent frame's audio tokens, and a mask of the real ones."""
    lengths = audio_group_lengths(num_audio_tokens, duration)
    starts = [sum(lengths[:i]) for i in range(duration)]
    positions = torch.arange(max(lengths), device=device)
    mask = positions < torch.tensor(lengths, device=device)[:, None]
    # The last group is the longest, so the padded index of every other group still stays in range.
    index = torch.tensor(starts, device=device)[:, None] + positions
    return index, mask


class KandinskyS2VTimeEmbeddings(nn.Module):

    def __init__(self, model_dim: int, time_dim: int, max_period: float = 10000.0):
        super().__init__()
        if model_dim % 2 != 0:
            raise ValueError(f"model_dim must be even, got {model_dim}")
        self.model_dim = model_dim
        self.max_period = max_period
        # A plain attribute rather than a buffer, rebuilt in fp32 by materialize_non_persistent_buffers.
        self.freqs = get_freqs(model_dim // 2, max_period)
        self.in_layer = ReplicatedLinear(model_dim, time_dim, bias=True)
        self.activation = nn.SiLU()
        self.out_layer = ReplicatedLinear(time_dim, time_dim, bias=True)

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        # Kept in fp32 all the way into the AdaLN path (the weights are fp32).
        args = torch.outer(time.to(torch.float32), self.freqs.to(device=time.device))
        time_embed = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        time_embed, _ = self.in_layer(time_embed)
        time_embed, _ = self.out_layer(self.activation(time_embed))
        return time_embed


class KandinskyS2VGeneralEmbeddings(nn.Module):
    """Linear projection plus LayerNorm; used for text, pooled text and audio."""

    def __init__(self, dim: int, model_dim: int):
        super().__init__()
        self.in_layer = ReplicatedLinear(dim, model_dim, bias=True)
        self.norm = nn.LayerNorm(model_dim, elementwise_affine=True)

    def forward(self, embed: torch.Tensor) -> torch.Tensor:
        embed, _ = self.in_layer(embed)
        return self.norm(embed.float()).type_as(embed)


class KandinskyS2VVisualEmbeddings(nn.Module):
    """Patch projection for ``[T, H, W, C]`` visual tokens."""

    def __init__(self, visual_dim: int, model_dim: int, patch_size: tuple[int, int, int]):
        super().__init__()
        self.patch_size = patch_size
        self.in_layer = ReplicatedLinear(math.prod(patch_size) * visual_dim, model_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        duration, height, width, channels = x.shape
        p_t, p_h, p_w = self.patch_size
        x = (x.view(duration // p_t, p_t, height // p_h, p_h, width // p_w, p_w,
                    channels).permute(0, 2, 4, 1, 3, 5, 6).flatten(3, 6))
        x, _ = self.in_layer(x)
        return x


class KandinskyS2VModulation(nn.Module):
    """AdaLN modulation projection."""

    def __init__(self, time_dim: int, model_dim: int, num_params: int):
        super().__init__()
        self.activation = nn.SiLU()
        self.out_layer = ReplicatedLinear(time_dim, num_params * model_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.out_layer(self.activation(x.to(self.out_layer.weight.dtype)))
        return x


class KandinskyS2VFeedForward(nn.Module):

    def __init__(self, dim: int, ff_dim: int):
        super().__init__()
        self.in_layer = ReplicatedLinear(dim, ff_dim, bias=False)
        self.activation = nn.GELU()
        self.out_layer = ReplicatedLinear(ff_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.in_layer(x)
        x, _ = self.out_layer(self.activation(x))
        return x


class FrameAlignedPlan:
    """Where this rank's noisy tokens sit on the ``(frame, token)`` grid of the speech cross-attention.

    Without sequence parallelism the local noisy rows are the whole grid and the
    mapping is a reshape. Under sequence parallelism a rank holds a contiguous
    slice of the packed ``[memory | ref | visual]`` sequence, which may start and
    end mid-frame; its rows are scattered onto the frames they touch, and the
    padding rows of the grid are dropped again.
    """

    def __init__(self, *, local_start: int, local_end: int, num_clean_tokens: int, duration: int,
                 tokens_per_frame: int, kv_index: torch.Tensor, kv_mask: torch.Tensor):
        noisy_start = num_clean_tokens
        noisy_end = num_clean_tokens + duration * tokens_per_frame
        start = max(local_start, noisy_start)
        end = min(local_end, noisy_end)
        # This rank's noisy rows, as a local row range.
        self.row_start = max(start - local_start, 0)
        self.row_end = max(end - local_start, self.row_start)
        self.num_rows = self.row_end - self.row_start
        self.tokens_per_frame = tokens_per_frame
        self.scatter_index: torch.Tensor | None = None
        if self.num_rows == 0:
            return
        first_frame = (start - noisy_start) // tokens_per_frame
        last_frame = (end - 1 - noisy_start) // tokens_per_frame
        self.num_frames = last_frame - first_frame + 1
        self.kv_index = kv_index[first_frame:last_frame + 1]
        self.kv_mask = kv_mask[first_frame:last_frame + 1]
        offset = start - noisy_start - first_frame * tokens_per_frame
        if offset != 0 or self.num_rows != self.num_frames * tokens_per_frame:
            self.scatter_index = torch.arange(offset, offset + self.num_rows, device=kv_index.device)

    def to_grid(self, rows: torch.Tensor) -> torch.Tensor:
        if self.scatter_index is not None:
            grid = rows.new_zeros(self.num_frames * self.tokens_per_frame, *rows.shape[1:])
            rows = grid.index_copy(0, self.scatter_index, rows)
        return rows.reshape(self.num_frames, self.tokens_per_frame, *rows.shape[1:])

    def from_grid(self, grid: torch.Tensor) -> torch.Tensor:
        rows = grid.flatten(0, 1)
        if self.scatter_index is not None:
            rows = rows.index_select(0, self.scatter_index)
        return rows


class KandinskyS2VAttention(nn.Module):
    """Self- or cross-attention; with a ``FrameAlignedPlan`` it is the frame-aligned speech cross-attention.

    ``distributed`` marks the visual self-attention, the one attention over the
    sequence-sharded stream: it runs through Ulysses.
    """

    def __init__(self,
                 num_channels: int,
                 head_dim: int,
                 supported_attention_backends: tuple[AttentionBackendEnum, ...] | None,
                 distributed: bool = False):
        super().__init__()
        if num_channels % head_dim != 0:
            raise ValueError(f"num_channels={num_channels} not divisible by head_dim={head_dim}")
        self.num_heads = num_channels // head_dim

        self.to_query = ReplicatedLinear(num_channels, num_channels, bias=True)
        self.to_key = ReplicatedLinear(num_channels, num_channels, bias=True)
        self.to_value = ReplicatedLinear(num_channels, num_channels, bias=True)
        self.query_norm = nn.RMSNorm(head_dim)
        self.key_norm = nn.RMSNorm(head_dim)
        self.out_layer = ReplicatedLinear(num_channels, num_channels, bias=True)
        self.distributed = distributed
        attention_cls = DistributedAttention if distributed else LocalAttention
        self.attention = attention_cls(
            num_heads=self.num_heads,
            head_size=head_dim,
            causal=False,
            supported_attention_backends=supported_attention_backends,
        )

    def _dense_attention(self,
                         query: torch.Tensor,
                         key: torch.Tensor,
                         value: torch.Tensor,
                         original_seq_len: int | None = None) -> torch.Tensor:
        """``(S, H, D)`` in, ``(S, H, D)`` out."""
        query, key, value = query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0)
        # The attention layers need a pipeline forward context (and Ulysses a process
        # group). Standalone parity tests call the model directly on one GPU, so
        # without either they fall back to SDPA.
        standalone = not model_parallel_is_initialized()
        if not standalone:
            try:
                get_forward_context()
            except AssertionError:
                standalone = _sp_world_size() == 1
        if standalone:
            out = F.scaled_dot_product_attention(query.transpose(1, 2), key.transpose(1, 2),
                                                 value.transpose(1, 2)).transpose(1, 2)
        elif self.distributed:
            out, _ = self.attention(query, key, value, original_seq_len=original_seq_len)
        else:
            out = self.attention(query, key, value)
        return out.squeeze(0)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        rotary_emb: torch.Tensor | None = None,
        audio_plan: FrameAlignedPlan | None = None,
        original_seq_len: int | None = None,
    ) -> torch.Tensor:
        cond = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        shape, cond_shape = hidden_states.shape[:-1], cond.shape[:-1]

        query, _ = self.to_query(hidden_states)
        key, _ = self.to_key(cond)
        value, _ = self.to_value(cond)
        query = query.reshape(*shape, self.num_heads, -1)
        key = key.reshape(*cond_shape, self.num_heads, -1)
        value = value.reshape(*cond_shape, self.num_heads, -1)

        query = self.query_norm(query.float()).type_as(query)
        key = self.key_norm(key.float()).type_as(key)

        if rotary_emb is not None:
            query = apply_rotary(query, rotary_emb).type_as(query)
            key = apply_rotary(key, rotary_emb).type_as(key)

        if audio_plan is not None:
            # Block-diagonal attention: latent frame i attends exactly to its own audio tokens. The frames are equal
            # in size, so the query is laid out on a (frame, token) grid; the audio groups are not, so they are
            # gathered into a padded batch axis and masked.
            query = audio_plan.to_grid(query)
            key = key[audio_plan.kv_index]
            value = value[audio_plan.kv_index]
            hidden_states = audio_plan.from_grid(
                F.scaled_dot_product_attention(
                    query.transpose(1, 2),
                    key.transpose(1, 2),
                    value.transpose(1, 2),
                    attn_mask=audio_plan.kv_mask[:, None, None, :],
                ).transpose(1, 2))
        else:
            hidden_states = self._dense_attention(query, key, value, original_seq_len)

        hidden_states, _ = self.out_layer(hidden_states.flatten(-2, -1))
        return hidden_states


class KandinskyS2VOutLayer(nn.Module):
    """Takes ``time_embed_idx`` to pick a modulation row per token."""

    def __init__(self, model_dim: int, time_dim: int, visual_dim: int, patch_size: tuple[int, int, int]):
        super().__init__()
        self.patch_size = patch_size
        self.modulation = KandinskyS2VModulation(time_dim, model_dim, 2)
        self.norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.out_layer = ReplicatedLinear(model_dim, math.prod(patch_size) * visual_dim, bias=True)

    def forward(self, visual_embed: torch.Tensor, time_embed: torch.Tensor,
                time_embed_idx: torch.Tensor) -> torch.Tensor:
        """``(T, H, W, model_dim)`` -> ``(T*p0, H*p1, W*p2, visual_dim)``."""
        shift, scale = (p.float()[:, None, None].index_select(0, time_embed_idx)
                        for p in torch.chunk(self.modulation(time_embed), 2, dim=-1))
        visual_embed = (self.norm(visual_embed.float()) * (scale + 1.0) + shift).type_as(visual_embed)
        x, _ = self.out_layer(visual_embed)

        duration, height, width, _ = x.shape
        return (x.view(duration, height, width, -1,
                       *self.patch_size).permute(0, 4, 1, 5, 2, 6, 3).flatten(0, 1).flatten(1, 2).flatten(2, 3))


class KandinskyS2VRoPE1D(nn.Module):

    def __init__(self, dim: int, max_pos: int = 1024, max_period: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_pos = max_pos
        self.max_period = max_period
        # A plain attribute rather than a buffer, so a dtype cast leaves the table in fp32.
        self.args = self._build(torch.device("cpu"))

    def _build(self, device: torch.device) -> torch.Tensor:
        freq = get_freqs(self.dim // 2, self.max_period, device=device)
        return torch.outer(torch.arange(self.max_pos, dtype=freq.dtype, device=device), freq)

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        args = self.args.to(device=pos.device)[pos]
        rope = torch.stack([torch.cos(args), -torch.sin(args), torch.sin(args), torch.cos(args)], dim=-1)
        return rope.view(*rope.shape[:-1], 2, 2).unsqueeze(-4)


class KandinskyS2VRoPE3D(nn.Module):
    """3-D RoPE; the temporal axis spans negative positions for memory frames."""

    def __init__(
        self,
        axes_dims: tuple[int, int, int],
        max_pos: tuple[int, int, int] = (128, 128, 128),
        max_period: float = 10000.0,
    ):
        super().__init__()
        self.axes_dims = axes_dims
        self.max_pos = max_pos
        self.max_period = max_period
        self.offsets_t = max_pos[0]
        # Plain attributes rather than buffers, so a dtype cast leaves the tables in fp32.
        self.args = self._build(torch.device("cpu"))

    def _build(self, device: torch.device) -> list[torch.Tensor]:
        args = []
        for i, (axes_dim, ax_max_pos) in enumerate(zip(self.axes_dims, self.max_pos, strict=True)):
            freq = get_freqs(axes_dim // 2, self.max_period, device=device)
            pos = (torch.arange(-ax_max_pos, ax_max_pos, dtype=freq.dtype, device=device)
                   if i == 0 else torch.arange(ax_max_pos, dtype=freq.dtype, device=device))
            args.append(torch.outer(pos, freq))
        return args

    def forward(
        self,
        shape: tuple[int, int, int],
        pos: list[torch.Tensor],
        scale_factor: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> torch.Tensor:
        duration, height, width = shape
        args_0, args_1, args_2 = (args.to(device=axis_pos.device) for args, axis_pos in zip(self.args, pos, strict=True))
        args_t = args_0[pos[0] + self.offsets_t] / scale_factor[0]
        args_h = args_1[pos[1]] / scale_factor[1]
        args_w = args_2[pos[2]] / scale_factor[2]

        args = torch.cat(
            [
                args_t.view(duration, 1, 1, -1).repeat(1, height, width, 1),
                args_h.view(1, height, 1, -1).repeat(duration, 1, width, 1),
                args_w.view(1, 1, width, -1).repeat(duration, height, 1, 1),
            ],
            dim=-1,
        )
        rope = torch.stack([torch.cos(args), -torch.sin(args), torch.sin(args), torch.cos(args)], dim=-1)
        return rope.view(*rope.shape[:-1], 2, 2).unsqueeze(-4)


def _modulate(norm: nn.LayerNorm, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor,
              idx: torch.Tensor) -> torch.Tensor:
    return (norm(x.float()) * (scale.float().index_select(0, idx) + 1.0) +
            shift.float().index_select(0, idx)).type_as(x)


def _gate(x: torch.Tensor, out: torch.Tensor, gate: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    return (x.float() + gate.float().index_select(0, idx) * out.float()).type_as(x)


class KandinskyS2VTransformerTextEncoderBlock(nn.Module):

    def __init__(self, model_dim: int, time_dim: int, ff_dim: int, head_dim: int,
                 supported_attention_backends: tuple[AttentionBackendEnum, ...] | None):
        super().__init__()
        self.text_modulation = KandinskyS2VModulation(time_dim, model_dim, 6)
        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.self_attention = KandinskyS2VAttention(model_dim, head_dim, supported_attention_backends)
        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.feed_forward = KandinskyS2VFeedForward(model_dim, ff_dim)

    def forward(self, x: torch.Tensor, time_embed: torch.Tensor, rope: torch.Tensor,
                time_embed_idx: torch.Tensor) -> torch.Tensor:
        self_attn_params, ff_params = torch.chunk(self.text_modulation(time_embed), 2, dim=-1)

        shift, scale, gate = torch.chunk(self_attn_params, 3, dim=-1)
        out = self.self_attention(_modulate(self.self_attention_norm, x, shift, scale, time_embed_idx),
                                  rotary_emb=rope)
        x = _gate(x, out, gate, time_embed_idx)

        shift, scale, gate = torch.chunk(ff_params, 3, dim=-1)
        out = self.feed_forward(_modulate(self.feed_forward_norm, x, shift, scale, time_embed_idx))
        return _gate(x, out, gate, time_embed_idx)


class KandinskyS2VTransformerAudioEncoderBlock(nn.Module):
    """Plain pre-norm transformer block: the audio tower is not time-modulated."""

    def __init__(self, model_dim: int, ff_dim: int, head_dim: int,
                 supported_attention_backends: tuple[AttentionBackendEnum, ...] | None):
        super().__init__()
        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=True)
        self.self_attention = KandinskyS2VAttention(model_dim, head_dim, supported_attention_backends)
        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=True)
        self.feed_forward = KandinskyS2VFeedForward(model_dim, ff_dim)

    def forward(self, x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attention(self.self_attention_norm(x.float()).type_as(x), rotary_emb=rope)
        return x + self.feed_forward(self.feed_forward_norm(x.float()).type_as(x))


class KandinskyS2VTransformerDecoderBlock(nn.Module):
    """Visual block; ``enable_audio`` adds the frame-aligned speech adapter."""

    def __init__(self,
                 model_dim: int,
                 time_dim: int,
                 ff_dim: int,
                 head_dim: int,
                 supported_attention_backends: tuple[AttentionBackendEnum, ...] | None,
                 enable_audio: bool = False):
        super().__init__()
        self.visual_modulation = KandinskyS2VModulation(time_dim, model_dim, 9)

        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.self_attention = KandinskyS2VAttention(model_dim,
                                                    head_dim,
                                                    supported_attention_backends,
                                                    distributed=True)

        self.cross_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.cross_attention = KandinskyS2VAttention(model_dim, head_dim, supported_attention_backends)

        self.enable_audio = enable_audio
        if enable_audio:
            self.cross_attention_norm_v2a = nn.LayerNorm(model_dim, elementwise_affine=True)
            self.cross_attention_v2a = KandinskyS2VAttention(model_dim, head_dim, supported_attention_backends)

        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.feed_forward = KandinskyS2VFeedForward(model_dim, ff_dim)

    def forward(
        self,
        visual_embed: torch.Tensor,
        text_embed: torch.Tensor,
        audio_embed: torch.Tensor,
        time_embed: torch.Tensor,
        rope: torch.Tensor,
        time_embed_idx: torch.Tensor,
        audio_plan: FrameAlignedPlan,
        original_seq_len: int,
    ) -> torch.Tensor:
        """``visual_embed`` is this rank's slice of the packed sequence (all of it without SP)."""
        self_attn_params, cross_attn_params, ff_params = torch.chunk(self.visual_modulation(time_embed), 3, dim=-1)

        shift, scale, gate = torch.chunk(self_attn_params, 3, dim=-1)
        out = self.self_attention(_modulate(self.self_attention_norm, visual_embed, shift, scale, time_embed_idx),
                                  rotary_emb=rope,
                                  original_seq_len=original_seq_len)
        visual_embed = _gate(visual_embed, out, gate, time_embed_idx)

        shift, scale, gate = torch.chunk(cross_attn_params, 3, dim=-1)
        out = self.cross_attention(_modulate(self.cross_attention_norm, visual_embed, shift, scale, time_embed_idx),
                                   encoder_hidden_states=text_embed)
        visual_embed = _gate(visual_embed, out, gate, time_embed_idx)

        if self.enable_audio and audio_plan.num_rows > 0:
            # Speech conditions only the noisy tail, frame by frame. The residual is ungated.
            start, end = audio_plan.row_start, audio_plan.row_end
            noisy = visual_embed[start:end]
            out = self.cross_attention_v2a(
                self.cross_attention_norm_v2a(noisy.float()).type_as(noisy),
                encoder_hidden_states=audio_embed,
                audio_plan=audio_plan,
            )
            visual_embed = torch.cat([visual_embed[:start], noisy + out, visual_embed[end:]], dim=0)

        shift, scale, gate = torch.chunk(ff_params, 3, dim=-1)
        out = self.feed_forward(_modulate(self.feed_forward_norm, visual_embed, shift, scale, time_embed_idx))
        return _gate(visual_embed, out, gate, time_embed_idx)


@dataclass
class KandinskyS2VTransformerOutput:
    sample: torch.Tensor


class KandinskyS2VTransformer3DModel(BaseDiT):
    """Native FastVideo implementation of the Kandinsky S2V 1.0 transformer."""

    _fsdp_shard_conditions = _ARCH_CONFIG_DEFAULTS._fsdp_shard_conditions
    _compile_conditions = _ARCH_CONFIG_DEFAULTS._compile_conditions
    param_names_mapping = _ARCH_CONFIG_DEFAULTS.param_names_mapping
    reverse_param_names_mapping = _ARCH_CONFIG_DEFAULTS.reverse_param_names_mapping
    lora_param_names_mapping = _ARCH_CONFIG_DEFAULTS.lora_param_names_mapping
    _supported_attention_backends = _ARCH_CONFIG_DEFAULTS._supported_attention_backends

    def __init__(self, config: KandinskyS2VConfig, hf_config: dict[str, Any]) -> None:
        super().__init__(config=config, hf_config=hf_config)
        arch = config.arch_config
        backends = self._supported_attention_backends
        head_dim = sum(arch.axes_dims)
        patch_size = tuple(arch.patch_size)
        self.model_dim = arch.model_dim
        self.enable_framepack = arch.enable_framepack

        # Registered first: layerwise offload hooks only the first top-level nn.ModuleList
        # in registration order, and that has to be the visual blocks.
        self.visual_transformer_blocks = nn.ModuleList([
            KandinskyS2VTransformerDecoderBlock(arch.model_dim,
                                                arch.time_dim,
                                                arch.ff_dim,
                                                head_dim,
                                                backends,
                                                enable_audio=(i in arch.audio_inject_layers))
            for i in range(arch.num_visual_blocks)
        ])

        self.time_embeddings = KandinskyS2VTimeEmbeddings(arch.model_dim, arch.time_dim)
        self.text_embeddings = KandinskyS2VGeneralEmbeddings(arch.in_text_dim, arch.model_dim)
        self.pooled_text_embeddings = KandinskyS2VGeneralEmbeddings(arch.in_text_dim2, arch.time_dim)
        self.audio_embeddings = KandinskyS2VGeneralEmbeddings(arch.in_audio_dim, arch.model_dim)

        def scaled(coef: tuple[int, int, int]) -> tuple[int, int, int]:
            return (patch_size[0] * coef[0], patch_size[1] * coef[1], patch_size[2] * coef[2])

        self.visual_embeddings = KandinskyS2VVisualEmbeddings(arch.in_visual_dim, arch.model_dim, patch_size)
        self.visual_embeddings_proj1x = KandinskyS2VVisualEmbeddings(arch.in_visual_dim, arch.model_dim,
                                                                     scaled(arch.patch_proj1x_coef))
        self.visual_embeddings_proj2x = KandinskyS2VVisualEmbeddings(arch.in_visual_dim, arch.model_dim,
                                                                     scaled(arch.patch_proj2x_coef))
        self.visual_embeddings_proj4x = KandinskyS2VVisualEmbeddings(arch.in_visual_dim, arch.model_dim,
                                                                     scaled(arch.patch_proj4x_coef))
        # 0 = visual, 1 = reference frame, 2 = memory
        self.mask_embeddings = nn.Embedding(3, arch.model_dim)

        self.text_rope_embeddings = KandinskyS2VRoPE1D(head_dim, max_pos=arch.text_rope_max_pos)
        self.text_transformer_blocks = nn.ModuleList([
            KandinskyS2VTransformerTextEncoderBlock(arch.model_dim, arch.time_dim, arch.ff_dim, head_dim, backends)
            for _ in range(arch.num_text_blocks)
        ])

        self.audio_rope_embeddings = KandinskyS2VRoPE1D(head_dim)
        self.audio_transformer_blocks = nn.ModuleList([
            KandinskyS2VTransformerAudioEncoderBlock(arch.model_dim, arch.ff_dim, head_dim, backends)
            for _ in range(arch.num_audio_blocks)
        ])

        self.visual_rope_embeddings = KandinskyS2VRoPE3D(tuple(arch.axes_dims))
        self.out_layer = KandinskyS2VOutLayer(arch.model_dim, arch.time_dim, arch.out_visual_dim, patch_size)

        self.hidden_size = arch.hidden_size
        self.num_attention_heads = arch.num_attention_heads
        self.num_channels_latents = arch.num_channels_latents
        self.__post_init__()

    def _get_parameter_dtype(self, name: str, default_dtype: torch.dtype) -> torch.dtype:
        if any(part in name for part in _FP32_NAME_PARTS):
            return torch.float32
        return default_dtype

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states_image: torch.Tensor | None = None,
        *,
        audio_hidden_states: torch.Tensor,
        reference_hidden_states: torch.Tensor,
        memory_hidden_states: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        pooled_projections: torch.Tensor,
        visual_rope_pos: list[torch.Tensor],
        reference_rope_pos: list[torch.Tensor],
        memory_rope_pos: tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
        text_rope_pos: torch.Tensor,
        audio_rope_pos: torch.Tensor,
        scale_factor: tuple[float, float, float] = (1.0, 1.0, 1.0),
        return_dict: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor | KandinskyS2VTransformerOutput:
        """Denoise one chunk.

        Args:
            hidden_states: noisy latent, ``(1, T, H, W, C)``.
            encoder_hidden_states: text embeddings, ``(1, S_text, in_text_dim)``.
            timestep: current timestep, ``(1,)``.
            audio_hidden_states: speech features, ``(1, S_audio, in_audio_dim)``.
            reference_hidden_states: reference frame latent, ``(1, 1, H, W, C)``.
            memory_hidden_states: FramePack memory at 4x / 2x / 1x, each ``(1, T_i, H_i, W_i, C)``.
            pooled_projections: pooled CLIP text embedding, ``(1, in_text_dim2)``.
            visual_rope_pos / reference_rope_pos / memory_rope_pos: per-axis RoPE positions.
            text_rope_pos: 1-D RoPE positions of the text tokens.
            audio_rope_pos: latent frame each speech token belongs to.
            scale_factor: RoPE scale per axis.

        Returns the predicted velocity (or pi-Flow grid), ``(1, T, H, W, out_visual_dim)``.
        """
        if hidden_states.shape[0] != 1:
            raise ValueError(f"batch size must be 1, got {hidden_states.shape[0]}")

        x = hidden_states.squeeze(0)
        ref = reference_hidden_states.squeeze(0)
        memory = tuple(m.squeeze(0) for m in memory_hidden_states)
        text_embed = encoder_hidden_states.squeeze(0)
        audio_embed = audio_hidden_states.squeeze(0)

        device = x.device
        duration = x.shape[0]

        text_embed = self.text_embeddings(text_embed)
        audio_embed = self.audio_embeddings(audio_embed)

        time_embed = self.time_embeddings(timestep)
        time_embed_clean = self.time_embeddings(torch.zeros_like(timestep))
        pooled = self.pooled_text_embeddings(pooled_projections)
        time_embed = time_embed + pooled
        time_embed_clean = time_embed_clean + pooled
        # row 0 -> memory / ref (t = 0), row 1 -> visual (t)
        time_embed_full = torch.stack((time_embed_clean, time_embed), dim=1).flatten(0, 1)

        text_rope = self.text_rope_embeddings(text_rope_pos)
        text_time_embed_idx = torch.zeros(text_embed.shape[0], dtype=torch.int32, device=device)
        for block in self.text_transformer_blocks:
            text_embed = block(text_embed, time_embed, text_rope, text_time_embed_idx)

        audio_rope = self.audio_rope_embeddings(audio_rope_pos)
        for block in self.audio_transformer_blocks:
            audio_embed = block(audio_embed, audio_rope)

        visual_embed = self.visual_embeddings(x)
        visual_shape = visual_embed.shape[:-1]
        visual_rope = self.visual_rope_embeddings(visual_shape, visual_rope_pos, scale_factor).flatten(0, 2)
        visual_embed = visual_embed.flatten(0, 2)

        ref_embed = self.visual_embeddings(ref)
        ref_rope = self.visual_rope_embeddings(ref_embed.shape[:-1], reference_rope_pos, scale_factor).flatten(0, 2)
        ref_embed = ref_embed.flatten(0, 2)

        # The FramePack memory at its three temporal scales.
        memory_4x, memory_2x, memory_1x = memory
        rope_pos_4x, rope_pos_2x, rope_pos_1x = memory_rope_pos
        memory_parts = [(self.visual_embeddings_proj1x(memory_1x), rope_pos_1x)]
        if self.enable_framepack:
            memory_parts = [
                (self.visual_embeddings_proj4x(memory_4x), rope_pos_4x),
                (self.visual_embeddings_proj2x(memory_2x), rope_pos_2x),
                *memory_parts,
            ]
        memory_embed = torch.cat([embed.flatten(0, 2) for embed, _ in memory_parts], dim=0)
        memory_rope = torch.cat(
            [
                self.visual_rope_embeddings(embed.shape[:-1], rope_pos, scale_factor).flatten(0, 2)
                for embed, rope_pos in memory_parts
            ],
            dim=0,
        )

        visual_embed = visual_embed + self.mask_embeddings(torch.tensor(0, device=device))
        ref_embed = ref_embed + self.mask_embeddings(torch.tensor(1, device=device))
        memory_embed = memory_embed + self.mask_embeddings(torch.tensor(2, device=device))

        num_visual_tokens = visual_embed.shape[0]
        num_clean_tokens = memory_embed.shape[0] + ref_embed.shape[0]
        visual_embed_full = torch.cat([memory_embed, ref_embed, visual_embed], dim=0)
        visual_rope_full = torch.cat([memory_rope, ref_rope, visual_rope], dim=0)
        time_embed_idx_full = torch.cat([
            torch.zeros(num_clean_tokens, dtype=torch.int32, device=device),
            torch.ones(num_visual_tokens, dtype=torch.int32, device=device),
        ])

        audio_index, audio_mask = audio_group_index(audio_embed.shape[0], duration, device)

        # Sequence parallelism: every rank keeps one even, tail-padded slice of the packed stream.
        sp_size = _sp_world_size()
        if self.num_attention_heads % sp_size != 0:
            raise ValueError(f"{self.num_attention_heads} attention heads cannot be split over {sp_size} "
                             "sequence-parallel ranks")
        original_seq_len = visual_embed_full.shape[0]
        if sp_size > 1:
            visual_embed_full, _ = sequence_model_parallel_shard(visual_embed_full, dim=0)
            visual_rope_full, _ = sequence_model_parallel_shard(visual_rope_full, dim=0)
            time_embed_idx_full, _ = sequence_model_parallel_shard(time_embed_idx_full, dim=0)
        local_start = _sp_rank() * visual_embed_full.shape[0]
        audio_plan = FrameAlignedPlan(
            local_start=local_start,
            local_end=min(local_start + visual_embed_full.shape[0], original_seq_len),
            num_clean_tokens=num_clean_tokens,
            duration=visual_shape[0],
            tokens_per_frame=visual_shape[1] * visual_shape[2],
            kv_index=audio_index,
            kv_mask=audio_mask,
        )

        for block in self.visual_transformer_blocks:
            visual_embed_full = block(
                visual_embed_full,
                text_embed,
                audio_embed,
                time_embed_full,
                visual_rope_full,
                time_embed_idx_full,
                audio_plan,
                original_seq_len,
            )

        if sp_size > 1:
            visual_embed_full = sequence_model_parallel_all_gather_with_unpad(visual_embed_full,
                                                                              original_seq_len,
                                                                              dim=0)
        visual_embed = visual_embed_full[-num_visual_tokens:].reshape(*visual_shape, self.model_dim)
        visual_time_embed_idx = torch.zeros(visual_shape[0], dtype=torch.int32, device=device)
        out = self.out_layer(visual_embed, time_embed, visual_time_embed_idx).unsqueeze(0)

        if return_dict:
            return KandinskyS2VTransformerOutput(sample=out)
        return out

    def materialize_non_persistent_buffers(self, device: torch.device, dtype: torch.dtype | None = None) -> None:
        """Rebuild the fp32 RoPE tables and time frequencies, which a meta-device build leaves on meta.

        Built on the CPU, as the reference builds them, then moved: ``exp`` on the GPU differs in the last bit.
        """
        cpu = torch.device("cpu")
        self.time_embeddings.freqs = get_freqs(self.time_embeddings.model_dim // 2,
                                               self.time_embeddings.max_period,
                                               device=cpu).to(device)
        for rope1d in (self.text_rope_embeddings, self.audio_rope_embeddings):
            rope1d.args = rope1d._build(cpu).to(device)
        self.visual_rope_embeddings.args = [args.to(device) for args in self.visual_rope_embeddings._build(cpu)]


EntryClass = KandinskyS2VTransformer3DModel
