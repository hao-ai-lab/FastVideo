# SPDX-License-Identifier: Apache-2.0
# Adapted from SandAI-org/MAGI-2-preview (Apache-2.0), revision 073c84f2,
# inference/model/magi2_refiner.py (``Attention``, ``MLP``, ``Adapter``,
# ``TransformerLayer``, ``PostAdapter``, ``Transformer``).
"""MAGI-2 1080p refiner DiT.

A dense single-stream transformer (no MoE, no mHC, no sinks, no timestep
input) over one sequence of video and text tokens. The video tokens come
first, in the block order of ``window_attention.video_block_order``, and
every layer of the release attends through the 3D block window described
there. Parameter names follow the released checkpoint.

Numerics follow the official module: the residual stream enters the blocks
in bf16 and becomes fp32 at the first MLP output (the MLP returns fp32),
q/k/v and the attention gate are computed in fp32 and attention runs in
bf16.

Sequence parallelism shards the sequence; attention is Ulysses over heads
(``num_query_groups`` must be divisible by the SP size).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from fastvideo.configs.models.dits.magi2_refiner import Magi2RefinerArchConfig, Magi2RefinerConfig
from fastvideo.distributed.communication_op import (sequence_model_parallel_all_gather,
                                                    sequence_model_parallel_all_to_all_4D)
from fastvideo.distributed.parallel_state import get_sp_parallel_rank, get_sp_world_size
from fastvideo.logger import init_logger
from fastvideo.models.dits.base import BaseDiT
from fastvideo.models.dits.magi2.layers import (NUM_MODALITIES, ElementWiseFourierEmbed, Modality, ModalityDispatcher,
                                                ModalityGroupedLinear, MultiModalityRMSNorm, apply_rotary_emb_torch,
                                                get_coords, swiglu7)
from fastvideo.models.dits.magi2.window_attention import (ATTN_LENGTH_BUCKET, Magi2WindowLayout, flex_window_attention, padded_length,
                                                          window_block_mask)

logger = init_logger(__name__)

# Rows per MLP matmul. The fp32 SwiGLU input is ``rows x 2 x intermediate``
# (21840 wide in the release): 32k rows keep it near 3 GB. Smaller inputs run
# in one call, exactly like the official module.
_MLP_MAX_ROWS = 1 << 15


def refiner_intermediate_size(hidden_size: int) -> int:
    """Gated-activation width rule of the official refiner ``TransformerLayer``."""
    return int(hidden_size * 4 * 2 / 3) // 4 * 4


class Magi2RefinerAttention(nn.Module):

    def __init__(self, hidden_size: int, num_heads_q: int, num_heads_kv: int, head_dim: int, num_modality: int,
                 use_local_attn: bool, enable_attn_gating: bool) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.num_heads_q = num_heads_q
        self.num_heads_kv = num_heads_kv
        self.q_size = num_heads_q * head_dim
        self.kv_size = num_heads_kv * head_dim
        self.use_local_attn = use_local_attn
        self.enable_attn_gating = enable_attn_gating
        self.pre_norm = MultiModalityRMSNorm(hidden_size, eps=1e-6, num_modality=num_modality)
        self.linear_qkv = ModalityGroupedLinear(hidden_size, self.q_size + 2 * self.kv_size, num_experts=num_modality)
        if enable_attn_gating:
            self.linear_g = ModalityGroupedLinear(hidden_size, num_heads_q, num_experts=num_modality)
        self.linear_proj = ModalityGroupedLinear(self.q_size, hidden_size, num_experts=num_modality)
        self.q_norm = MultiModalityRMSNorm(head_dim, num_modality=num_modality)
        self.k_norm = MultiModalityRMSNorm(head_dim, num_modality=num_modality)

    def _attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                layout: Magi2WindowLayout | None) -> torch.Tensor:
        """``[L, H, D]`` bf16 over the full (SP-gathered) sequence -> ``[L, Hq, D]``."""
        seq_len = q.shape[0]
        if self.use_local_attn and layout is not None:
            # FlexAttention tiles are 128 tokens; the padding keys are masked.
            # Lengths are bucketed so that prompts of similar length (the
            # cond and uncond passes, later requests) share one compiled
            # kernel; whole padding tiles are skipped for real queries.
            pad = padded_length(seq_len, ATTN_LENGTH_BUCKET) - seq_len
            q4, k4, v4 = (F.pad(t, (0, 0, 0, 0, 0, pad)).transpose(0, 1).unsqueeze(0) for t in (q, k, v))
            out = flex_window_attention(q4, k4, v4, window_block_mask(layout, seq_len + pad, q.device))
        else:
            q4, k4, v4 = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
            out = F.scaled_dot_product_attention(q4, k4, v4, enable_gqa=self.num_heads_q != self.num_heads_kv)
        return out.squeeze(0).transpose(0, 1)[:seq_len]

    def forward(self, hidden_states: torch.Tensor, rope: torch.Tensor, modality_dispatcher: ModalityDispatcher,
                layout: Magi2WindowLayout | None) -> torch.Tensor:
        num_tokens = hidden_states.size(0)
        x = self.pre_norm(hidden_states, modality_dispatcher=modality_dispatcher).to(torch.bfloat16)
        qkv = self.linear_qkv(x, modality_dispatcher=modality_dispatcher).to(torch.float32)
        q, k, v = torch.split(qkv, [self.q_size, self.kv_size, self.kv_size], dim=1)
        q = q.reshape(num_tokens, self.num_heads_q, self.head_dim)
        k = k.reshape(num_tokens, self.num_heads_kv, self.head_dim)
        v = v.reshape(num_tokens, self.num_heads_kv, self.head_dim)
        g = None
        if self.enable_attn_gating:
            g = self.linear_g(x, modality_dispatcher=modality_dispatcher).to(torch.float32).unsqueeze(-1)

        q = self.q_norm(q, modality_dispatcher=modality_dispatcher)
        k = self.k_norm(k, modality_dispatcher=modality_dispatcher)

        # Back to sequence order for RoPE and the window mask.
        q = modality_dispatcher.inv_permute(q)
        k = modality_dispatcher.inv_permute(k)
        v = modality_dispatcher.inv_permute(v)
        sin_emb, cos_emb = rope.tensor_split(2, -1)
        q = apply_rotary_emb_torch(q, cos_emb, sin_emb)
        k = apply_rotary_emb_torch(k, cos_emb, sin_emb)
        q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()

        sp_size = get_sp_world_size()
        if sp_size > 1:
            # [S_local, H, D] -> [S_total, H / sp, D]
            q, k, v = (sequence_model_parallel_all_to_all_4D(t.unsqueeze(0), scatter_dim=2, gather_dim=1).squeeze(0)
                       for t in (q, k, v))
        out = self._attend(q, k, v, layout)
        if sp_size > 1:
            out = sequence_model_parallel_all_to_all_4D(out.unsqueeze(0), scatter_dim=1, gather_dim=2).squeeze(0)

        out = modality_dispatcher.permute(out)
        if g is not None:
            out = out * torch.sigmoid(g)
        out = out.reshape(-1, self.q_size).to(torch.bfloat16)
        return self.linear_proj(out, modality_dispatcher=modality_dispatcher)


class Magi2RefinerMLP(nn.Module):
    """SwiGLU7 MLP returning fp32, optionally with one weight set per modality."""

    def __init__(self, hidden_size: int, intermediate_size: int, num_modality: int) -> None:
        super().__init__()
        self.intermediate_size = intermediate_size
        self.pre_norm = MultiModalityRMSNorm(hidden_size, num_modality=num_modality)
        self.up_gate_proj = ModalityGroupedLinear(hidden_size, intermediate_size * 2, num_experts=num_modality)
        self.down_proj = ModalityGroupedLinear(intermediate_size, hidden_size, num_experts=num_modality)

    def forward(self, x: torch.Tensor, modality_dispatcher: ModalityDispatcher) -> torch.Tensor:
        x = self.pre_norm(x, modality_dispatcher=modality_dispatcher).to(torch.bfloat16)
        num_experts = self.up_gate_proj.num_experts
        up = self.up_gate_proj.weight.view(num_experts, -1, self.up_gate_proj.in_features)
        down = self.down_proj.weight.view(num_experts, -1, self.down_proj.in_features)
        groups = [x] if num_experts == 1 else modality_dispatcher.dispatch(x)
        outs = []
        for idx, group in enumerate(groups):
            for rows in group.split(_MLP_MAX_ROWS):
                h = F.linear(rows, up[idx]).to(torch.float32)
                h = swiglu7(h).to(torch.bfloat16)
                outs.append(F.linear(h, down[idx]).to(torch.float32))
        if not outs:
            return x.new_empty((0, x.shape[1]), dtype=torch.float32)
        return torch.cat(outs, dim=0)


class Magi2RefinerLayer(nn.Module):

    def __init__(self, arch: Any, layer_idx: int) -> None:
        super().__init__()
        num_modality = NUM_MODALITIES if layer_idx in arch.mm_layers else 1
        self.attention = Magi2RefinerAttention(hidden_size=arch.hidden_size,
                                               num_heads_q=arch.num_heads_q,
                                               num_heads_kv=arch.num_heads_kv,
                                               head_dim=arch.head_dim,
                                               num_modality=num_modality,
                                               use_local_attn=layer_idx in arch.local_attn_layers,
                                               enable_attn_gating=arch.enable_attn_gating)
        self.mlp = Magi2RefinerMLP(arch.hidden_size, refiner_intermediate_size(arch.hidden_size), num_modality)
        self.post_norm = layer_idx in arch.post_norm_layers
        if self.post_norm:
            self.attn_post_norm = MultiModalityRMSNorm(arch.hidden_size, num_modality=num_modality)
            self.mlp_post_norm = MultiModalityRMSNorm(arch.hidden_size, num_modality=num_modality)

    def forward(self, hidden_states: torch.Tensor, rope: torch.Tensor, modality_dispatcher: ModalityDispatcher,
                layout: Magi2WindowLayout | None) -> torch.Tensor:
        attn_out = self.attention(hidden_states, rope, modality_dispatcher, layout)
        if self.post_norm:
            attn_out = self.attn_post_norm(attn_out, modality_dispatcher=modality_dispatcher)
        hidden_states = hidden_states + attn_out
        mlp_out = self.mlp(hidden_states, modality_dispatcher)
        if self.post_norm:
            mlp_out = self.mlp_post_norm(mlp_out, modality_dispatcher=modality_dispatcher)
        return hidden_states + mlp_out


class Magi2RefinerBlock(nn.Module):

    def __init__(self, arch: Any) -> None:
        super().__init__()
        self.layers = nn.ModuleList([Magi2RefinerLayer(arch, i) for i in range(arch.num_layers)])

    def forward(self, x: torch.Tensor, rope: torch.Tensor, modality_dispatcher: ModalityDispatcher,
                layout: Magi2WindowLayout | None) -> torch.Tensor:
        x = modality_dispatcher.permute(x.to(torch.bfloat16))
        for layer in self.layers:
            x = layer(x, rope, modality_dispatcher, layout)
        return modality_dispatcher.inv_permute(x)


class Magi2RefinerPreAdapter(nn.Module):

    def __init__(self, arch: Any) -> None:
        super().__init__()
        self.hidden_size = arch.hidden_size
        self.channels = (arch.text_in_channels, arch.audio_in_channels, arch.video_in_channels)
        f32 = torch.float32
        self.video_embedder = nn.Linear(arch.video_in_channels, arch.hidden_size, bias=True, dtype=f32)
        self.text_embedder = nn.Linear(arch.text_in_channels, arch.hidden_size, bias=True, dtype=f32)
        self.audio_embedder = nn.Linear(arch.audio_in_channels, arch.hidden_size, bias=True, dtype=f32)
        self.rope = ElementWiseFourierEmbed(arch.hidden_size // arch.num_heads_q)

    def forward(self, x: torch.Tensor, coords_mapping: torch.Tensor, video_idx: torch.Tensor, audio_idx: torch.Tensor,
                text_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rope = self.rope(coords_mapping)
        out = torch.zeros(x.shape[0], self.hidden_size, device=x.device, dtype=x.dtype)
        for idx, embedder, channels in zip((text_idx, audio_idx, video_idx),
                                           (self.text_embedder, self.audio_embedder, self.video_embedder),
                                           self.channels):
            if idx.numel() > 0:
                out.index_copy_(0, idx, embedder(x.index_select(0, idx)[:, :channels]).to(x.dtype))
        return out, rope


class Magi2RefinerPostAdapter(nn.Module):

    def __init__(self, arch: Any) -> None:
        super().__init__()
        self.video_in_channels = arch.video_in_channels
        self.audio_in_channels = arch.audio_in_channels
        f32 = torch.float32
        self.final_norm_video = MultiModalityRMSNorm(arch.hidden_size)
        self.final_norm_audio = MultiModalityRMSNorm(arch.hidden_size)
        self.final_linear_video = nn.Linear(arch.hidden_size, arch.video_in_channels, bias=False, dtype=f32)
        self.final_linear_audio = nn.Linear(arch.hidden_size, arch.audio_in_channels, bias=False, dtype=f32)
        self.final_out_dim = max(arch.video_in_channels, arch.audio_in_channels)

    def forward(self, x: torch.Tensor, video_idx: torch.Tensor, audio_idx: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(x.shape[0], self.final_out_dim, device=x.device, dtype=x.dtype)
        for idx, norm, linear, channels in ((video_idx, self.final_norm_video, self.final_linear_video,
                                             self.video_in_channels), (audio_idx, self.final_norm_audio,
                                                                       self.final_linear_audio, self.audio_in_channels)):
            if idx.numel() > 0:
                h = linear(norm(x.index_select(0, idx).to(norm.weight.dtype)))
                out[:, :channels].index_copy_(0, idx, h.to(out.dtype))
        return out


def _refiner_config(config: Any, hf_config: dict[str, Any] | None) -> Magi2RefinerConfig:
    """The refiner's own config, also when the loader hands over the pipeline's DiT config.

    ``TransformerLoader`` builds every DiT from ``pipeline_config.dit_config``
    (the preview's) updated with the component's ``config.json``; the refiner
    rebuilds its config from that ``config.json`` instead.
    """
    if isinstance(config, Magi2RefinerConfig):
        return config
    refiner = Magi2RefinerConfig()
    refiner.update_model_arch({k: v for k, v in (hf_config or {}).items() if not k.startswith("_")})
    return refiner


class Magi2RefinerTransformer(BaseDiT):
    """MAGI-2 1080p refiner (``block.layers.*`` + pre/post adapters)."""

    _fsdp_shard_conditions = Magi2RefinerArchConfig()._fsdp_shard_conditions
    _compile_conditions = Magi2RefinerArchConfig()._compile_conditions
    _supported_attention_backends = Magi2RefinerArchConfig()._supported_attention_backends
    param_names_mapping = Magi2RefinerArchConfig().param_names_mapping
    reverse_param_names_mapping = Magi2RefinerArchConfig().reverse_param_names_mapping
    lora_param_names_mapping: dict = {}

    def __init__(self, config: Any, hf_config: dict[str, Any] | None = None, **kwargs) -> None:
        config = _refiner_config(config, hf_config)
        super().__init__(config=config, hf_config=hf_config or {}, **kwargs)
        arch = config.arch_config
        self.arch = arch
        self.hidden_size = arch.hidden_size
        self.num_attention_heads = arch.num_heads_q
        self.num_channels_latents = arch.video_in_channels
        self.pre_adapter = Magi2RefinerPreAdapter(arch)
        self.block = Magi2RefinerBlock(arch)
        self.post_adapter = Magi2RefinerPostAdapter(arch)
        # Parameters built with an explicit fp32 dtype stay fp32 when the
        # loader casts everything else to the DiT precision.
        self._param_dtypes = {name: p.dtype for name, p in self.named_parameters()}
        self._param_dtypes.update({name: b.dtype for name, b in self.named_buffers()})
        self.__post_init__()

    def _get_parameter_dtype(self, name: str, default_dtype: torch.dtype) -> torch.dtype:
        return self._param_dtypes.get(name, default_dtype)

    def window_layout(self, video_shape: tuple[int, int, int], num_tokens: int) -> Magi2WindowLayout:
        return Magi2WindowLayout(video_shape=tuple(int(n) for n in video_shape),
                                 block_size=self.arch.window_block_size,
                                 radius=self.arch.window_block_radius,
                                 num_tokens=int(num_tokens))

    def forward(self,
                hidden_states: torch.Tensor,
                encoder_hidden_states: torch.Tensor | list[torch.Tensor] | None = None,
                timestep: torch.LongTensor | None = None,
                encoder_hidden_states_image: torch.Tensor | list[torch.Tensor] | None = None,
                guidance=None,
                *,
                coords_mapping: torch.Tensor,
                modality_mapping: torch.Tensor,
                video_shape: tuple[int, int, int],
                **kwargs) -> torch.Tensor:
        """Run the refiner on one token sequence.

        Args:
            hidden_states: ``[L, C]`` tokens, video first in block order, each
                row holding its modality's channels zero-padded to ``C``.
            coords_mapping: ``[L, 9]`` RoPE coordinates and size metadata.
            modality_mapping: ``[L]`` ``Modality`` ids.
            video_shape: the ``(T, H, W)`` latent grid of the video tokens.

        Returns:
            ``[L, max(video, audio channels)]`` velocity in the dtype of
            ``hidden_states``, only meaningful on video and audio rows.
        """
        del encoder_hidden_states, timestep, encoder_hidden_states_image, guidance, kwargs
        x = hidden_states
        total = x.shape[0]
        sp_size = get_sp_world_size()
        layout = self.window_layout(video_shape, total)
        if sp_size > 1:
            padded = -(-total // sp_size) * sp_size
            x, coords_mapping, modality_mapping = self._pad(x, coords_mapping, modality_mapping, padded)
            shard = padded // sp_size
            sl = slice(get_sp_parallel_rank() * shard, (get_sp_parallel_rank() + 1) * shard)
            x, coords_mapping, modality_mapping = x[sl], coords_mapping[sl], modality_mapping[sl]

        modality_dispatcher = ModalityDispatcher(modality_mapping, NUM_MODALITIES)
        video_idx = (modality_mapping == Modality.VIDEO).nonzero().flatten()
        audio_idx = (modality_mapping == Modality.AUDIO).nonzero().flatten()
        text_idx = (modality_mapping == Modality.TEXT).nonzero().flatten()

        x, rope = self.pre_adapter(x, coords_mapping, video_idx, audio_idx, text_idx)
        x = self.block(x, rope, modality_dispatcher, layout)
        out = self.post_adapter(x, video_idx, audio_idx)

        if sp_size > 1:
            out = sequence_model_parallel_all_gather(out.contiguous(), dim=0)
        return out[:total]

    @staticmethod
    def _pad(x: torch.Tensor, coords_mapping: torch.Tensor, modality_mapping: torch.Tensor,
             padded: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Append SP padding tokens (text modality, masked out of attention) up to ``padded``."""
        pad = padded - x.shape[0]
        if pad == 0:
            return x, coords_mapping, modality_mapping
        x = torch.cat([x, x.new_zeros(pad, x.shape[1])], dim=0)
        pad_coords = get_coords((pad, 1, 1), (pad, 1, 1), device=x.device, dtype=coords_mapping.dtype)
        coords_mapping = torch.cat([coords_mapping, pad_coords], dim=0)
        modality_mapping = torch.cat([modality_mapping, modality_mapping.new_full((pad, ), int(Modality.TEXT))], dim=0)
        return x, coords_mapping, modality_mapping


EntryClass = Magi2RefinerTransformer
