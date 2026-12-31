# SPDX-License-Identifier: Apache-2.0
"""MOSS-Image DiT. Adapted from OpenMOSS-Team/MOSS-Image-SFT/pipeline_moss_image.py (Apache-2.0)."""

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from fastvideo.attention import LocalAttention
from fastvideo.configs.models.dits.moss_image import MossImageConfig
from fastvideo.forward_context import get_forward_context
from fastvideo.layers.layernorm import RMSNorm
from fastvideo.models.dits.base import BaseDiT


def _situ(hidden: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return (4 * torch.tanh(gate / 4) * gate.sigmoid()) * (25 * torch.tanh(hidden / 25))


class _MossRotaryEmbedding(nn.Module):
    """Four equal frequency bands for the reference, frame, row and column axes."""

    def __init__(self, head_dim: int, base: float):
        super().__init__()
        self.base = base
        self.num_bands = head_dim // 8
        self.register_buffer("bands", self._frequencies())

    def _frequencies(self) -> torch.Tensor:
        exponent = torch.arange(self.num_bands, dtype=torch.float32, device="cpu") / self.num_bands
        return 1 / self.base**exponent

    def forward(self, height: int, width: int, length: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        # A whole-model .to(bfloat16) rounds the frequencies irreversibly. Rebuild them in fp32.
        device = self.bands.device
        if self.bands.dtype != torch.float32:
            self.bands = self._frequencies().to(device)
        coords = torch.zeros(height * width + length, 4, device=device, dtype=torch.float32)
        image = coords[:height * width].view(height, width, 4)
        image[..., 1] = length
        image[..., 2] = torch.arange(height, device=device)[:, None] - (height - 1) / 2
        image[..., 3] = torch.arange(width, device=device) - (width - 1) / 2
        coords[height * width:, 1] = torch.arange(length, device=device)
        phase = (coords[..., None] * self.bands).flatten(1)
        # Split-half rotation, as opposed to interleaved complex pairs.
        return tuple(t.to(dtype).repeat(1, 2).unsqueeze(1) for t in (phase.cos(), phase.sin()))


class _MossAttentionBlock(nn.Module):

    def __init__(self, config: MossImageConfig):
        super().__init__()
        self.heads = config.num_heads
        head_dim = config.dim // self.heads
        self.norm1 = RMSNorm(config.dim)
        self.norm2 = RMSNorm(config.dim)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)
        self.attn = LocalAttention(self.heads, head_dim,
                                   supported_attention_backends=config._supported_attention_backends)

    def attend(self, q, k, v, rope):
        cos, sin = rope

        def rotate(x):
            left, right = x.chunk(2, dim=-1)
            return x * cos + torch.cat((-right, left), dim=-1) * sin

        q = rotate(self.q_norm(q.unflatten(-1, (self.heads, -1))))
        k = rotate(self.k_norm(k.unflatten(-1, (self.heads, -1))))
        v = v.unflatten(-1, (self.heads, -1))
        return self.attn(q.to(v.dtype), k.to(v.dtype), v).flatten(2)


class _TextRefiner(_MossAttentionBlock):

    def __init__(self, config: MossImageConfig):
        super().__init__(config)
        dim = config.dim
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ffn_gate = nn.Linear(dim, config.ffn_dim)
        self.ffn_up = nn.Linear(dim, config.ffn_dim)
        self.ffn_down = nn.Linear(config.ffn_dim, dim)

    def forward(self, x, rope):
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        x = x + self.proj(self.attend(q, k, v, rope))
        y = self.norm2(x)
        return x + self.ffn_down(_situ(self.ffn_up(y), self.ffn_gate(y)))


class _TextEmbedder(nn.Module):

    def __init__(self, config: MossImageConfig):
        super().__init__()
        self.proj = nn.Linear(config.text_dim, config.dim)
        self.blocks = nn.ModuleList([_TextRefiner(config) for _ in range(2)])

    def forward(self, context, rope):
        text = self.proj(context.to(self.proj.weight.dtype))
        for block in self.blocks:
            text = block(text, rope)
        return text


class _MossBlock(_MossAttentionBlock):

    def __init__(self, config: MossImageConfig):
        super().__init__(config)
        dim = config.dim
        self.proj = nn.ModuleDict({name: nn.Linear(dim, dim, bias=False) for name in ("q", "k", "v", "o")})
        self.proj["ffn_up_gate"] = nn.Linear(dim, 2 * config.ffn_dim, bias=False)
        self.proj["ffn_down"] = nn.Linear(config.ffn_dim, dim, bias=False)

    def forward(self, x, rope, modulation, skip=False):
        if skip:
            return x
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.chunk(6, dim=1)
        y = self.norm1(x) * (1 + scale_a) + shift_a
        attn = self.attend(self.proj["q"](y), self.proj["k"](y), self.proj["v"](y), rope)
        x = x + self.proj["o"](attn) * gate_a
        y = self.norm2(x) * (1 + scale_f) + shift_f
        hidden, gate = self.proj["ffn_up_gate"](y).chunk(2, dim=-1)
        return x + self.proj["ffn_down"](_situ(hidden, gate)) * gate_f


class MOSSImageTransformer(BaseDiT):
    """Dense joint attention over image tokens followed by the unpadded, refined text."""

    param_names_mapping = MossImageConfig().param_names_mapping
    _fsdp_shard_conditions = MossImageConfig()._fsdp_shard_conditions
    _compile_conditions = MossImageConfig()._compile_conditions
    _supported_attention_backends = MossImageConfig()._supported_attention_backends

    def __init__(self, config: MossImageConfig, hf_config: dict[str, Any]):
        super().__init__(config, hf_config)
        self.hidden_size = dim = config.dim
        self.num_attention_heads = config.num_heads
        self.num_channels_latents = config.latent_channels
        self.video_embedder = nn.Linear(config.latent_channels, dim)
        self.text_embedder = _TextEmbedder(config)
        self.rope = _MossRotaryEmbedding(dim // config.num_heads, config.rope_base)
        self.time_embedding = nn.Sequential(nn.Linear(config.freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.shared_block_modulation = nn.Linear(dim, 6 * dim)
        self.layers = nn.ModuleList([_MossBlock(config) for _ in range(config.num_layers)])
        self.layer_names = ["layers"]
        self.final_norm_video = RMSNorm(dim)
        self.final_linear_video = nn.Linear(dim, config.latent_channels, bias=False)
        self.video_head_modulation = nn.Linear(dim, 2 * dim)

    @staticmethod
    def _get_parameter_dtype(name: str, default_dtype: torch.dtype) -> torch.dtype:
        return torch.float32 if name == "rope.bands" else default_dtype

    def _embed_time(self, timestep: torch.Tensor) -> torch.Tensor:
        # Training evaluated the sinusoid in double precision, then projected the fp32 embedding.
        half = self.config.freq_dim // 2
        frequencies = 10000**(-torch.arange(half, device=timestep.device, dtype=torch.float64) / half)
        phase = timestep.double().reshape(-1, 1) * frequencies
        embedding = torch.cat((phase.cos(), phase.sin()), dim=-1).float()
        return self.time_embedding(embedding.to(self.time_embedding[0].weight.dtype))

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | list[torch.Tensor],
        timestep: torch.Tensor,
        encoder_attention_mask: torch.Tensor | list[torch.Tensor] | None = None,
        guidance: torch.Tensor | None = None,
        skip_layers: Sequence[int] = (),
        slg_start_step: int = 0,
        layerwise_offload: bool = False,
    ) -> torch.Tensor:
        if any(type(i) is not int or not 0 <= i < len(self.layers) for i in skip_layers):
            raise ValueError(f"skip_layers must contain block indices in [0, {len(self.layers)})")
        if slg_start_step and get_forward_context().current_timestep < slg_start_step:
            skip_layers = ()
        if isinstance(encoder_hidden_states, list):
            encoder_hidden_states = encoder_hidden_states[0]
        mask = encoder_attention_mask
        if isinstance(mask, list):
            mask = mask[0] if mask else None
        image = hidden_states
        if image.ndim == 5 and image.shape[2] == 1:
            image = image.squeeze(2)
        if image.ndim != 4 or image.shape[1] != self.num_channels_latents:
            raise ValueError("MOSS-Image expects packed [B, C, H, W] latents or a singleton frame axis")
        batch, _, height, width = image.shape
        if encoder_hidden_states.ndim != 3 or encoder_hidden_states.shape[0] != batch:
            raise ValueError("Text embeddings must have shape [B, S, text_dim]")
        if mask is not None and (mask.shape != encoder_hidden_states.shape[:2] or
                                 (mask.dtype != torch.bool and not torch.all((mask == 0) | (mask == 1)))):
            raise ValueError("Text mask must be a binary [B, S] tensor")

        time = self._embed_time(timestep.reshape(-1).expand(batch))
        modulation = self.shared_block_modulation(time).view(batch, 6, -1)
        head = self.video_head_modulation(time).view(batch, 2, -1)
        tokens = image.flatten(2).transpose(1, 2).to(self.video_embedder.weight.dtype).contiguous()
        image = self.video_embedder(tokens)
        outputs = []
        for row in range(batch):
            context = encoder_hidden_states[row:row + 1]
            if mask is not None:
                context = context[:, mask[row].bool()]
            if not context.shape[1]:
                raise ValueError("Each prompt needs at least one text token")
            rope = self.rope(height, width, context.shape[1], image.dtype)
            text = self.text_embedder(context, tuple(t[height * width:] for t in rope))
            x = torch.cat((image[row:row + 1], text), dim=1)
            for index, block in enumerate(self.layers):
                skip = index in skip_layers
                if skip and not layerwise_offload:
                    continue
                # Run the offload hooks even on an identity block to consume its prefetch and queue the next.
                x = block(x, rope, modulation[row:row + 1], skip=skip)
            x = self.final_norm_video(x[:, :height * width])
            shift, scale = head[row:row + 1].chunk(2, dim=1)
            outputs.append(self.final_linear_video(x * (1 + scale) + shift))
        # Both branches enter CFG in fp32, before the subtraction and Euler update.
        return torch.cat(outputs).transpose(1, 2).reshape_as(hidden_states).float()


EntryClass = MOSSImageTransformer
