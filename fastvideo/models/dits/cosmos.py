# SPDX-License-Identifier: Apache-2.0

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from fastvideo.configs.models.dits.cosmos import CosmosVideoConfig
from fastvideo.layers.layernorm import RMSNorm
from fastvideo.layers.mlp import MLP
from fastvideo.layers.rotary_embedding import apply_rotary_emb
from fastvideo.layers.visual_embedding import Timesteps
from fastvideo.models.dits.base import BaseDiT


def _patchify(hidden_states: torch.Tensor, patch_size: tuple[int, int, int]) -> torch.Tensor:
    """(B, C, T*pt, H*ph, W*pw) -> (B, T, H, W, C*pt*ph*pw)."""
    batch_size, num_channels, num_frames, height, width = hidden_states.shape
    p_t, p_h, p_w = patch_size
    hidden_states = hidden_states.reshape(batch_size, num_channels, num_frames // p_t, p_t, height // p_h, p_h,
                                          width // p_w, p_w)
    return hidden_states.permute(0, 2, 4, 6, 1, 3, 5, 7).flatten(4, 7)


class CosmosPatchEmbed(nn.Module):

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 patch_size: tuple[int, int, int],
                 bias: bool = True) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Linear(in_channels * patch_size[0] * patch_size[1] * patch_size[2], out_channels, bias=bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.proj(_patchify(hidden_states, self.patch_size))


class CosmosTimestepEmbedding(nn.Module):

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(in_features, out_features, bias=False)
        self.activation = nn.SiLU()
        self.linear_2 = nn.Linear(out_features, 3 * out_features, bias=False)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.activation(self.linear_1(timesteps)))


class CosmosEmbedding(nn.Module):

    def __init__(self, embedding_dim: int, condition_dim: int) -> None:
        super().__init__()
        self.time_proj = Timesteps(embedding_dim, flip_sin_to_cos=True, downscale_freq_shift=0.0)
        self.t_embedder = CosmosTimestepEmbedding(embedding_dim, condition_dim)
        self.norm = RMSNorm(embedding_dim, eps=1e-6)

    def forward(self, hidden_states: torch.Tensor, timestep: torch.LongTensor) -> tuple[torch.Tensor, torch.Tensor]:
        timesteps_proj = self.time_proj(timestep).type_as(hidden_states)
        return self.t_embedder(timesteps_proj), self.norm(timesteps_proj)


class CosmosAdaLayerNorm(nn.Module):

    def __init__(self, in_features: int, hidden_features: int) -> None:
        super().__init__()
        self.embedding_dim = in_features
        self.activation = nn.SiLU()
        self.norm = nn.LayerNorm(in_features, elementwise_affine=False, eps=1e-6)
        self.linear_1 = nn.Linear(in_features, hidden_features, bias=False)
        self.linear_2 = nn.Linear(hidden_features, 2 * in_features, bias=False)

    def forward(self,
                hidden_states: torch.Tensor,
                embedded_timestep: torch.Tensor,
                temb: torch.Tensor | None = None) -> torch.Tensor:
        embedded_timestep = self.linear_2(self.linear_1(self.activation(embedded_timestep)))
        if temb is not None:
            embedded_timestep = embedded_timestep + temb[..., :2 * self.embedding_dim]
        shift, scale = embedded_timestep.chunk(2, dim=-1)

        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            hidden_states = self.norm(hidden_states)
        if embedded_timestep.ndim == 2:
            shift, scale = (x.unsqueeze(1) for x in (shift, scale))
        return hidden_states * (1 + scale) + shift


class CosmosAdaLayerNormZero(nn.Module):

    def __init__(self, in_features: int, hidden_features: int | None = None) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_features, elementwise_affine=False, eps=1e-6)
        self.activation = nn.SiLU()
        self.linear_1 = (nn.Identity()
                         if hidden_features is None else nn.Linear(in_features, hidden_features, bias=False))
        self.linear_2 = nn.Linear(hidden_features, 3 * in_features, bias=False)

    def forward(self,
                hidden_states: torch.Tensor,
                embedded_timestep: torch.Tensor,
                temb: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        embedded_timestep = self.linear_2(self.linear_1(self.activation(embedded_timestep)))
        if temb is not None:
            embedded_timestep = embedded_timestep + temb
        shift, scale, gate = embedded_timestep.chunk(3, dim=-1)

        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            hidden_states = self.norm(hidden_states)
        if embedded_timestep.ndim == 2:
            shift, scale, gate = (x.unsqueeze(1) for x in (shift, scale, gate))
        return hidden_states * (1 + scale) + shift, gate


class _CosmosAttention(nn.Module):
    """Projections, QK norm and torch SDPA shared by the self- and cross-attention layers."""

    def __init__(self, dim: int, context_dim: int, num_heads: int, qk_norm: bool, eps: float) -> None:
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qk_norm = qk_norm
        self.eps = eps

        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(context_dim, dim, bias=False)
        self.to_v = nn.Linear(context_dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(0.0)

        self.norm_q = RMSNorm(self.head_dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = RMSNorm(self.head_dim, eps=eps) if qk_norm else nn.Identity()

    def _attend(self,
                hidden_states: torch.Tensor,
                context: torch.Tensor,
                attention_mask: torch.Tensor | None,
                image_rotary_emb: torch.Tensor | None = None) -> torch.Tensor:
        # (B, S, D) -> (B, H, S, D_h)
        query = self.to_q(hidden_states).unflatten(2, (self.num_heads, -1)).transpose(1, 2)
        key = self.to_k(context).unflatten(2, (self.num_heads, -1)).transpose(1, 2)
        value = self.to_v(context).unflatten(2, (self.num_heads, -1)).transpose(1, 2)
        query, key = self.norm_q(query), self.norm_k(key)

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, use_real=True, use_real_unbind_dim=-2)
            key = apply_rotary_emb(key, image_rotary_emb, use_real=True, use_real_unbind_dim=-2)

        # Query and key/value have the same number of heads, so this GQA repeat is an identity. It is kept because
        # torch.compile lowers the attention below differently without it, which changes the compiled output.
        key = key.repeat_interleave(1, dim=3)
        value = value.repeat_interleave(1, dim=3)

        attn_output = nn.functional.scaled_dot_product_attention(query,
                                                                 key,
                                                                 value,
                                                                 attn_mask=attention_mask,
                                                                 dropout_p=0.0,
                                                                 is_causal=False)
        return self.dropout(self.to_out(attn_output.transpose(1, 2).flatten(2, 3).type_as(query)))


class CosmosSelfAttention(_CosmosAttention):

    def __init__(self, dim: int, num_heads: int, qk_norm=True, eps=1e-6, prefix: str = "") -> None:
        super().__init__(dim, dim, num_heads, qk_norm, eps)

    def forward(self,
                hidden_states: torch.Tensor,
                encoder_hidden_states: torch.Tensor | None = None,
                attention_mask: torch.Tensor | None = None,
                image_rotary_emb: torch.Tensor | None = None) -> torch.Tensor:
        context = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        return self._attend(hidden_states, context, attention_mask, image_rotary_emb)


class CosmosCrossAttention(_CosmosAttention):

    def __init__(self,
                 dim: int,
                 cross_attention_dim: int,
                 num_heads: int,
                 qk_norm=True,
                 eps=1e-6,
                 prefix: str = "") -> None:
        super().__init__(dim, cross_attention_dim, num_heads, qk_norm, eps)
        self.cross_attention_dim = cross_attention_dim

    def forward(self,
                hidden_states: torch.Tensor,
                encoder_hidden_states: torch.Tensor,
                attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self._attend(hidden_states, encoder_hidden_states, attention_mask)


class CosmosTransformerBlock(nn.Module):

    def __init__(
        self,
        num_attention_heads: int,
        attention_head_dim: int,
        cross_attention_dim: int,
        mlp_ratio: float = 4.0,
        adaln_lora_dim: int = 256,
        qk_norm: str = "rms_norm",
        out_bias: bool = False,
        prefix: str = "",
    ) -> None:
        super().__init__()
        hidden_size = num_attention_heads * attention_head_dim
        use_qk_norm = qk_norm == "rms_norm"

        self.norm1 = CosmosAdaLayerNormZero(hidden_size, adaln_lora_dim)
        self.attn1 = CosmosSelfAttention(hidden_size, num_attention_heads, use_qk_norm, 1e-5, f"{prefix}.attn1")
        self.norm2 = CosmosAdaLayerNormZero(hidden_size, adaln_lora_dim)
        self.attn2 = CosmosCrossAttention(hidden_size, cross_attention_dim, num_attention_heads, use_qk_norm, 1e-5,
                                          f"{prefix}.attn2")
        self.norm3 = CosmosAdaLayerNormZero(hidden_size, adaln_lora_dim)
        self.ff = MLP(hidden_size, int(hidden_size * mlp_ratio), act_type="gelu", bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        embedded_timestep: torch.Tensor,
        temb: torch.Tensor | None = None,
        image_rotary_emb: torch.Tensor | None = None,
        extra_pos_emb: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if extra_pos_emb is not None:
            hidden_states = hidden_states + extra_pos_emb

        norm_hidden_states, gate = self.norm1(hidden_states, embedded_timestep, temb)
        hidden_states = hidden_states + gate * self.attn1(norm_hidden_states, image_rotary_emb=image_rotary_emb)

        norm_hidden_states, gate = self.norm2(hidden_states, embedded_timestep, temb)
        hidden_states = hidden_states + gate * self.attn2(
            norm_hidden_states, encoder_hidden_states=encoder_hidden_states, attention_mask=attention_mask)

        norm_hidden_states, gate = self.norm3(hidden_states, embedded_timestep, temb)
        return hidden_states + gate * self.ff(norm_hidden_states)


class _NTKRotaryPosEmbed(nn.Module):
    """3D RoPE with NTK-aware extrapolation. Subclasses set `max_size`, in patches."""

    max_size: list[int]

    def __init__(self, hidden_size: int, base_fps: int, rope_scale: tuple[float, float, float]) -> None:
        super().__init__()
        self.base_fps = base_fps
        self.dim_h = hidden_size // 6 * 2
        self.dim_w = hidden_size // 6 * 2
        self.dim_t = hidden_size - self.dim_h - self.dim_w

        self.h_ntk_factor = rope_scale[1]**(self.dim_h / (self.dim_h - 2))
        self.w_ntk_factor = rope_scale[2]**(self.dim_w / (self.dim_w - 2))
        self.t_ntk_factor = rope_scale[0]**(self.dim_t / (self.dim_t - 2))

    def _rope(self, T: int, H: int, W: int, device: torch.device, fps: int | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cos, sin), each (T*H*W, D). `fps=None` leaves the frame positions unscaled."""
        seq = torch.arange(max(self.max_size), device=device, dtype=torch.float32)

        def angles(positions: torch.Tensor, dim: int, ntk_factor: float) -> torch.Tensor:
            dim_range = torch.arange(0, dim, 2, device=device, dtype=torch.float32)[:(dim // 2)] / dim
            return torch.outer(positions, 1.0 / ((10000.0 * ntk_factor)**dim_range))

        frames = seq[:T] if fps is None else seq[:T] / fps * self.base_fps
        emb_t = angles(frames, self.dim_t, self.t_ntk_factor)[:, None, None, :].repeat(1, H, W, 1)
        emb_h = angles(seq[:H], self.dim_h, self.h_ntk_factor)[None, :, None, :].repeat(T, 1, W, 1)
        emb_w = angles(seq[:W], self.dim_w, self.w_ntk_factor)[None, None, :, :].repeat(T, H, 1, 1)
        # [t, h, w, t, h, w] so that the two halves pair up as sin/cos
        freqs = torch.cat([emb_t, emb_h, emb_w] * 2, dim=-1).flatten(0, 2).float()
        return torch.cos(freqs), torch.sin(freqs)


class CosmosRotaryPosEmbed(_NTKRotaryPosEmbed):

    def __init__(
            self,
            hidden_size: int,
            max_size: tuple[int, int, int] = (128, 240, 240),
            patch_size: tuple[int, int, int] = (1, 2, 2),
            base_fps: int = 24,
            rope_scale: tuple[float, float, float] = (2.0, 1.0, 1.0),
    ) -> None:
        super().__init__(hidden_size, base_fps, rope_scale)
        self.max_size = [size // patch for size, patch in zip(max_size, patch_size, strict=False)]
        self.patch_size = patch_size

    def forward(self, hidden_states: torch.Tensor, fps: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        # The `fps` argument is ignored: this model always uses 16.
        grid = [size // patch for size, patch in zip(hidden_states.shape[2:], self.patch_size, strict=True)]
        return self._rope(*grid, hidden_states.device, 16)


class _LearnablePosEmbed(nn.Module):
    """Sum of learnable per-axis embeddings, normalized per token. `max_size` is in patches."""

    def __init__(self, hidden_size: int, max_size: list[int], patch_size: tuple[int, int, int], eps: float) -> None:
        super().__init__()
        self.max_size = max_size
        self.patch_size = patch_size
        self.eps = eps

        self.pos_emb_t = nn.Parameter(torch.zeros(self.max_size[0], hidden_size))
        self.pos_emb_h = nn.Parameter(torch.zeros(self.max_size[1], hidden_size))
        self.pos_emb_w = nn.Parameter(torch.zeros(self.max_size[2], hidden_size))

    def _embed(self, B: int, T: int, H: int, W: int) -> torch.Tensor:
        """Return the normalized embedding, (B, T, H, W, D)."""
        emb_t = self.pos_emb_t[:T][None, :, None, None, :].repeat(B, 1, H, W, 1)
        emb_h = self.pos_emb_h[:H][None, None, :, None, :].repeat(B, T, 1, W, 1)
        emb_w = self.pos_emb_w[:W][None, None, None, :, :].repeat(B, T, H, 1, 1)
        emb = emb_t + emb_h + emb_w
        norm = torch.linalg.vector_norm(emb, dim=-1, keepdim=True, dtype=torch.float32)
        norm = torch.add(self.eps, norm, alpha=np.sqrt(norm.numel() / emb.numel()))
        return emb / norm


class CosmosLearnablePositionalEmbed(_LearnablePosEmbed):

    def __init__(
        self,
        hidden_size: int,
        max_size: tuple[int, int, int],
        patch_size: tuple[int, int, int],
        eps: float = 1e-6,
    ) -> None:
        max_patches = [size // patch for size, patch in zip(max_size, patch_size, strict=False)]
        super().__init__(hidden_size, max_patches, patch_size, eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        grid = [size // patch for size, patch in zip(hidden_states.shape[2:], self.patch_size, strict=True)]
        return self._embed(hidden_states.shape[0], *grid).flatten(1, 3).type_as(hidden_states)


class CosmosTransformer3DModel(BaseDiT):
    _fsdp_shard_conditions = CosmosVideoConfig()._fsdp_shard_conditions
    _compile_conditions = CosmosVideoConfig()._compile_conditions
    param_names_mapping = CosmosVideoConfig().param_names_mapping
    lora_param_names_mapping = CosmosVideoConfig().lora_param_names_mapping

    def __init__(self, config: CosmosVideoConfig, hf_config: dict[str, Any]) -> None:
        super().__init__(config=config, hf_config=hf_config)

        inner_dim = config.num_attention_heads * config.attention_head_dim
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.in_channels = config.in_channels
        self.out_channels = config.out_channels
        self.num_channels_latents = config.num_channels_latents
        self.patch_size = config.patch_size
        self.max_size = config.max_size
        self.rope_scale = config.rope_scale
        self.concat_padding_mask = config.concat_padding_mask
        self.extra_pos_embed_type = config.extra_pos_embed_type

        # config.in_channels already includes the condition_mask channel
        # (HF config: in_channels=17 = 16 latent + 1 condition_mask).
        # Only add +1 for the padding_mask when concat_padding_mask=True.
        patch_embed_in_channels = config.in_channels + (1 if config.concat_padding_mask else 0)
        self.patch_embed = CosmosPatchEmbed(patch_embed_in_channels, inner_dim, config.patch_size, bias=False)

        self.rope = CosmosRotaryPosEmbed(hidden_size=config.attention_head_dim,
                                         max_size=config.max_size,
                                         patch_size=config.patch_size,
                                         rope_scale=config.rope_scale)
        self.learnable_pos_embed = None
        if config.extra_pos_embed_type == "learnable":
            self.learnable_pos_embed = CosmosLearnablePositionalEmbed(inner_dim, config.max_size, config.patch_size)

        self.time_embed = CosmosEmbedding(inner_dim, inner_dim)
        self.transformer_blocks = nn.ModuleList([
            CosmosTransformerBlock(
                num_attention_heads=config.num_attention_heads,
                attention_head_dim=config.attention_head_dim,
                cross_attention_dim=config.text_embed_dim,
                mlp_ratio=config.mlp_ratio,
                adaln_lora_dim=config.adaln_lora_dim,
                qk_norm=config.qk_norm,
                out_bias=False,
                prefix=f"{config.prefix}.transformer_blocks.{i}",
            ) for i in range(config.num_layers)
        ])
        self.norm_out = CosmosAdaLayerNorm(inner_dim, config.adaln_lora_dim)
        self.proj_out = nn.Linear(inner_dim, config.out_channels * math.prod(config.patch_size), bias=False)

        self.gradient_checkpointing = False
        self.__post_init__()

    def forward(self,
                hidden_states: torch.Tensor,
                timestep: torch.Tensor,
                encoder_hidden_states: torch.Tensor | list[torch.Tensor],
                attention_mask: torch.Tensor | None = None,
                fps: int | None = None,
                condition_mask: torch.Tensor | None = None,
                padding_mask: torch.Tensor | None = None,
                **kwargs) -> torch.Tensor:
        if not isinstance(encoder_hidden_states, torch.Tensor):
            encoder_hidden_states = encoder_hidden_states[0]

        batch_size, _, num_frames, height, width = hidden_states.shape

        # Defensive dtype alignment: the Cosmos checkpoint is bf16 but
        # FSDP-wrapped training copies may report fp32 via
        # `next(parameters()).dtype`, which disables autocast in the
        # shared denoising stage and feeds fp32 tensors into bf16
        # weights. Cast every external input to the patch_embed weight
        # dtype so the model forward is robust regardless of caller.
        target_dtype = self.patch_embed.proj.weight.dtype
        hidden_states = hidden_states.to(target_dtype)
        encoder_hidden_states = encoder_hidden_states.to(target_dtype)
        if condition_mask is not None:
            hidden_states = torch.cat([hidden_states, condition_mask.to(target_dtype)], dim=1)

        if self.concat_padding_mask:
            from torchvision import transforms
            if padding_mask is not None:
                padding_mask = padding_mask.to(target_dtype)
            padding_mask = transforms.functional.resize(padding_mask,
                                                        list(hidden_states.shape[-2:]),
                                                        interpolation=transforms.InterpolationMode.NEAREST)
            # torchvision.resize may upcast bf16/fp16 → fp32; restore
            # hidden_states' dtype so the subsequent cat doesn't promote
            # everything and break patch_embed (bf16 weights).
            padding_mask = padding_mask.to(hidden_states.dtype)
            hidden_states = torch.cat(
                [hidden_states, padding_mask.unsqueeze(2).repeat(batch_size, 1, num_frames, 1, 1)], dim=1)

        if attention_mask is not None:
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)  # [B, 1, 1, S]

        # Both positional embeddings read the pre-patch (B, C, T, H, W) shape.
        image_rotary_emb = self.rope(hidden_states, fps=fps)
        extra_pos_emb = self.learnable_pos_embed(hidden_states) if self.extra_pos_embed_type == "learnable" else None

        p_t, p_h, p_w = self.patch_size
        grid = (num_frames // p_t, height // p_h, width // p_w)
        hidden_states = self.patch_embed(hidden_states).flatten(1, 3)  # [B, THW, C]

        if timestep.ndim == 1:
            temb, embedded_timestep = self.time_embed(hidden_states, timestep)
        elif timestep.ndim == 5:
            assert timestep.shape == (batch_size, 1, num_frames, 1,
                                      1), (f"Expected timestep to have shape [B, 1, T, 1, 1], but got {timestep.shape}")
            # [BT, C] -> [B, T, 1, 1, C] -> [B, THW, C]. We can do this because num_frames == grid[0], as p_t is 1.
            temb, embedded_timestep = (x.view(batch_size, grid[0], 1, 1, -1).expand(-1, -1, *grid[1:],
                                                                                    -1).flatten(1, 3)
                                       for x in self.time_embed(hidden_states, timestep.flatten()))
        else:
            raise ValueError(f"Unsupported timestep shape: {timestep.shape}")

        block_kwargs = {
            "encoder_hidden_states": encoder_hidden_states,
            "embedded_timestep": embedded_timestep,
            "temb": temb,
            "image_rotary_emb": image_rotary_emb,
            "extra_pos_emb": extra_pos_emb,
            "attention_mask": attention_mask,
        }
        for block in self.transformer_blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                hidden_states = self._gradient_checkpointing_func(block, hidden_states, *block_kwargs.values())
            else:
                hidden_states = block(hidden_states=hidden_states, **block_kwargs)

        hidden_states = self.proj_out(self.norm_out(hidden_states, embedded_timestep, temb))
        hidden_states = hidden_states.unflatten(2, (p_h, p_w, p_t, -1)).unflatten(1, grid)
        # NOTE: The permutation order here is not the inverse operation of what happens when patching as usually expected.
        # It might be a source of confusion to the reader, but this is correct
        hidden_states = hidden_states.permute(0, 7, 1, 6, 2, 4, 3, 5)
        hidden_states = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

        # Return as tuple for compatibility with callers that
        # do `transformer(..., return_dict=False)[0]` (diffusers
        # convention used by CosmosDenoisingStage).
        if not kwargs.get("return_dict", True):
            return (hidden_states, )
        return hidden_states


# Entry point for model registry
EntryClass = CosmosTransformer3DModel
