# SPDX-License-Identifier: Apache-2.0
"""
GEN3C is a video-conditioned diffusion model that uses a 3D cache for camera control.

Key Features:
- Extends Cosmos 2.5 architecture with video conditioning inputs
- condition_video_input_mask: Binary mask indicating conditioning frames
- condition_video_pose: VAE-encoded 3D cache buffers (rendered warped images/masks)
- Augment sigma embedding for conditioning noise augmentation
- 3D RoPE with learnable per-axis positional embeddings

Reference: https://arxiv.org/abs/2503.03751
"""

from typing import Any

import torch
import torch.nn as nn

from fastvideo.configs.models.dits.gen3c import Gen3CVideoConfig
from fastvideo.distributed.communication_op import (
    sequence_model_parallel_all_gather_with_unpad,
    sequence_model_parallel_shard,
)
from fastvideo.distributed.parallel_state import get_sp_world_size
from fastvideo.layers.layernorm import RMSNorm
from fastvideo.layers.linear import ReplicatedLinear
from fastvideo.layers.mlp import MLP
from fastvideo.layers.visual_embedding import Timesteps
from fastvideo.models.dits.base import BaseDiT
from fastvideo.models.dits.cosmos import _patchify
from fastvideo.models.dits.cosmos2_5 import (
    Cosmos25AdaLayerNormZero,
    Cosmos25CrossAttention,
    Cosmos25LearnablePositionalEmbed,
    Cosmos25RotaryPosEmbed,
    Cosmos25SelfAttention,
    _concat_padding_mask,
    _unpatchify,
)
from fastvideo.platforms import AttentionBackendEnum


def _run_linear_stack(layers: nn.ModuleList, x: torch.Tensor) -> torch.Tensor:
    """Run ModuleList stack and unwrap ReplicatedLinear outputs."""
    for layer in layers:
        x = layer(x)
        if isinstance(x, tuple):
            x = x[0]
    return x


def _adaln_modulation(hidden_size: int, adaln_lora_dim: int, use_adaln_lora: bool, num_chunks: int) -> nn.ModuleList:
    if use_adaln_lora:
        return nn.ModuleList([
            nn.SiLU(),
            ReplicatedLinear(hidden_size, adaln_lora_dim, bias=False),
            ReplicatedLinear(adaln_lora_dim, num_chunks * hidden_size, bias=False),
        ])
    return nn.ModuleList([nn.SiLU(), ReplicatedLinear(hidden_size, num_chunks * hidden_size, bias=False)])


class Gen3CPatchEmbed(nn.Module):
    """
    GEN3C patch embedding - converts video (B, C, T, H, W) to patches (B, T', H', W', D).
    Uses linear projection after rearranging patches.

    Input channels include:
    - VAE latent (16 channels)
    - condition_video_input_mask (1 channel)
    - condition_video_pose (frame_buffer_max * 32 channels)
    - padding_mask (1 channel, if concat_padding_mask=True)
    """

    def __init__(self, in_channels: int, out_channels: int, patch_size: tuple[int, int, int]) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.dim = in_channels * patch_size[0] * patch_size[1] * patch_size[2]
        self.proj = ReplicatedLinear(self.dim, out_channels, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.proj(_patchify(hidden_states, self.patch_size))[0]


class Gen3CTimestepEmbedding(nn.Module):
    """
    GEN3C timestep embedding with AdaLN-LoRA support.
    Generates both standard embedding and AdaLN-LoRA parameters.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        use_adaln_lora: bool = True,
        adaln_lora_dim: int = 256,
    ) -> None:
        super().__init__()
        self.use_adaln_lora = use_adaln_lora
        self.linear_1 = ReplicatedLinear(in_features, out_features, bias=False)
        self.activation = nn.SiLU()
        self.linear_2 = ReplicatedLinear(out_features, (3 if use_adaln_lora else 1) * out_features, bias=False)

    def forward(self, sample: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Returns:
            emb: Standard embedding (B, D) - the original sinusoidal input
            adaln_lora: AdaLN-LoRA parameters (B, 3D) or None

        Note: When use_adaln_lora=True, the standard embedding is the INPUT
        (sinusoidal timestep embedding), not the processed output. The processed
        output (linear_2) is used exclusively for AdaLN-LoRA parameters.
        This matches the official GEN3C implementation.
        """
        emb, _ = self.linear_2(self.activation(self.linear_1(sample)[0]))
        return (sample, emb) if self.use_adaln_lora else (emb, None)


class Gen3CEmbedding(nn.Module):
    """
    GEN3C timestep conditioning embedding.
    Generates sinusoidal embeddings and processes them through MLP.
    """

    def __init__(
        self,
        embedding_dim: int,
        condition_dim: int,
        use_adaln_lora: bool = True,
        adaln_lora_dim: int = 256,
    ) -> None:
        super().__init__()
        self.time_proj = Timesteps(embedding_dim, flip_sin_to_cos=True, downscale_freq_shift=0.0)
        self.t_embedder = Gen3CTimestepEmbedding(embedding_dim, condition_dim, use_adaln_lora, adaln_lora_dim)

    def forward(self, timestep: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Embed (B,) timesteps into a (B, D) embedding and the (B, 3D) AdaLN-LoRA parameters or None."""
        return self.t_embedder(self.time_proj(timestep.flatten()).to(dtype))


class Gen3CAdaLayerNormZero(Cosmos25AdaLayerNormZero):
    """LayerNorm modulated by pre-computed shift/scale parameters."""


class Gen3CSelfAttention(Cosmos25SelfAttention):
    """
    GEN3C self-attention with QK normalization and RoPE.
    """


class Gen3CCrossAttention(Cosmos25CrossAttention):
    """
    GEN3C cross-attention for text conditioning.
    """


class Gen3CTransformerBlock(nn.Module):
    """
    GEN3C transformer block with self-attention, cross-attention, and MLP.
    Uses AdaLN-LoRA for conditioning.
    """

    def __init__(
        self,
        num_attention_heads: int,
        attention_head_dim: int,
        cross_attention_dim: int,
        mlp_ratio: float = 4.0,
        adaln_lora_dim: int = 256,
        use_adaln_lora: bool = True,
        qk_norm: bool = True,
        supported_attention_backends: tuple[AttentionBackendEnum, ...] | None = None,
    ) -> None:
        super().__init__()
        hidden_size = num_attention_heads * attention_head_dim
        self.use_adaln_lora = use_adaln_lora

        self.norm1 = Gen3CAdaLayerNormZero(hidden_size)
        self.norm2 = Gen3CAdaLayerNormZero(hidden_size)
        self.norm3 = Gen3CAdaLayerNormZero(hidden_size)

        self.attn1 = Gen3CSelfAttention(
            dim=hidden_size,
            num_heads=num_attention_heads,
            qk_norm=qk_norm,
            supported_attention_backends=supported_attention_backends,
        )
        self.attn2 = Gen3CCrossAttention(
            dim=hidden_size,
            cross_attention_dim=cross_attention_dim,
            num_heads=num_attention_heads,
            qk_norm=qk_norm,
            supported_attention_backends=supported_attention_backends,
        )
        self.mlp = MLP(hidden_size, int(hidden_size * mlp_ratio), act_type="gelu", bias=False)

        self.adaln_modulation_self_attn = _adaln_modulation(hidden_size, adaln_lora_dim, use_adaln_lora, 3)
        self.adaln_modulation_cross_attn = _adaln_modulation(hidden_size, adaln_lora_dim, use_adaln_lora, 3)
        self.adaln_modulation_mlp = _adaln_modulation(hidden_size, adaln_lora_dim, use_adaln_lora, 3)

    def _modulation(self, layers: nn.ModuleList, affine_emb: torch.Tensor, adaln_lora: torch.Tensor | None,
                    hidden_states: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return shift, scale and gate as (B, 1, D), to broadcast over the sequence."""
        modulation = _run_linear_stack(layers, affine_emb)
        if self.use_adaln_lora and adaln_lora is not None:
            modulation = modulation + adaln_lora
        return tuple(x.unsqueeze(1).type_as(hidden_states) for x in modulation.chunk(3, dim=-1))

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        affine_emb: torch.Tensor,
        adaln_lora: torch.Tensor | None = None,
        rope_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        extra_pos_emb: torch.Tensor | None = None,
        original_seq_len: int | None = None,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: (B, S, D) where S = T*H*W (sequence may be sharded with SP)
            encoder_hidden_states: (B, N, D_text)
            affine_emb: (B, D) affine embedding
            adaln_lora: (B, 3D) AdaLN-LoRA parameters
            rope_emb: Tuple of (cos, sin) for RoPE
            extra_pos_emb: Optional learnable positional embeddings (B, S, D)
            original_seq_len: Original (unpadded) full sequence length
        """
        if extra_pos_emb is not None:
            hidden_states = hidden_states + extra_pos_emb

        shift_self_attn, scale_self_attn, gate_self_attn = self._modulation(self.adaln_modulation_self_attn, affine_emb,
                                                                            adaln_lora, hidden_states)
        shift_cross_attn, scale_cross_attn, gate_cross_attn = self._modulation(self.adaln_modulation_cross_attn,
                                                                               affine_emb, adaln_lora, hidden_states)
        shift_mlp, scale_mlp, gate_mlp = self._modulation(self.adaln_modulation_mlp, affine_emb, adaln_lora,
                                                          hidden_states)

        attn_output = self.attn1(
            self.norm1(hidden_states, shift_self_attn, scale_self_attn),
            rope_emb=rope_emb,
            original_seq_len=original_seq_len,
        )
        hidden_states = hidden_states + gate_self_attn * attn_output

        attn_output = self.attn2(
            self.norm2(hidden_states, shift_cross_attn, scale_cross_attn),
            encoder_hidden_states=encoder_hidden_states,
        )
        hidden_states = hidden_states + gate_cross_attn * attn_output

        return hidden_states + gate_mlp * self.mlp(self.norm3(hidden_states, shift_mlp, scale_mlp))


class Gen3CRotaryPosEmbed(Cosmos25RotaryPosEmbed):
    """
    GEN3C 3D Rotary Position Embedding with NTK-aware extrapolation.
    """


class Gen3CLearnablePositionalEmbed(Cosmos25LearnablePositionalEmbed):
    """
    GEN3C learnable absolute positional embeddings.
    """


class Gen3CFinalLayer(nn.Module):
    """
    GEN3C final layer with AdaLN modulation and output projection.
    """

    def __init__(
        self,
        hidden_size: int,
        out_channels: int,
        patch_size: tuple[int, int, int],
        adaln_lora_dim: int = 256,
        use_adaln_lora: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.use_adaln_lora = use_adaln_lora
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.adaln_modulation = _adaln_modulation(hidden_size, adaln_lora_dim, use_adaln_lora, 2)
        output_dim = out_channels * patch_size[0] * patch_size[1] * patch_size[2]
        self.proj_out = ReplicatedLinear(hidden_size, output_dim, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        affine_emb: torch.Tensor,
        adaln_lora: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: (B, T, H, W, D), or (B, S, D) when sequence-parallel path is active
            affine_emb: (B, D)
            adaln_lora: (B, 3D) or None
        """
        modulation = _run_linear_stack(self.adaln_modulation, affine_emb)
        if self.use_adaln_lora and adaln_lora is not None:
            modulation = modulation + adaln_lora[..., :2 * self.hidden_size]
        shift, scale = modulation.chunk(2, dim=-1)

        # Broadcast over all non-channel dimensions
        mod_shape = [hidden_states.shape[0]] + [1] * (hidden_states.dim() - 2) + [self.hidden_size]
        hidden_states = self.norm(hidden_states) * (1 + scale.view(*mod_shape)) + shift.view(*mod_shape)
        return self.proj_out(hidden_states)[0]


class Gen3CTransformer3DModel(BaseDiT):
    """
    GEN3C DiT - Video-conditioned diffusion transformer with 3D cache support.

    Key features:
    - AdaLN-LoRA conditioning
    - 3D RoPE with NTK-aware extrapolation
    - Learnable positional embeddings
    - QK normalization
    - Video conditioning with 3D cache buffers
    - Augment sigma embedding for conditioning noise augmentation
    """

    _fsdp_shard_conditions = Gen3CVideoConfig()._fsdp_shard_conditions
    _compile_conditions = Gen3CVideoConfig()._compile_conditions
    param_names_mapping = Gen3CVideoConfig().param_names_mapping
    lora_param_names_mapping = Gen3CVideoConfig().lora_param_names_mapping

    def __init__(self, config: Gen3CVideoConfig, hf_config: dict[str, Any]) -> None:
        super().__init__(config=config, hf_config=hf_config)

        inner_dim = config.num_attention_heads * config.attention_head_dim
        self.hidden_size = inner_dim
        self.num_attention_heads = config.num_attention_heads
        self.in_channels = config.in_channels
        self.out_channels = config.out_channels
        self.num_channels_latents = config.num_channels_latents
        self.patch_size = config.patch_size
        self.max_size = config.max_size
        self.rope_scale = config.rope_scale
        self.concat_padding_mask = config.concat_padding_mask
        self.use_adaln_lora = getattr(config, "use_adaln_lora", True)
        self.adaln_lora_dim = getattr(config, "adaln_lora_dim", 256)
        self.extra_pos_embed_type = getattr(config, "extra_pos_embed_type", "learnable")
        self.affine_emb_norm = getattr(config, "affine_emb_norm", True)

        # GEN3C-specific
        self.frame_buffer_max = getattr(config, "frame_buffer_max", 2)
        self.buffer_channels = self.frame_buffer_max * 32  # Each buffer: 16 (frame) + 16 (mask)
        self.add_augment_sigma_embedding = getattr(config, "add_augment_sigma_embedding", True)

        # Input channels: VAE (16) + condition_mask (1) + pose_buffers (64 for 2 buffers) + padding (1)
        patch_embed_in_channels = (config.in_channels + 1 + self.buffer_channels +
                                   (1 if config.concat_padding_mask else 0))
        self.patch_embed = Gen3CPatchEmbed(patch_embed_in_channels, inner_dim, config.patch_size)

        self.rope = Gen3CRotaryPosEmbed(
            hidden_size=config.attention_head_dim,
            max_size=config.max_size,
            patch_size=config.patch_size,
            rope_scale=config.rope_scale,
            enable_fps_modulation=getattr(config, "rope_enable_fps_modulation", True),
        )
        self.learnable_pos_embed = None
        if self.extra_pos_embed_type == "learnable":
            self.learnable_pos_embed = Gen3CLearnablePositionalEmbed(inner_dim, config.max_size, config.patch_size)

        self.time_embed = Gen3CEmbedding(inner_dim, inner_dim, self.use_adaln_lora, self.adaln_lora_dim)
        if self.add_augment_sigma_embedding:
            self.augment_sigma_embed = Gen3CEmbedding(inner_dim, inner_dim, self.use_adaln_lora, self.adaln_lora_dim)
        self.affine_norm = RMSNorm(inner_dim, eps=config.eps) if self.affine_emb_norm else nn.Identity()

        self.transformer_blocks = nn.ModuleList([
            Gen3CTransformerBlock(
                num_attention_heads=config.num_attention_heads,
                attention_head_dim=config.attention_head_dim,
                cross_attention_dim=config.text_embed_dim,
                mlp_ratio=config.mlp_ratio,
                adaln_lora_dim=self.adaln_lora_dim,
                use_adaln_lora=self.use_adaln_lora,
                qk_norm=(config.qk_norm == "rms_norm"),
                supported_attention_backends=config._supported_attention_backends,
            ) for _ in range(config.num_layers)
        ])
        self.final_layer = Gen3CFinalLayer(inner_dim, config.out_channels, config.patch_size, self.adaln_lora_dim,
                                           self.use_adaln_lora)

        self.gradient_checkpointing = False
        self.__post_init__()

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor | list[torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        fps: int | None = None,
        condition_video_input_mask: torch.Tensor | None = None,
        condition_video_pose: torch.Tensor | None = None,
        condition_video_augment_sigma: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: (B, C, T, H, W) latent video (16 channels)
            timestep: (B,) diffusion timesteps
            encoder_hidden_states: (B, N, D_text) text embeddings
            attention_mask: Optional attention mask
            fps: Frames per second
            condition_video_input_mask: (B, 1, T, H, W) conditioning mask for video frames
            condition_video_pose: (B, buffer_channels, T, H, W) VAE-encoded 3D cache buffers
            condition_video_augment_sigma: (B,) sigma for conditioning noise augmentation
            padding_mask: (B, 1, H, W) padding mask
        """
        if not isinstance(encoder_hidden_states, torch.Tensor):
            encoder_hidden_states = encoder_hidden_states[0]

        # Missing conditioning defaults to zeros, a missing padding mask to ones.
        batch_size, _, num_frames, height, width = hidden_states.shape
        if condition_video_input_mask is None:
            condition_video_input_mask = hidden_states.new_zeros(batch_size, 1, num_frames, height, width)
        if condition_video_pose is None:
            condition_video_pose = hidden_states.new_zeros(batch_size, self.buffer_channels, num_frames, height, width)
        hidden_states = torch.cat([hidden_states, condition_video_input_mask, condition_video_pose], dim=1)
        if self.concat_padding_mask:
            if padding_mask is None:
                padding_mask = hidden_states.new_ones(batch_size, 1, height, width)
            hidden_states = _concat_padding_mask(hidden_states, padding_mask)

        hidden_states = self.patch_embed(hidden_states)  # (B, T', H', W', D)
        grid = hidden_states.shape[1:4]
        rope_emb = self.rope(hidden_states, fps=fps)
        extra_pos_emb = None
        if self.learnable_pos_embed is not None:
            extra_pos_emb = self.learnable_pos_embed(hidden_states).flatten(1, 3)
        hidden_states = hidden_states.flatten(1, 3)  # (B, S, D)

        # Sequence parallel sharding with optional padding.
        sp_world_size = get_sp_world_size()
        original_seq_len = hidden_states.shape[1]
        if sp_world_size > 1:
            hidden_states, original_seq_len = sequence_model_parallel_shard(hidden_states, dim=1)
            if extra_pos_emb is not None:
                extra_pos_emb, _ = sequence_model_parallel_shard(extra_pos_emb, dim=1)
            rope_cos, _ = sequence_model_parallel_shard(rope_emb[0], dim=0)
            rope_sin, _ = sequence_model_parallel_shard(rope_emb[1], dim=0)
            rope_emb = (rope_cos, rope_sin)

        affine_emb, adaln_lora = self.time_embed(timestep, hidden_states.dtype)
        if self.add_augment_sigma_embedding:
            if condition_video_augment_sigma is None:
                condition_video_augment_sigma = torch.zeros_like(timestep)
            augment_emb, _ = self.augment_sigma_embed(condition_video_augment_sigma, hidden_states.dtype)
            affine_emb = affine_emb + augment_emb
        affine_emb = self.affine_norm(affine_emb)

        block_kwargs = {
            "encoder_hidden_states": encoder_hidden_states,
            "affine_emb": affine_emb,
            "adaln_lora": adaln_lora,
            "rope_emb": rope_emb,
            "extra_pos_emb": extra_pos_emb,
            "original_seq_len": original_seq_len,
        }
        for block in self.transformer_blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                hidden_states = self._gradient_checkpointing_func(block, hidden_states, *block_kwargs.values())
            else:
                hidden_states = block(hidden_states=hidden_states, **block_kwargs)

        hidden_states = self.final_layer(hidden_states, affine_emb, adaln_lora)
        if sp_world_size > 1:
            hidden_states = sequence_model_parallel_all_gather_with_unpad(hidden_states, original_seq_len, dim=1)
        return _unpatchify(hidden_states.unflatten(1, grid), self.patch_size, self.out_channels)
