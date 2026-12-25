# SPDX-License-Identifier: Apache-2.0

from typing import Any

import torch
import torch.nn as nn
from torchvision import transforms

from fastvideo.attention import DistributedAttention, LocalAttention
from fastvideo.configs.models.dits.cosmos2_5 import Cosmos25VideoConfig
from fastvideo.layers.layernorm import RMSNorm
from fastvideo.layers.linear import ReplicatedLinear
from fastvideo.layers.mlp import MLP
from fastvideo.layers.rotary_embedding import apply_rotary_emb
from fastvideo.layers.visual_embedding import Timesteps
from fastvideo.models.dits.base import BaseDiT
from fastvideo.models.dits.cosmos import _LearnablePosEmbed, _NTKRotaryPosEmbed, _patchify
from fastvideo.platforms import AttentionBackendEnum


def _concat_padding_mask(hidden_states: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
    """Append a (B, 1, H, W) mask, resized to the latent size, as one more channel of (B, C, T, H, W)."""
    padding_mask = transforms.functional.resize(
        padding_mask,
        list(hidden_states.shape[-2:]),
        interpolation=transforms.InterpolationMode.NEAREST,
    )
    return torch.cat([hidden_states, padding_mask.unsqueeze(2).repeat(1, 1, hidden_states.shape[2], 1, 1)], dim=1)


def _unpatchify(hidden_states: torch.Tensor, patch_size: tuple[int, int, int], out_channels: int) -> torch.Tensor:
    """(B, T, H, W, pt*ph*pw*C) -> (B, C, T*pt, H*ph, W*pw)."""
    hidden_states = hidden_states.unflatten(-1, (*patch_size, out_channels))
    return hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6).flatten(2, 3).flatten(3, 4).flatten(4, 5)


class Cosmos25PatchEmbed(nn.Module):
    """
    COSMOS 2.5 patch embedding - converts video (B, C, T, H, W) to patches (B, T', H', W', D).
    Uses linear projection after rearranging patches.
    """

    def __init__(self, in_channels: int, out_channels: int, patch_size: tuple[int, int, int]) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.dim = in_channels * patch_size[0] * patch_size[1] * patch_size[2]
        self.proj = nn.Linear(self.dim, out_channels, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Cast to weight dtype to handle fp32/bf16 mismatch between
        # training (fp32) and inference (bf16) contexts
        return self.proj(_patchify(hidden_states, self.patch_size).to(self.proj.weight.dtype))


class Cosmos25TimestepEmbedding(nn.Module):
    """
    COSMOS 2.5 timestep embedding with AdaLN-LoRA support.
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
        self.linear_1 = nn.Linear(in_features, out_features, bias=False)
        self.activation = nn.SiLU()
        self.linear_2 = nn.Linear(out_features, (3 if use_adaln_lora else 1) * out_features, bias=False)

    def forward(self, sample: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Returns:
            emb: Standard embedding (B, T, D). With AdaLN-LoRA this is the input itself.
            adaln_lora: AdaLN-LoRA parameters (B, T, 3D) or None
        """
        emb = self.linear_2(self.activation(self.linear_1(sample)))
        return (sample, emb) if self.use_adaln_lora else (emb, None)


class Cosmos25Embedding(nn.Module):
    """
    COSMOS 2.5 timestep conditioning embedding.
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
        self.t_embedder = Cosmos25TimestepEmbedding(embedding_dim, condition_dim, use_adaln_lora, adaln_lora_dim)
        self.norm = RMSNorm(embedding_dim, eps=1e-6)

    def forward(self, hidden_states: torch.Tensor, timestep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Embed (B, T) timesteps into a normalized (B, T, D) and the (B, T, 3D) AdaLN-LoRA parameters or None."""
        assert timestep.ndim == 2, f"Expected 2D timestep, got {timestep.ndim}D with shape {timestep.shape}"
        # Timesteps expects 1D, so flatten and reshape back
        timesteps_proj = self.time_proj(timestep.flatten()).type_as(hidden_states).reshape(*timestep.shape, -1)
        embedded_timestep, adaln_lora = self.t_embedder(timesteps_proj)
        return self.norm(embedded_timestep), adaln_lora


class Cosmos25AdaLayerNormZero(nn.Module):
    """LayerNorm modulated by pre-computed shift/scale parameters."""

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_features, elementwise_affine=False, eps=1e-6)

    def forward(self, hidden_states: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return self.norm(hidden_states) * (1 + scale) + shift


class _Cosmos25Attention(nn.Module):
    """Projections and QK norm shared by the self- and cross-attention layers. Subclasses set `attn`."""

    def __init__(self, dim: int, context_dim: int, num_heads: int, qk_norm: bool, eps: float) -> None:
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.to_q = ReplicatedLinear(dim, dim, bias=False)
        self.to_k = ReplicatedLinear(context_dim, dim, bias=False)
        self.to_v = ReplicatedLinear(context_dim, dim, bias=False)
        self.to_out = ReplicatedLinear(dim, dim, bias=False)

        self.norm_q = RMSNorm(self.head_dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = RMSNorm(self.head_dim, eps=eps) if qk_norm else nn.Identity()

    def _attention_kwargs(self,
                          supported_attention_backends: tuple[AttentionBackendEnum, ...] | None) -> dict[str, Any]:
        if supported_attention_backends is None:
            supported_attention_backends = (AttentionBackendEnum.FLASH_ATTN, AttentionBackendEnum.TORCH_SDPA)
        return {
            "num_heads": self.num_heads,
            "head_size": self.head_dim,
            "causal": False,
            "supported_attention_backends": supported_attention_backends,
        }

    def _qkv(self, hidden_states: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Project to un-normalized (B, S, H, D_h) query, key and value."""
        heads = (self.num_heads, self.head_dim)
        return (self.to_q(hidden_states)[0].unflatten(-1, heads), self.to_k(context)[0].unflatten(-1, heads),
                self.to_v(context)[0].unflatten(-1, heads))


class Cosmos25SelfAttention(_Cosmos25Attention):
    """
    COSMOS 2.5 self-attention with QK normalization and RoPE.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        qk_norm: bool = True,
        eps: float = 1e-6,
        supported_attention_backends: tuple[AttentionBackendEnum, ...] | None = None,
    ) -> None:
        super().__init__(dim, dim, num_heads, qk_norm, eps)
        # Requires the distributed environment to be initialized
        self.attn = DistributedAttention(**self._attention_kwargs(supported_attention_backends), prefix="self_attn")

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        original_seq_len: int | None = None,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: (B, S, D) where S = T*H*W
            rope_emb: Tuple of (cos, sin) for RoPE
            original_seq_len: Original (unpadded) full sequence length
        """
        query, key, value = self._qkv(hidden_states, hidden_states)
        # apply_rotary_emb needs (B, H, S, D_h)
        query = self.norm_q(query.transpose(1, 2))
        key = self.norm_k(key.transpose(1, 2))
        if rope_emb is not None:
            query = apply_rotary_emb(query, rope_emb, use_real=True, use_real_unbind_dim=-2)
            key = apply_rotary_emb(key, rope_emb, use_real=True, use_real_unbind_dim=-2)

        attn_output, _ = self.attn(query.transpose(1, 2), key.transpose(1, 2), value, original_seq_len=original_seq_len)
        return self.to_out(attn_output.flatten(-2, -1))[0]


class Cosmos25CrossAttention(_Cosmos25Attention):
    """
    COSMOS 2.5 cross-attention for text conditioning.
    """

    def __init__(
        self,
        dim: int,
        cross_attention_dim: int,
        num_heads: int,
        qk_norm: bool = True,
        eps: float = 1e-6,
        supported_attention_backends: tuple[AttentionBackendEnum, ...] | None = None,
    ) -> None:
        super().__init__(dim, cross_attention_dim, num_heads, qk_norm, eps)
        self.cross_attention_dim = cross_attention_dim
        # Use LocalAttention for cross-attention since text embeddings are not sharded
        # in sequence parallelism (replicated across ranks)
        self.attn = LocalAttention(**self._attention_kwargs(supported_attention_backends))

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attend from (B, S, D) to (B, N, D_text). `attention_mask` is ignored."""
        query, key, value = self._qkv(hidden_states, encoder_hidden_states)
        attn_output = self.attn(self.norm_q(query), self.norm_k(key), value)
        return self.to_out(attn_output.flatten(-2, -1))[0]


def _adaln_modulation(hidden_size: int, adaln_lora_dim: int, use_adaln_lora: bool) -> nn.Sequential:
    if use_adaln_lora:
        return nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, adaln_lora_dim, bias=False),
            nn.Linear(adaln_lora_dim, 3 * hidden_size, bias=False),
        )
    return nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 3 * hidden_size, bias=False))


class Cosmos25TransformerBlock(nn.Module):
    """
    COSMOS 2.5 transformer block with self-attention, cross-attention, and MLP.
    Uses AdaLN-LoRA for conditioning.
    Matches the official architecture where modulation parameters are computed once per block.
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

        self.norm1 = Cosmos25AdaLayerNormZero(hidden_size)
        self.norm2 = Cosmos25AdaLayerNormZero(hidden_size)
        self.norm3 = Cosmos25AdaLayerNormZero(hidden_size)

        self.attn1 = Cosmos25SelfAttention(
            dim=hidden_size,
            num_heads=num_attention_heads,
            qk_norm=qk_norm,
            supported_attention_backends=supported_attention_backends,
        )
        self.attn2 = Cosmos25CrossAttention(
            dim=hidden_size,
            cross_attention_dim=cross_attention_dim,
            num_heads=num_attention_heads,
            qk_norm=qk_norm,
            supported_attention_backends=supported_attention_backends,
        )
        self.mlp = MLP(hidden_size, int(hidden_size * mlp_ratio), act_type="gelu", bias=False)

        # These match the official model's adaln_modulation_* layers
        self.adaln_modulation_self_attn = _adaln_modulation(hidden_size, adaln_lora_dim, use_adaln_lora)
        self.adaln_modulation_cross_attn = _adaln_modulation(hidden_size, adaln_lora_dim, use_adaln_lora)
        self.adaln_modulation_mlp = _adaln_modulation(hidden_size, adaln_lora_dim, use_adaln_lora)

    def _modulation(self, layers: nn.Sequential, embedded_timestep: torch.Tensor, adaln_lora: torch.Tensor | None,
                    hidden_states: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return shift, scale and gate as (B, T, 1, 1, D), to broadcast over the patch grid."""
        modulation = layers(embedded_timestep)
        if self.use_adaln_lora and adaln_lora is not None:
            modulation = modulation + adaln_lora
        return tuple(x.unsqueeze(2).unsqueeze(2).type_as(hidden_states) for x in modulation.chunk(3, dim=-1))

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        embedded_timestep: torch.Tensor,
        adaln_lora: torch.Tensor | None = None,
        rope_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        extra_pos_emb: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: (B, T, H, W, D)
            encoder_hidden_states: (B, N, D_text)
            embedded_timestep: (B, T, D)
            adaln_lora: (B, T, 3D) AdaLN-LoRA parameters
            rope_emb: Tuple of (cos, sin) for RoPE
            extra_pos_emb: Optional learnable positional embeddings
        """
        if extra_pos_emb is not None:
            hidden_states = hidden_states + extra_pos_emb
        grid = hidden_states.shape[1:4]

        # Compute ALL modulation parameters once (matches official model)
        shift_self_attn, scale_self_attn, gate_self_attn = self._modulation(self.adaln_modulation_self_attn,
                                                                            embedded_timestep, adaln_lora,
                                                                            hidden_states)
        shift_cross_attn, scale_cross_attn, gate_cross_attn = self._modulation(self.adaln_modulation_cross_attn,
                                                                               embedded_timestep, adaln_lora,
                                                                               hidden_states)
        shift_mlp, scale_mlp, gate_mlp = self._modulation(self.adaln_modulation_mlp, embedded_timestep, adaln_lora,
                                                          hidden_states)

        # Each layer sees the flattened (B, THW, D) sequence
        norm_hidden_states = self.norm1(hidden_states, shift_self_attn, scale_self_attn).flatten(1, 3)
        attn_output = self.attn1(norm_hidden_states, rope_emb=rope_emb)
        hidden_states = hidden_states + gate_self_attn * attn_output.unflatten(1, grid)

        norm_hidden_states = self.norm2(hidden_states, shift_cross_attn, scale_cross_attn).flatten(1, 3)
        attn_output = self.attn2(norm_hidden_states,
                                 encoder_hidden_states=encoder_hidden_states,
                                 attention_mask=attention_mask)
        hidden_states = hidden_states + gate_cross_attn * attn_output.unflatten(1, grid)

        norm_hidden_states = self.norm3(hidden_states, shift_mlp, scale_mlp).flatten(1, 3)
        return hidden_states + gate_mlp * self.mlp(norm_hidden_states).unflatten(1, grid)


class Cosmos25RotaryPosEmbed(_NTKRotaryPosEmbed):
    """
    COSMOS 2.5 3D Rotary Position Embedding with NTK-aware extrapolation.
    """

    def __init__(
            self,
            hidden_size: int,
            max_size: tuple[int, int, int] = (128, 240, 240),
            patch_size: tuple[int, int, int] = (1, 2, 2),
            base_fps: int = 24,
            rope_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
            enable_fps_modulation: bool = True,
    ) -> None:
        super().__init__(hidden_size, base_fps, rope_scale)
        self.max_size = [size // patch for size, patch in zip(max_size, patch_size, strict=True)]
        self.patch_size = patch_size
        self.enable_fps_modulation = enable_fps_modulation

    def forward(self, hidden_states: torch.Tensor, fps: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden_states: (B, T, H, W, D) - patch-embedded features
            fps: Frames per second for temporal scaling

        Returns:
            cos, sin: RoPE embeddings (THW, D)
        """
        _, T, H, W, _ = hidden_states.shape
        return self._rope(T, H, W, hidden_states.device, fps if self.enable_fps_modulation else None)


class Cosmos25LearnablePositionalEmbed(_LearnablePosEmbed):
    """
    COSMOS 2.5 learnable absolute positional embeddings (optional).
    """

    def __init__(
        self,
        hidden_size: int,
        max_size: tuple[int, int, int],
        patch_size: tuple[int, int, int],
        eps: float = 1e-6,
    ) -> None:
        max_patches = [size // patch for size, patch in zip(max_size, patch_size, strict=True)]
        super().__init__(hidden_size, max_patches, patch_size, eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return the embedding for, and in the shape of, a (B, T, H, W, D) input."""
        B, T, H, W, _ = hidden_states.shape
        return self._embed(B, T, H, W).type_as(hidden_states)


class Cosmos25FinalLayer(nn.Module):
    """
    COSMOS 2.5 final layer with AdaLN modulation and output projection.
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
        self.activation = nn.SiLU()
        self.linear_1 = nn.Linear(hidden_size, adaln_lora_dim, bias=False) if use_adaln_lora else nn.Identity()
        self.linear_2 = nn.Linear(adaln_lora_dim if use_adaln_lora else hidden_size, 2 * hidden_size, bias=False)

        output_dim = out_channels * patch_size[0] * patch_size[1] * patch_size[2]
        self.proj_out = nn.Linear(hidden_size, output_dim, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        embedded_timestep: torch.Tensor,
        adaln_lora: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: (B, T, H, W, D)
            embedded_timestep: (B, T, D) or (B, D)
            adaln_lora: (B, T, 3D) or None
        """
        modulation = self.linear_2(self.linear_1(self.activation(embedded_timestep)))
        if self.use_adaln_lora and adaln_lora is not None:
            # Use first 2*hidden_size elements for shift/scale
            modulation = modulation + adaln_lora[..., :2 * self.hidden_size]
        if modulation.ndim == 2:
            modulation = modulation.unsqueeze(1)
        elif modulation.ndim == 3 and hidden_states.ndim == 5:
            modulation = modulation.unsqueeze(2).unsqueeze(2)
        shift, scale = modulation.chunk(2, dim=-1)

        return self.proj_out(self.norm(hidden_states) * (1 + scale) + shift)


class Cosmos25Transformer3DModel(BaseDiT):
    """
    COSMOS 2.5 DiT - MiniTrainDIT architecture adapted for FastVideo.

    Key features:
    - AdaLN-LoRA conditioning
    - 3D RoPE with NTK-aware extrapolation
    - Optional learnable positional embeddings
    - QK normalization
    - Cross-attention projection (optional)
    """

    _fsdp_shard_conditions = Cosmos25VideoConfig()._fsdp_shard_conditions
    _compile_conditions = Cosmos25VideoConfig()._compile_conditions
    param_names_mapping = Cosmos25VideoConfig().param_names_mapping
    lora_param_names_mapping = Cosmos25VideoConfig().lora_param_names_mapping

    def __init__(self, config: Cosmos25VideoConfig, hf_config: dict[str, Any]) -> None:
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
        self.extra_pos_embed_type = getattr(config, "extra_pos_embed_type", None)
        self.use_crossattn_projection = getattr(config, "use_crossattn_projection", False)

        # VAE channels (16) + condition_mask (always 1) + padding_mask (1 if concat_padding_mask)
        patch_embed_in_channels = config.in_channels + 1 + (1 if config.concat_padding_mask else 0)
        self.patch_embed = Cosmos25PatchEmbed(patch_embed_in_channels, inner_dim, config.patch_size)

        self.rope = Cosmos25RotaryPosEmbed(
            hidden_size=config.attention_head_dim,
            max_size=config.max_size,
            patch_size=config.patch_size,
            rope_scale=config.rope_scale,
            enable_fps_modulation=getattr(config, "rope_enable_fps_modulation", True),
        )
        self.learnable_pos_embed = None
        if self.extra_pos_embed_type == "learnable":
            self.learnable_pos_embed = Cosmos25LearnablePositionalEmbed(inner_dim, config.max_size, config.patch_size)

        self.time_embed = Cosmos25Embedding(inner_dim, inner_dim, self.use_adaln_lora, self.adaln_lora_dim)

        if self.use_crossattn_projection:
            crossattn_proj_in_channels = getattr(config, "crossattn_proj_in_channels", config.text_embed_dim)
            self.crossattn_proj = nn.Sequential(
                nn.Linear(crossattn_proj_in_channels, config.text_embed_dim, bias=True),
                nn.GELU(),
            )

        self.transformer_blocks = nn.ModuleList([
            Cosmos25TransformerBlock(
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
        self.final_layer = Cosmos25FinalLayer(inner_dim, config.out_channels, config.patch_size, self.adaln_lora_dim,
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
        condition_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: (B, C, T, H, W) latent video
            timestep: (B,) or (B, T) diffusion timesteps
            encoder_hidden_states: (B, N, D_text) text embeddings
            attention_mask: Optional attention mask
            fps: Frames per second
            condition_mask: (B, 1, T, H, W) conditioning mask
            padding_mask: (B, 1, H, W) padding mask
        """
        if not isinstance(encoder_hidden_states, torch.Tensor):
            encoder_hidden_states = encoder_hidden_states[0]

        if condition_mask is not None:
            hidden_states = torch.cat([hidden_states, condition_mask], dim=1)
        if self.concat_padding_mask and padding_mask is not None:
            hidden_states = _concat_padding_mask(hidden_states, padding_mask)

        hidden_states = self.patch_embed(hidden_states)  # (B, T', H', W', D)
        rope_emb = self.rope(hidden_states, fps=fps)
        extra_pos_emb = None if self.learnable_pos_embed is None else self.learnable_pos_embed(hidden_states)

        # Official model expects timestep in (B, T) format
        if timestep.ndim == 1:
            timestep = timestep.unsqueeze(1)
        elif timestep.ndim != 2:
            raise ValueError(f"Unsupported timestep shape: {timestep.shape}")
        embedded_timestep, adaln_lora = self.time_embed(hidden_states, timestep)

        if self.use_crossattn_projection:
            encoder_hidden_states = self.crossattn_proj(encoder_hidden_states.to(self.crossattn_proj[0].weight.dtype))
        if attention_mask is not None:
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)  # (B, 1, 1, N)

        block_kwargs = {
            "encoder_hidden_states": encoder_hidden_states,
            "embedded_timestep": embedded_timestep,
            "adaln_lora": adaln_lora,
            "rope_emb": rope_emb,
            "extra_pos_emb": extra_pos_emb,
            "attention_mask": attention_mask,
        }
        for block in self.transformer_blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                hidden_states = self._gradient_checkpointing_func(block, hidden_states, *block_kwargs.values())
            else:
                hidden_states = block(hidden_states=hidden_states, **block_kwargs)

        hidden_states = self.final_layer(hidden_states, embedded_timestep, adaln_lora)
        return _unpatchify(hidden_states, self.patch_size, self.out_channels)


# Entry point for model registry
EntryClass = Cosmos25Transformer3DModel
