# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3-Image VAE configuration.

The encoder is the video causal 3D CNN. The decoder is a 2D ViT, so the
rotary-width check is divisible by 4 (two spatial axes) rather than 6.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from fastvideo.configs.models.vaes.base import VAEConfig
from fastvideo.configs.models.vaes.minimax_h3_video import MiniMaxH3VideoVAEArchConfig


@dataclass
class MiniMaxH3ImageVAEArchConfig(MiniMaxH3VideoVAEArchConfig):
    """Image VAE: video encoder geometry plus the 24-layer 2D decoder."""

    _class_name: str = "AutoencoderKLMiniMaxH3Image"
    decoder_num_layers: int = 24
    decoder_num_attention_heads: int = 16
    decoder_rope_dim_ratio: float = 0.5
    # Populated by the VAE loader from vae_diffusers/config.json before model construction.
    latents_mean: tuple[float, ...] = ()
    latents_std: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        num_blocks = len(self.block_out_channels)
        if len(self.spatial_downsample_factors) != num_blocks:
            raise ValueError("`spatial_downsample_factors` must have one entry per encoder block.")
        if len(self.temporal_downsample_factors) != num_blocks:
            raise ValueError("`temporal_downsample_factors` must have one entry per encoder block.")
        if self.latents_mean or self.latents_std:
            if len(self.latents_mean) != self.latent_channels or len(self.latents_std) != self.latent_channels:
                raise ValueError("`latents_mean` and `latents_std` must have one entry per latent channel.")
            if not all(math.isfinite(value) for value in self.latents_mean):
                raise ValueError("`latents_mean` must contain finite values.")
            if not all(math.isfinite(value) and value > 0 for value in self.latents_std):
                raise ValueError("`latents_std` must contain finite positive values.")
        self.spatial_compression_ratio = math.prod(self.spatial_downsample_factors)
        self.temporal_compression_ratio = math.prod(self.temporal_downsample_factors)
        rotary_dim = int(self.decoder_attention_head_dim * self.decoder_rope_dim_ratio)
        if rotary_dim % 4 != 0:
            raise ValueError("MiniMax-H3-Image decoder rotary dimensions must be divisible by 4.")


@dataclass
class MiniMaxH3ImageVAEConfig(VAEConfig):
    """Runtime controls for the MiniMax-H3-Image VAE. Tiling is on, matching the release."""

    arch_config: MiniMaxH3ImageVAEArchConfig = field(default_factory=MiniMaxH3ImageVAEArchConfig)
    tile_sample_min_height: int = 256
    tile_sample_min_width: int = 256
    tile_sample_min_overlap_height: int = 64
    tile_sample_min_overlap_width: int = 64
    use_tiling: bool = True
