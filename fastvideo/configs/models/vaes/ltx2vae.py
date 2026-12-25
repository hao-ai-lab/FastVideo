# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field

from fastvideo.configs.models.vaes.base import VAEArchConfig, VAEConfig


@dataclass
class LTX2VAEArchConfig(VAEArchConfig):
    _class_name: str = "CausalVideoAutoencoder"
    dims: int = 3
    in_channels: int = 3
    out_channels: int = 3
    latent_channels: int = 128
    z_dim: int = 128
    encoder_blocks: list = field(default_factory=list)
    decoder_blocks: list = field(default_factory=list)
    patch_size: int = 4
    norm_layer: str = "pixel_norm"
    latent_log_var: str = "uniform"
    encoder_spatial_padding_mode: str = "zeros"
    decoder_spatial_padding_mode: str = "reflect"
    causal_decoder: bool = False
    timestep_conditioning: bool = True
    decoder_base_channels: int = 128
    use_quant_conv: bool = False
    scaling_factor: float = 1.0
    normalize_latent_channels: bool = False
    temporal_compression_ratio: int = 8
    spatial_compression_ratio: int = 32


@dataclass
class LTX2VAEConfig(VAEConfig):
    arch_config: VAEArchConfig = field(default_factory=LTX2VAEArchConfig)
    ltx2_spatial_tile_size_in_pixels: int = 512
    ltx2_spatial_tile_overlap_in_pixels: int = 64
    ltx2_temporal_tile_size_in_frames: int = 64
    ltx2_temporal_tile_overlap_in_frames: int = 24
