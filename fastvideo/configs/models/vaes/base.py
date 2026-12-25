# SPDX-License-Identifier: Apache-2.0
import argparse
import dataclasses
from dataclasses import dataclass, field
from typing import Any

import torch

from fastvideo.configs.models.base import ArchConfig, ModelConfig
from fastvideo.utils import StoreBoolean


@dataclass
class VAEArchConfig(ArchConfig):
    scaling_factor: float | torch.Tensor = 0
    temporal_compression_ratio: int = 4
    spatial_compression_ratio: int = 8


@dataclass
class VAEConfig(ModelConfig):
    arch_config: VAEArchConfig = field(default_factory=VAEArchConfig)

    # FastVideoVAE-specific parameters
    load_encoder: bool = True
    load_decoder: bool = True

    tile_sample_min_height: int = 256
    tile_sample_min_width: int = 256
    tile_sample_min_num_frames: int = 16
    tile_sample_stride_height: int = 192
    tile_sample_stride_width: int = 192
    tile_sample_stride_num_frames: int = 12
    blend_num_frames: int = 0

    use_tiling: bool = True
    use_temporal_tiling: bool = True
    use_parallel_tiling: bool = True
    # When True, latent preparation skips the schedule shift on frames
    # whose temporal index is below the model's first-frame conditioning
    # threshold. LTX-2 reads this in the latent prep stage.
    use_temporal_scaling_frames: bool = True

    def __post_init__(self):
        self.blend_num_frames = self.tile_sample_min_num_frames - self.tile_sample_stride_num_frames

    @staticmethod
    def add_cli_args(parser: Any, prefix: str = "vae-config") -> Any:
        """Add CLI arguments for VAEConfig fields"""
        for name, help_text in (
            ("load_encoder", "Whether to load the VAE encoder"),
            ("load_decoder", "Whether to load the VAE decoder"),
            ("tile_sample_min_height", "Minimum height for VAE tile sampling"),
            ("tile_sample_min_width", "Minimum width for VAE tile sampling"),
            ("tile_sample_min_num_frames", "Minimum number of frames for VAE tile sampling"),
            ("tile_sample_stride_height", "Stride height for VAE tile sampling"),
            ("tile_sample_stride_width", "Stride width for VAE tile sampling"),
            ("tile_sample_stride_num_frames", "Stride number of frames for VAE tile sampling"),
            ("blend_num_frames", "Number of frames to blend for VAE tile sampling"),
            ("use_tiling", "Whether to use tiling for VAE"),
            ("use_temporal_tiling", "Whether to use temporal tiling for VAE"),
            ("use_parallel_tiling", "Whether to use parallel tiling for VAE"),
        ):
            default = getattr(VAEConfig, name)
            kind = {"action": StoreBoolean} if isinstance(default, bool) else {"type": int}
            parser.add_argument(f"--{prefix}.{name.replace('_', '-')}",
                                dest=f"{prefix.replace('-', '_')}.{name}",
                                default=default,
                                help=help_text,
                                **kind)
        return parser

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace) -> "VAEConfig":
        values = {attr.name: getattr(args, attr.name, None) for attr in dataclasses.fields(cls)}
        return cls(**{name: value for name, value in values.items() if value is not None})
