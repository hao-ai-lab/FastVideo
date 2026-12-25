# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass, field

from fastvideo.configs.models.vaes.base import VAEArchConfig, VAEConfig


@dataclass
class OobleckVAEArchConfig(VAEArchConfig):
    architectures: list[str] = field(default_factory=lambda: ["AutoencoderOobleck"])
    encoder_hidden_size: int = 128
    downsampling_ratios: list[int] = field(default_factory=lambda: [2, 4, 4, 8, 8])
    channel_multiples: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16])
    decoder_channels: int = 128
    decoder_input_channels: int = 64
    audio_channels: int = 2
    sampling_rate: int = 44100


@dataclass
class OobleckVAEConfig(VAEConfig):
    arch_config: VAEArchConfig = field(default_factory=OobleckVAEArchConfig)
    use_tiling: bool = False
    use_temporal_tiling: bool = False
    use_parallel_tiling: bool = False
    pretrained_path: str = "stabilityai/stable-audio-open-1.0"
    pretrained_subfolder: str = "vae"
    pretrained_dtype: str = "float16"
