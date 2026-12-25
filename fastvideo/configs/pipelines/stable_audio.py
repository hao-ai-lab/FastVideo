# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass, field

from fastvideo.configs.models import DiTConfig, VAEConfig
from fastvideo.configs.models.dits import StableAudioConfig
from fastvideo.configs.models.vaes import OobleckVAEConfig
from fastvideo.configs.pipelines.base import PipelineConfig


@dataclass
class StableAudioT2AConfig(PipelineConfig):
    dit_config: DiTConfig = field(default_factory=StableAudioConfig)
    dit_precision: str = "fp16"

    vae_config: VAEConfig = field(default_factory=OobleckVAEConfig)
    vae_tiling: bool = False
    vae_sp: bool = False

    text_encoder_configs: tuple = field(default_factory=tuple)
    preprocess_text_funcs: tuple = field(default_factory=tuple)
    postprocess_text_funcs: tuple = field(default_factory=tuple)

    num_inference_steps: int = 100
    guidance_scale: float = 7.0
    audio_end_in_s: float = 10.0
    audio_start_in_s: float = 0.0
    sampling_rate: int = 44100
    audio_channels: int = 2
    sample_size: int = 2097152
    max_audio_duration_s: float = 2097152 / 44100

    precision: str = "fp16"
    vae_precision: str = "fp16"
    text_encoder_precisions: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        self.vae_config.load_encoder = True
        self.vae_config.load_decoder = True


@dataclass
class StableAudioOpenSmallConfig(StableAudioT2AConfig):
    sample_size: int = 524288
    max_audio_duration_s: float = 524288 / 44100
    audio_end_in_s: float = 6.0
