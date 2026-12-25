# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass, field

from fastvideo.configs.models import DiTConfig, EncoderConfig, ModelConfig
from fastvideo.configs.models.audio import (
    BigVGANV2ArchConfig,
    BigVGANV2Config,
    MMAudioVAEArchConfig,
    MMAudioVAEConfig,
)
from fastvideo.configs.models.dits import MMAudioTransformerConfig, get_mmaudio_transformer_config
from fastvideo.configs.models.encoders import (
    MMAudioDFNCLIPTextConfig,
    MMAudioDFNCLIPVisionConfig,
    MMAudioSynchformerConfig,
)
from fastvideo.configs.pipelines.base import PipelineConfig


@dataclass
class MMAudioV2AConfig(PipelineConfig):
    dit_config: DiTConfig = field(default_factory=MMAudioTransformerConfig)
    dit_precision: str = "bf16"

    text_encoder_configs: tuple[EncoderConfig, ...] = field(default_factory=lambda: (MMAudioDFNCLIPTextConfig(),))
    text_encoder_precisions: tuple[str, ...] = field(default_factory=lambda: ("bf16",))
    image_encoder_configs: tuple[EncoderConfig, ...] = field(
        default_factory=lambda: (MMAudioDFNCLIPVisionConfig(), MMAudioSynchformerConfig())
    )
    image_encoder_precisions: tuple[str, ...] = field(default_factory=lambda: ("bf16", "bf16"))

    audio_decoder_config: ModelConfig = field(default_factory=MMAudioVAEConfig)
    audio_decoder_precision: str = "bf16"
    audio_encoder_precision: str = "fp32"
    vocoder_config: ModelConfig = field(default_factory=BigVGANV2Config)
    vocoder_precision: str = "bf16"

    duration_s: float = 8.0
    max_audio_duration_s: float | None = None
    sampling_rate: int = 44100
    spectrogram_frame_rate: int = 512
    latent_downsample_rate: int = 2
    clip_frame_rate: int = 8
    sync_frame_rate: int = 25
    sync_segment_size: int = 16
    sync_segment_stride: int = 8
    sync_downsample_rate: int = 2
    clip_image_size: int = 384
    sync_image_size: int = 224
    clip_batch_size_multiplier: int = 40
    sync_batch_size_multiplier: int = 40

    num_inference_steps: int = 25
    guidance_scale: float = 4.5
    vae_tiling: bool = False
    vae_sp: bool = False


@dataclass
class MMAudioSmall16kV2AConfig(MMAudioV2AConfig):
    dit_config: DiTConfig = field(default_factory=lambda: get_mmaudio_transformer_config("small_16k"))
    audio_decoder_config: ModelConfig = field(
        default_factory=lambda: MMAudioVAEConfig(arch_config=MMAudioVAEArchConfig(mode="16k"))
    )
    vocoder_config: ModelConfig = field(
        default_factory=lambda: BigVGANV2Config(arch_config=BigVGANV2ArchConfig(sample_rate=16000, num_mels=80))
    )
    sampling_rate: int = 16000
    spectrogram_frame_rate: int = 256


@dataclass
class MMAudioSmall44kV2AConfig(MMAudioV2AConfig):
    dit_config: DiTConfig = field(default_factory=lambda: get_mmaudio_transformer_config("small_44k"))


@dataclass
class MMAudioMedium44kV2AConfig(MMAudioV2AConfig):
    dit_config: DiTConfig = field(default_factory=lambda: get_mmaudio_transformer_config("medium_44k"))


@dataclass
class MMAudioLarge44kV2AConfig(MMAudioV2AConfig):
    dit_config: DiTConfig = field(default_factory=lambda: get_mmaudio_transformer_config("large_44k"))


@dataclass
class MMAudioLarge44kV2PipelineConfig(MMAudioV2AConfig):
    dit_config: DiTConfig = field(default_factory=lambda: get_mmaudio_transformer_config("large_44k_v2"))


MMAUDIO_PIPELINE_CONFIGS = {
    "small_16k": MMAudioSmall16kV2AConfig,
    "small_44k": MMAudioSmall44kV2AConfig,
    "medium_44k": MMAudioMedium44kV2AConfig,
    "large_44k": MMAudioLarge44kV2AConfig,
    "large_44k_v2": MMAudioLarge44kV2PipelineConfig,
}
