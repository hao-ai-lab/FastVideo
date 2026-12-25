# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from fastvideo.configs.models import DiTConfig, EncoderConfig, VAEConfig
from fastvideo.configs.models.dits import MagiHumanVideoConfig
from fastvideo.configs.models.encoders import BaseEncoderOutput, T5GemmaEncoderConfig
from fastvideo.configs.models.vaes import OobleckVAEConfig, WanVAEConfig
from fastvideo.configs.pipelines.base import PipelineConfig

_SR_1080P_LOCAL_ATTN_LAYERS: tuple[int, ...] = tuple(i for i in range(40) if i >= 32 or i % 4 != 3)


def t5gemma_postprocess_text(outputs: BaseEncoderOutput) -> torch.Tensor:
    hidden = outputs.last_hidden_state
    assert torch.isnan(hidden).sum() == 0
    return hidden


@dataclass
class MagiHumanBaseConfig(PipelineConfig):
    dit_config: DiTConfig = field(default_factory=MagiHumanVideoConfig)
    vae_config: VAEConfig = field(default_factory=WanVAEConfig)
    vae_tiling: bool = False
    vae_sp: bool = False
    audio_vae_config: VAEConfig = field(default_factory=OobleckVAEConfig)
    flow_shift: float | None = 5.0
    text_encoder_configs: tuple[EncoderConfig, ...] = field(default_factory=lambda: (T5GemmaEncoderConfig(),))
    postprocess_text_funcs: tuple[Callable[[BaseEncoderOutput], torch.Tensor], ...] = field(
        default_factory=lambda: (t5gemma_postprocess_text,)
    )
    precision: str = "bf16"
    vae_precision: str = "fp32"
    text_encoder_precisions: tuple[str, ...] = field(default_factory=lambda: ("bf16",))

    t5_gemma_target_length: int = 640
    fps: int = 25
    num_inference_steps: int = 32
    video_txt_guidance_scale: float = 5.0
    audio_txt_guidance_scale: float = 5.0
    cfg_number: int = 2

    vae_stride: tuple[int, int, int] = (4, 16, 16)
    z_dim: int = 48
    frame_receptive_field: int = 11
    coords_style: str = "v2"
    ref_audio_offset: int = 1000
    text_offset: int = 0
    video_guidance_high_t_threshold: int = 500
    video_guidance_low_t_value: float = 2.0

    def __post_init__(self) -> None:
        self.vae_config.load_encoder = False
        self.vae_config.load_decoder = True


@dataclass
class MagiHumanBaseI2VConfig(MagiHumanBaseConfig):
    image_conditioning: bool = True

    def __post_init__(self) -> None:
        self.vae_config.load_encoder = True
        self.vae_config.load_decoder = True


@dataclass
class MagiHumanDistillConfig(MagiHumanBaseConfig):
    num_inference_steps: int = 8
    cfg_number: int = 1
    flow_shift: float | None = 5.0


@dataclass
class MagiHumanDistillI2VConfig(MagiHumanDistillConfig):
    image_conditioning: bool = True

    def __post_init__(self) -> None:
        self.vae_config.load_encoder = True
        self.vae_config.load_decoder = True


@dataclass
class MagiHumanSR540pConfig(MagiHumanBaseConfig):
    noise_value: int = 220
    sr_audio_noise_scale: float = 0.7
    sr_num_inference_steps: int = 5
    sr_video_txt_guidance_scale: float = 3.5
    use_cfg_trick: bool = True
    cfg_trick_start_frame: int = 13
    cfg_trick_value: float = 2.0
    sr_height: int = 512
    sr_width: int = 896
    sr_local_attn_layers: tuple[int, ...] = ()


@dataclass
class MagiHumanSR540pI2VConfig(MagiHumanSR540pConfig):
    image_conditioning: bool = True

    def __post_init__(self) -> None:
        self.vae_config.load_encoder = True
        self.vae_config.load_decoder = True


@dataclass
class MagiHumanSR1080pConfig(MagiHumanSR540pConfig):
    sr_height: int = 1080
    sr_width: int = 1920
    sr_local_attn_layers: tuple[int, ...] = _SR_1080P_LOCAL_ATTN_LAYERS


@dataclass
class MagiHumanSR1080pI2VConfig(MagiHumanSR1080pConfig):
    image_conditioning: bool = True

    def __post_init__(self) -> None:
        self.vae_config.load_encoder = True
        self.vae_config.load_decoder = True
