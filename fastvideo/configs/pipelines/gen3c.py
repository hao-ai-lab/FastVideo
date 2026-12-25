# SPDX-License-Identifier: Apache-2.0
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from fastvideo.configs.models import DiTConfig, EncoderConfig, VAEConfig
from fastvideo.configs.models.dits.gen3c import Gen3CVideoConfig
from fastvideo.configs.models.encoders import BaseEncoderOutput
from fastvideo.configs.models.encoders.base import TextEncoderArchConfig
from fastvideo.configs.models.encoders.t5 import T5LargeArchConfig, T5LargeConfig
from fastvideo.configs.models.vaes import Gen3CVAEConfig
from fastvideo.configs.pipelines.base import PipelineConfig
from fastvideo.configs.pipelines.cosmos import t5_large_postprocess_text as _cosmos_t5_postprocess

_ALLOWED_CFG_BEHAVIORS = frozenset({"legacy", "official_uncond_at_unity"})
_GEN3C_DEFAULT_NEGATIVE_PROMPT = (
    "The video captures a series of frames showing ugly scenes, static with no motion, motion blur, "
    "over-saturation, shaky footage, low resolution, grainy texture, pixelated images, poorly lit areas, "
    "underexposed and overexposed scenes, poor color balance, washed out colors, choppy sequences, "
    "jerky movements, low frame rate, artifacting, color banding, unnatural transitions, outdated special "
    "effects, fake elements, unconvincing visuals, poorly edited content, jump cuts, visual noise, and "
    "flickering. Overall, the video is of poor quality."
)


@dataclass
class _Gen3CT5LargeArchConfig(T5LargeArchConfig):
    def __post_init__(self):
        super().__post_init__()
        self.tokenizer_kwargs["padding"] = "max_length"


@dataclass
class _Gen3CT5LargeConfig(T5LargeConfig):
    arch_config: TextEncoderArchConfig = field(default_factory=_Gen3CT5LargeArchConfig)
    prefix: str = "t5"


def t5_large_postprocess_text(outputs: BaseEncoderOutput) -> torch.Tensor:
    return _cosmos_t5_postprocess(outputs)


@dataclass
class Gen3CConfig(PipelineConfig):
    dit_config: DiTConfig = field(default_factory=Gen3CVideoConfig)
    vae_config: VAEConfig = field(default_factory=Gen3CVAEConfig)
    text_encoder_configs: tuple[EncoderConfig, ...] = field(default_factory=lambda: (_Gen3CT5LargeConfig(),))
    postprocess_text_funcs: tuple[Callable[[BaseEncoderOutput], torch.Tensor], ...] = field(
        default_factory=lambda: (t5_large_postprocess_text,)
    )

    dit_precision: str = "bf16"
    vae_precision: str = "bf16"
    text_encoder_precisions: tuple[str, ...] = field(default_factory=lambda: ("bf16",))

    conditioning_strategy: str = "frame_replace"
    min_num_conditional_frames: int = 1
    max_num_conditional_frames: int = 2
    sigma_conditional: float = 0.001
    sigma_data: float = 0.5
    state_ch: int = 16
    state_t: int = 16
    text_encoder_class: str = "T5"

    embedded_cfg_scale: int = 6
    flow_shift: float = 1.0

    frame_buffer_max: int = 2
    noise_aug_strength: float = 0.0
    filter_points_threshold: float = 0.05

    use_moge_depth: bool = True
    moge_model_name: str = "Ruicheng/moge-vitl"
    offload_moge_after_depth: bool = True

    default_trajectory_type: str = "left"
    default_movement_distance: float = 0.3
    default_camera_rotation: str = "center_facing"

    video_resolution: tuple[int, int] = (704, 1280)
    num_frames: int = 121
    fps: int = 24

    cfg_behavior: str = "legacy"
    default_negative_prompt: str = _GEN3C_DEFAULT_NEGATIVE_PROMPT

    autoregressive_chunk_frames: int = 121
    autoregressive_overlap_frames: int = 1

    def __post_init__(self):
        self.vae_config.load_encoder = True
        self.vae_config.load_decoder = True
        self._vae_latent_dim = 16

        arch = getattr(self.dit_config, "arch_config", None)
        dit_buf = getattr(arch, "frame_buffer_max", None)
        if dit_buf is not None and dit_buf != self.frame_buffer_max:
            raise ValueError(
                f"frame_buffer_max mismatch: pipeline config has {self.frame_buffer_max}, "
                f"DiT config has {dit_buf}"
            )
        if self.cfg_behavior not in _ALLOWED_CFG_BEHAVIORS:
            raise ValueError(
                f"cfg_behavior must be one of {sorted(_ALLOWED_CFG_BEHAVIORS)}, got {self.cfg_behavior!r}"
            )


@dataclass
class Gen3CInferenceConfig(Gen3CConfig):
    batch_size: int = 1
    gradient_checkpointing: bool = False
    guidance_scale: float = 1.0
    num_inference_steps: int = 35
    noise_aug_strength: float = 0.0
