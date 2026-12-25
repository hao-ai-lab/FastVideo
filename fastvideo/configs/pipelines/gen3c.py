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

_ALLOWED_CFG_BEHAVIORS = frozenset({"legacy", "official_uncond_at_unity"})


@dataclass
class _Gen3CT5LargeArchConfig(T5LargeArchConfig):
    """GEN3C requires text encoder inputs padded to max_length; the base T5 config no longer pads by
    default after the SP mask refactor [PR#1142](https://github.com/hao-ai-lab/FastVideo/pull/1142).
    """

    def __post_init__(self):
        super().__post_init__()
        self.tokenizer_kwargs["padding"] = "max_length"


@dataclass
class _Gen3CT5LargeConfig(T5LargeConfig):
    arch_config: TextEncoderArchConfig = field(default_factory=_Gen3CT5LargeArchConfig)
    prefix: str = "t5"


def t5_large_postprocess_text(outputs: BaseEncoderOutput) -> torch.Tensor:
    hidden_state = outputs.last_hidden_state

    if hidden_state is None:
        raise ValueError("T5 Large outputs missing last_hidden_state")

    nan_count = torch.isnan(hidden_state).sum()
    if nan_count > 0:
        hidden_state = hidden_state.masked_fill(torch.isnan(hidden_state), 0.0)

    # Zero out embeddings beyond actual sequence length (vectorized)
    if outputs.attention_mask is not None:
        attention_mask = outputs.attention_mask
        lengths = attention_mask.sum(dim=1)
        max_len = hidden_state.shape[1]
        mask = torch.arange(max_len, device=hidden_state.device)[None, :] >= lengths[:, None]
        hidden_state[mask] = 0.0

    return hidden_state


@dataclass
class Gen3CConfig(PipelineConfig):
    dit_config: DiTConfig = field(default_factory=Gen3CVideoConfig)
    vae_config: VAEConfig = field(default_factory=Gen3CVAEConfig)
    text_encoder_configs: tuple[EncoderConfig, ...] = field(default_factory=lambda: (_Gen3CT5LargeConfig(), ))
    postprocess_text_funcs: tuple[Callable[[BaseEncoderOutput], torch.Tensor],
                                  ...] = field(default_factory=lambda: (t5_large_postprocess_text, ))

    dit_precision: str = "bf16"
    vae_precision: str = "bf16"
    text_encoder_precisions: tuple[str, ...] = field(default_factory=lambda: ("bf16", ))

    conditioning_strategy: str = "frame_replace"
    min_num_conditional_frames: int = 1
    max_num_conditional_frames: int = 2
    # Match official GEN3C/Cosmos inference defaults.
    sigma_conditional: float = 0.001
    sigma_data: float = 0.5
    state_ch: int = 16
    state_t: int = 16  # GEN3C uses 16 latent frames (121 pixel frames)
    text_encoder_class: str = "T5"

    embedded_cfg_scale: int = 6
    flow_shift: float = 1.0

    frame_buffer_max: int = 2
    noise_aug_strength: float = 0.0
    filter_points_threshold: float = 0.05

    use_moge_depth: bool = True
    moge_model_name: str = "Ruicheng/moge-vitl"
    offload_moge_after_depth: bool = True

    # Camera trajectory settings (matching NVIDIA inference defaults)
    default_trajectory_type: str = "left"
    default_movement_distance: float = 0.3
    default_camera_rotation: str = "center_facing"

    # Match official GEN3C defaults (height=704, width=1280).
    video_resolution: tuple[int, int] = (704, 1280)  # H, W
    num_frames: int = 121
    fps: int = 24

    # - "legacy": CFG branch only when guidance_scale > 1.0
    # - "official_uncond_at_unity": also run uncond branch at guidance_scale == 1.0
    cfg_behavior: str = "legacy"
    default_negative_prompt: str = (
        "The video captures a series of frames showing ugly scenes, static with no motion, motion blur, "
        "over-saturation, shaky footage, low resolution, grainy texture, pixelated images, poorly lit areas, "
        "underexposed and overexposed scenes, poor color balance, washed out colors, choppy sequences, "
        "jerky movements, low frame rate, artifacting, color banding, unnatural transitions, outdated special "
        "effects, fake elements, unconvincing visuals, poorly edited content, jump cuts, visual noise, and "
        "flickering. Overall, the video is of poor quality.")

    autoregressive_chunk_frames: int = 121
    autoregressive_overlap_frames: int = 1

    def __post_init__(self):
        self.vae_config.load_encoder = True
        self.vae_config.load_decoder = True
        self._vae_latent_dim = 16

        arch = getattr(self.dit_config, "arch_config", None)
        if hasattr(arch, "frame_buffer_max") and arch.frame_buffer_max != self.frame_buffer_max:
            raise ValueError(f"frame_buffer_max mismatch: pipeline config has {self.frame_buffer_max}, "
                             f"DiT config has {arch.frame_buffer_max}")
        if self.cfg_behavior not in _ALLOWED_CFG_BEHAVIORS:
            raise ValueError(f"cfg_behavior must be one of {sorted(_ALLOWED_CFG_BEHAVIORS)}, got {self.cfg_behavior!r}")


@dataclass
class Gen3CInferenceConfig(Gen3CConfig):
    batch_size: int = 1
    gradient_checkpointing: bool = False
    guidance_scale: float = 1.0
    num_inference_steps: int = 35
    noise_aug_strength: float = 0.0
