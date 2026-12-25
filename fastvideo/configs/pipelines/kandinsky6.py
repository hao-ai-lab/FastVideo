# SPDX-License-Identifier: Apache-2.0
# prompt. Kept as an independent copy (not imported from kandinsky5.py) so
# vocoder_config (BigVGAN-v2, reused unmodified from the existing mmaudio pipeline).
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from fastvideo.configs.models import DiTConfig, EncoderConfig, ModelConfig, VAEConfig
from fastvideo.configs.models.audio import BigVGANV2Config, Kandinsky6AudioVAEConfig
from fastvideo.configs.models.dits import Kandinsky6VideoAudioConfig
from fastvideo.configs.models.encoders import BaseEncoderOutput, CLIPTextConfig
from fastvideo.configs.models.encoders.reason1 import Reason1Config
from fastvideo.configs.models.vaes import HunyuanVAEConfig
from fastvideo.configs.pipelines.base import PipelineConfig, preprocess_text
from fastvideo.configs.pipelines.kandinsky5 import (
    KANDINSKY5_PROMPT_TEMPLATE,
    KANDINSKY5_PROMPT_TEMPLATE_ENCODE_START_IDX,
    _configure_kandinsky_encoders,
    _kandinsky_clip_postprocess,
    _kandinsky_qwen_postprocess,
)

KANDINSKY6_PROMPT_TEMPLATE = KANDINSKY5_PROMPT_TEMPLATE
KANDINSKY6_PROMPT_TEMPLATE_ENCODE_START_IDX = KANDINSKY5_PROMPT_TEMPLATE_ENCODE_START_IDX


def kandinsky6_qwen_preprocess_text(prompt: str) -> str:
    # Empty prompts stay empty in the user turn to match the reference tokenizer output.
    return KANDINSKY6_PROMPT_TEMPLATE.format(prompt)


def kandinsky6_qwen_postprocess_text(
    outputs: BaseEncoderOutput,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _kandinsky_qwen_postprocess(outputs, mask, "Kandinsky6", KANDINSKY6_PROMPT_TEMPLATE_ENCODE_START_IDX)


def kandinsky6_clip_postprocess_text(outputs: BaseEncoderOutput) -> torch.Tensor:
    return _kandinsky_clip_postprocess(outputs, "Kandinsky6")


@dataclass
class Kandinsky6TI2VAConfig(PipelineConfig):
    dit_config: DiTConfig = field(default_factory=Kandinsky6VideoAudioConfig)
    vae_config: VAEConfig = field(default_factory=HunyuanVAEConfig)
    audio_vae_config: ModelConfig = field(default_factory=Kandinsky6AudioVAEConfig)
    vocoder_config: ModelConfig = field(default_factory=BigVGANV2Config)

    text_encoder_configs: tuple[EncoderConfig, ...] = field(default_factory=lambda: (Reason1Config(), CLIPTextConfig()))
    preprocess_text_funcs: tuple[Callable[[str], Any], ...] = field(
        default_factory=lambda: (kandinsky6_qwen_preprocess_text, preprocess_text)
    )
    postprocess_text_funcs: tuple[Callable[..., Any], ...] = field(
        default_factory=lambda: (kandinsky6_qwen_postprocess_text, kandinsky6_clip_postprocess_text)
    )

    dit_precision: str = "bf16"
    vae_precision: str = "bf16"
    text_encoder_precisions: tuple[str, ...] = field(default_factory=lambda: ("bf16", "bf16"))
    text_encoder_max_lengths: tuple[int, ...] = field(
        default_factory=lambda: (KANDINSKY6_PROMPT_TEMPLATE_ENCODE_START_IDX + 1024, 77)
    )

    flow_shift: float | None = 5.0
    vae_tiling: bool = True

    piflow_eps: float | None = None
    piflow_final_step_size_scale: float | None = None
    piflow_num_policy_substeps: int | None = None

    sample_fps: float = 24.0
    audio_sample_rate: int = 44100
    audio_downsample_factor: int = 1024

    def __post_init__(self) -> None:
        _configure_kandinsky_encoders(self, "Kandinsky6", load_encoder=True)
