# SPDX-License-Identifier: Apache-2.0
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
import re

import torch

from fastvideo.configs.models import DiTConfig, EncoderConfig, VAEConfig
from fastvideo.configs.models.dits import HunyuanVideo15Config
from fastvideo.configs.models.encoders import BaseEncoderOutput, Qwen2_5_VLConfig, SiglipVisionConfig, T5Config
from fastvideo.configs.models.vaes import Hunyuan15VAEConfig
from fastvideo.configs.models.upsamplers import SRTo720pUpsamplerConfig, SRTo1080pUpsamplerConfig
from fastvideo.configs.pipelines.base import PipelineConfig, UpsamplerConfig

PROMPT_TEMPLATE_TOKEN_LENGTH = 108
# The 9-space separators are part of the prompt; PROMPT_TEMPLATE_TOKEN_LENGTH is the token count cropped off for it.
PROMPT_TEMPLATE_ENCODE_VIDEO = (
    "You are a helpful assistant. Describe the video by detailing the following aspects:         "
    "1. The main content and theme of the video.         "
    "2. The color, shape, size, texture, quantity, text, and spatial relationships of the objects.         "
    "3. Actions, events, behaviors temporal relationships, physical movement changes of the objects.         "
    "4. background environment, light, style and atmosphere.         "
    "5. camera angles, movements, and transitions used in the video.")

_GLYPH_RE = re.compile(r'"(.*?)"|“(.*?)”')


def extract_glyph_texts(prompt: str) -> str | None:
    spans = [a or b for a, b in _GLYPH_RE.findall(prompt)]
    if not spans:
        return None
    unique = list(dict.fromkeys(spans))
    return ". ".join(f'Text "{item}"' for item in unique) + ". "


def format_text_input(prompt: str, system_message: str) -> list[dict[str, Any]]:
    return [
        {
            "role": "system",
            "content": system_message
        },
        {
            "role": "user",
            "content": prompt or " "
        },
    ]


def qwen_preprocess_text(prompt: str) -> list[dict[str, Any]]:
    return format_text_input(prompt, PROMPT_TEMPLATE_ENCODE_VIDEO)


def qwen_postprocess_text(outputs: BaseEncoderOutput, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    assert outputs.hidden_states is not None
    crop = PROMPT_TEMPLATE_TOKEN_LENGTH
    return outputs.hidden_states[-3][:, crop:], mask[:, crop:]


def byt5_preprocess_text(prompt: str) -> str | None:
    prompts = [prompt] if isinstance(prompt, str) else prompt
    return [extract_glyph_texts(p) for p in prompts][0]


def byt5_postprocess_text(outputs: BaseEncoderOutput) -> torch.Tensor:
    return outputs.last_hidden_state


@dataclass
class Hunyuan15T2V480PConfig(PipelineConfig):
    dit_config: DiTConfig = field(default_factory=HunyuanVideo15Config)
    vae_config: VAEConfig = field(default_factory=Hunyuan15VAEConfig)
    flow_shift: int = 5

    text_encoder_configs: tuple[EncoderConfig, ...] = field(default_factory=lambda: (Qwen2_5_VLConfig(), T5Config()))
    preprocess_text_funcs: tuple[Callable[[Any], Any],
                                 ...] = field(default_factory=lambda: (qwen_preprocess_text, byt5_preprocess_text))
    postprocess_text_funcs: tuple[Callable[..., Any],
                                  ...] = field(default_factory=lambda: (qwen_postprocess_text, byt5_postprocess_text))

    dit_precision: str = "bf16"
    vae_precision: str = "fp16"
    text_encoder_precisions: tuple[str, ...] = field(default_factory=lambda: ("bf16", "fp32"))
    text_encoder_crop_start: int = PROMPT_TEMPLATE_TOKEN_LENGTH
    text_encoder_max_lengths: tuple[int,
                                    ...] = field(default_factory=lambda: (1000 + PROMPT_TEMPLATE_TOKEN_LENGTH, 256))
    vae_tiling: bool = True

    def __post_init__(self) -> None:
        self.vae_config.load_encoder = False
        self.vae_config.load_decoder = True
        if self.text_encoder_configs:
            # Hunyuan1.5 Qwen postprocess consumes intermediate hidden states.
            self.text_encoder_configs[0].arch_config.output_hidden_states = True


@dataclass
class Hunyuan15I2VConfig(Hunyuan15T2V480PConfig):
    # The i2v checkpoints ship a SigLIP vision tower; declaring it here is what
    # makes the loader build one.
    image_encoder_config: EncoderConfig = field(default_factory=SiglipVisionConfig)
    # HYWorldConfig runs the same tower in fp16; fp32 only doubles the
    # footprint and slows the matmuls.
    image_encoder_precision: str = "fp16"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.vae_config.load_encoder = True

    def check_pipeline_config(self) -> None:
        super().check_pipeline_config()
        if not self.vae_config.load_encoder:
            raise ValueError("HunyuanVideo 1.5 I2V requires the VAE encoder.")


@dataclass
class Hunyuan15I2V480PStepDistilledConfig(Hunyuan15I2VConfig):
    flow_shift: int = 7


@dataclass
class Hunyuan15T2V720PConfig(Hunyuan15T2V480PConfig):
    flow_shift: int = 9


@dataclass
class Hunyuan15I2V720PConfig(Hunyuan15I2VConfig):
    flow_shift: int = 7


@dataclass
class Hunyuan15SR1080PConfig(Hunyuan15T2V720PConfig):
    flow_shift: int = 7
    flow_shift_sr: int = 2
    upsampler_config: tuple[UpsamplerConfig, ...] = field(
        default_factory=lambda: (SRTo720pUpsamplerConfig(), SRTo1080pUpsamplerConfig()))
    upsampler_precision: str = "fp32"
