# SPDX-License-Identifier: Apache-2.0
# Copied and adapted from: https://github.com/sglang-ai/sglang
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from fastvideo.configs.models import DiTConfig, EncoderConfig, VAEConfig
from fastvideo.configs.models.dits.flux_2 import Flux2Config
from fastvideo.configs.models.encoders import BaseEncoderOutput, Mistral3TextConfig, Qwen3TextConfig
from fastvideo.configs.models.encoders.base import EncoderArchConfig
from fastvideo.configs.models.vaes.flux2vae import Flux2VAEConfig
from fastvideo.configs.pipelines.base import PipelineConfig, preprocess_text

_KLEIN_LAYERS = (9, 18, 27)


def flux2_klein_postprocess_text(outputs: BaseEncoderOutput) -> torch.Tensor:
    """Klein postprocess: hidden states from layers 9, 18, 27 (Qwen3)."""
    if outputs.hidden_states is None:
        raise ValueError("Flux2 Klein requires output_hidden_states=True from text encoder")
    return torch.cat([outputs.hidden_states[idx] for idx in _KLEIN_LAYERS], dim=-1)


@dataclass
class Flux2PipelineConfig(PipelineConfig):
    embedded_cfg_scale: float | None = 4.0
    scheduler_step_in_fp32: bool = True
    flux2_text_encoder_type: str = "mistral3"
    text_encoder_out_layers: tuple[int, ...] = (10, 20, 30)

    dit_config: DiTConfig = field(default_factory=Flux2Config)
    dit_precision: str = "bf16"

    vae_config: VAEConfig = field(default_factory=Flux2VAEConfig)
    vae_precision: str = "fp32"
    vae_tiling: bool = False  # Flux2 is image model, disable tiling by default
    vae_sp: bool = False

    text_encoder_configs: tuple[EncoderConfig, ...] = field(default_factory=lambda: (Mistral3TextConfig(), ))
    text_encoder_precisions: tuple[str, ...] = field(default_factory=lambda: ("bf16", ))

    @staticmethod
    def default_postprocess_text(outputs: BaseEncoderOutput) -> torch.Tensor:
        return outputs.last_hidden_state

    postprocess_text_funcs: tuple[Callable[[BaseEncoderOutput], torch.Tensor],
                                  ...] = field(default_factory=lambda: (Flux2PipelineConfig.default_postprocess_text, ))


@dataclass
class Flux2KleinEncoderArchConfig(EncoderArchConfig):
    output_hidden_states: bool = True


@dataclass
class Flux2KleinTextEncoderConfig(EncoderConfig):
    arch_config: EncoderArchConfig = field(default_factory=Flux2KleinEncoderArchConfig)


@dataclass
class Flux2KleinPipelineConfig(Flux2PipelineConfig):
    embedded_cfg_scale: float | None = None  # Klein distilled: no guidance embedding (matches Diffusers)
    scheduler_step_in_fp32: bool = True
    flux2_text_encoder_type: str = "qwen3"
    text_encoder_out_layers: tuple[int, ...] = _KLEIN_LAYERS
    text_encoder_configs: tuple[EncoderConfig, ...] = field(default_factory=lambda: (Qwen3TextConfig(), ))
    text_encoder_precisions: tuple[str, ...] = field(default_factory=lambda: ("bf16", ))
    preprocess_text_funcs: tuple[Callable[[str], str], ...] = field(default_factory=lambda: (preprocess_text, ))
    postprocess_text_funcs: tuple[Callable[[BaseEncoderOutput], torch.Tensor],
                                  ...] = field(default_factory=lambda: (flux2_klein_postprocess_text, ))
