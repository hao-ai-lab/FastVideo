# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

from fastvideo.configs.models import DiTConfig, UpsamplerConfig, VAEConfig
from fastvideo.configs.models.dits.kandinsky6_sr import Kandinsky6SRConfig
from fastvideo.configs.models.upsamplers.kandinsky6_sr import Kandinsky6SRLatentUpscalerConfig
from fastvideo.configs.models.vaes.kandinsky6_sr import Kandinsky6SRVAEConfig
from fastvideo.configs.pipelines.base import PipelineConfig


@dataclass
class Kandinsky6SRPipelineConfig(PipelineConfig):
    prompt_optional: ClassVar[bool] = True
    output_shape_from_input: ClassVar[bool] = True

    dit_config: DiTConfig = field(default_factory=Kandinsky6SRConfig)
    vae_config: VAEConfig = field(default_factory=Kandinsky6SRVAEConfig)
    upsampler_config: UpsamplerConfig = field(default_factory=Kandinsky6SRLatentUpscalerConfig)

    dit_precision: str = "bf16"
    vae_precision: str = "bf16"
    upsampler_precision: str = "bf16"
    vae_tiling: bool = False
    vae_sp: bool = False

    text_encoder_configs: tuple = field(default_factory=tuple)
    text_encoder_precisions: tuple = field(default_factory=tuple)
    preprocess_text_funcs: tuple = field(default_factory=tuple)
    postprocess_text_funcs: tuple = field(default_factory=tuple)

    def __post_init__(self) -> None:
        self.vae_config.load_encoder = True
        self.vae_config.load_decoder = True
