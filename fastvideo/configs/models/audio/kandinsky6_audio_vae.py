# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field

from fastvideo.configs.models.base import ArchConfig, ModelConfig


@dataclass
class Kandinsky6AudioVAEArchConfig(ArchConfig):
    architectures: list[str] = field(default_factory=lambda: ["Kandinsky6AudioVAE"])
    mode: str = "44k"
    need_vae_decoder: bool = True
    need_vae_encoder: bool = False
    scaling_factor: float = 1.0


@dataclass
class Kandinsky6AudioVAEConfig(ModelConfig):
    arch_config: ArchConfig = field(default_factory=Kandinsky6AudioVAEArchConfig)
