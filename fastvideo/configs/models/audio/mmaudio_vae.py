# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field

from fastvideo.configs.models.base import ArchConfig, ModelConfig


@dataclass
class MMAudioVAEArchConfig(ArchConfig):
    architectures: list[str] = field(default_factory=lambda: ["MMAudioVAE"])
    mode: str = "44k"
    need_encoder: bool = False


@dataclass
class MMAudioVAEConfig(ModelConfig):
    arch_config: ArchConfig = field(default_factory=MMAudioVAEArchConfig)
