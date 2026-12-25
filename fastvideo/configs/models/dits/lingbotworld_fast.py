# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field

from fastvideo.configs.models.dits.base import DiTArchConfig, DiTConfig
from fastvideo.configs.models.dits.lingbotworld2 import LingBotWorld2CausalFastArchConfig


@dataclass
class LingBotWorldFastArchConfig(LingBotWorld2CausalFastArchConfig):
    local_attn_size: int = -1
    sink_size: int = 9
    chunk_size: int = 3
    timesteps_index: tuple[int, int, int, int] = (0, 179, 358, 679)


@dataclass
class LingBotWorldFastVideoConfig(DiTConfig):
    arch_config: DiTArchConfig = field(default_factory=LingBotWorldFastArchConfig)
    prefix: str = "Wan"
