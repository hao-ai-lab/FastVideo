# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field

from fastvideo.configs.models import DiTConfig, EncoderConfig
from fastvideo.configs.models.dits.lingbotworld_fast import LingBotWorldFastVideoConfig
from fastvideo.configs.models.encoders import T5Config
from fastvideo.configs.pipelines.lingbotworld2 import LingBotWorld2CausalFastI2V480PConfig


@dataclass
class LingBotWorldFastI2V480PConfig(LingBotWorld2CausalFastI2V480PConfig):
    dit_config: DiTConfig = field(default_factory=LingBotWorldFastVideoConfig)
    text_encoder_configs: tuple[EncoderConfig, ...] = field(default_factory=lambda: (T5Config(),))
