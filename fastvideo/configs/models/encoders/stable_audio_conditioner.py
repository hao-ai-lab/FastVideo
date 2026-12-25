# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass, field

from fastvideo.configs.models.base import ArchConfig
from fastvideo.configs.models.encoders.base import EncoderArchConfig, EncoderConfig


def _default_sub_conditioners() -> list[dict]:
    return [
        {"id": "prompt", "type": "t5", "config": {"t5_model_name": "t5-base", "max_length": 128}},
        {"id": "seconds_start", "type": "number", "config": {"min_val": 0, "max_val": 512}},
        {"id": "seconds_total", "type": "number", "config": {"min_val": 0, "max_val": 512}},
    ]


@dataclass
class StableAudioConditionerArchConfig(EncoderArchConfig):
    architectures: list[str] = field(default_factory=lambda: ["StableAudioMultiConditioner"])
    cond_dim: int = 768
    cross_attention_cond_ids: tuple[str, ...] = ("prompt", "seconds_start", "seconds_total")
    global_cond_ids: tuple[str, ...] = ("seconds_start", "seconds_total")
    configs: list = field(default_factory=_default_sub_conditioners)
    t5_dtype: str = "float16"


@dataclass
class StableAudioConditionerConfig(EncoderConfig):
    arch_config: ArchConfig = field(default_factory=StableAudioConditionerArchConfig)
    prefix: str = "stable_audio_conditioner"
