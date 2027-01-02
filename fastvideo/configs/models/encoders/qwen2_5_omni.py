# SPDX-License-Identifier: Apache-2.0
"""Qwen2.5-Omni Thinker configuration, the text and speech encoder of Kandinsky S2V."""
from dataclasses import dataclass, field

from fastvideo.configs.models.encoders.base import TextEncoderArchConfig, TextEncoderConfig


@dataclass
class Qwen2_5OmniThinkerArchConfig(TextEncoderArchConfig):
    architectures: list[str] = field(default_factory=lambda: ["Qwen2_5OmniThinkerForConditionalGeneration"])
    hidden_size: int = 3584
    output_hidden_states: bool = True
    # The tokenizer is the Qwen2.5-Omni processor: chat template, tokenizer and
    # the Whisper-style feature extractor for the speech track.
    require_processor: bool = True


@dataclass
class Qwen2_5OmniThinkerConfig(TextEncoderConfig):
    arch_config: TextEncoderArchConfig = field(default_factory=Qwen2_5OmniThinkerArchConfig)
    prefix: str = "qwen2_5_omni"
