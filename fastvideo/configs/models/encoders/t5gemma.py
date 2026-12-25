# SPDX-License-Identifier: Apache-2.0
"""T5-Gemma encoder config used by daVinci-MagiHuman.

`google/t5gemma-9b-9b-ul2` is a gated Google repository, so the encoder weights are not bundled inside
GAIR/daVinci-MagiHuman; they are loaded from the T5-Gemma HF repo directly. The shape below was verified
from that repo's config.json.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from fastvideo.configs.models.encoders.base import TextEncoderArchConfig, TextEncoderConfig


@dataclass
class T5GemmaEncoderArchConfig(TextEncoderArchConfig):
    architectures: list[str] = field(default_factory=lambda: ["T5GemmaEncoderModel"])
    hidden_size: int = 3584
    num_hidden_layers: int = 42
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 256
    intermediate_size: int = 14336
    max_position_embeddings: int = 8192
    rope_theta: float = 10000.0
    vocab_size: int = 256000
    # MagiHuman fixes prompt embed length at 640 via pad_or_trim.
    text_len: int = 640
    pad_token_id: int = 0
    eos_token_id: int = 1
    t5gemma_model_path: str = "google/t5gemma-9b-9b-ul2"
    t5gemma_dtype: str = "bfloat16"
    # The HF T5-Gemma encoder is lazy-loaded on first forward (see
    # `fastvideo/models/encoders/t5gemma.py`), so no FastVideo-owned
    # submodules exist at FSDP-apply time. An empty list makes
    # `shard_model()` log a warning and return cleanly instead of raising
    # "No layer modules were sharded" — sharding of the lazy HF model is
    # the activation pipeline's responsibility.
    _fsdp_shard_conditions: list = field(default_factory=list)

    def __post_init__(self) -> None:
        super().__post_init__()
        # WHY: upstream `t5_gemma_model.py:25` tokenizes without
        # padding/max_length, then `prompt_process.py` pad_or_trim-s the
        # encoded states. Keep only tensor return here so
        # MagiHumanLatentPreparationStage can pad/trim post-encode while
        # preserving the real original prompt length.
        for k in ("truncation", "max_length", "padding"):
            self.tokenizer_kwargs.pop(k, None)


@dataclass
class T5GemmaEncoderConfig(TextEncoderConfig):
    arch_config: TextEncoderArchConfig = field(default_factory=T5GemmaEncoderArchConfig)
    prefix: str = "t5gemma"
