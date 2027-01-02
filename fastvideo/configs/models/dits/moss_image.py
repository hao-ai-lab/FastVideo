# SPDX-License-Identifier: Apache-2.0
"""Dense MOSS-Image checkpoint geometry."""

from dataclasses import dataclass, field
from typing import Any

from fastvideo.configs.models.dits.base import DiTArchConfig, DiTConfig
from fastvideo.platforms import AttentionBackendEnum


def _is_main_block(name: str, module: Any) -> bool:
    # The two text refiners are replicated, including when sharding the main stack.
    return name.startswith("layers.") and name.removeprefix("layers.").isdigit()


@dataclass
class MossImageArchConfig(DiTArchConfig):
    dim: int = 3072
    ffn_dim: int = 8192
    num_heads: int = 24
    num_layers: int = 42
    text_dim: int = 4096
    freq_dim: int = 256
    latent_channels: int = 128
    rope_base: float = 10000.0
    patch_size: int = 1
    cast_prompt_embeds_to_dit_dtype: bool = True
    _fsdp_shard_conditions: list = field(default_factory=lambda: [_is_main_block])
    _supported_attention_backends: tuple[AttentionBackendEnum,
                                         ...] = (AttentionBackendEnum.FLASH_ATTN, AttentionBackendEnum.TORCH_SDPA)
    param_names_mapping: dict = field(default_factory=lambda: {r"^transformer\.(.*)$": r"\1"})

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.num_heads <= 0 or self.dim <= 0 or self.dim % (8 * self.num_heads) or self.freq_dim % 2:
            raise ValueError("MOSS-Image requires a head dimension divisible by 8 and an even timestep dimension")
        self.hidden_size = self.dim
        self.num_attention_heads = self.num_heads
        self.in_channels = self.out_channels = self.num_channels_latents = self.latent_channels


@dataclass
class MossImageConfig(DiTConfig):
    arch_config: MossImageArchConfig = field(default_factory=MossImageArchConfig)
    prefix: str = "MossImage"
