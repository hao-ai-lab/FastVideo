# SPDX-License-Identifier: Apache-2.0
"""Architecture configuration for the MAGI-2 1080p refiner DiT.

Mirrors ``magi2_refiner_arch_config`` and the window-attention block of
``magi2_refiner_data_proxy_config`` in ``configs/magi2_refiner.json`` of
SandAI-org/MAGI-2-preview (revision 073c84f2). The released checkpoint uses
the native module names, so ``param_names_mapping`` is the identity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

from fastvideo.configs.models.dits.base import DiTArchConfig, DiTConfig
from fastvideo.configs.models.dits.magi2 import _is_magi2_layer
from fastvideo.platforms import AttentionBackendEnum


@dataclass
class Magi2RefinerArchConfig(DiTArchConfig):
    """The released refiner: a dense 30-layer, 4096-wide DiT with 3D window attention."""

    _fsdp_shard_conditions: list = field(default_factory=lambda: [_is_magi2_layer])
    # Window attention is a FlexAttention block mask, called directly.
    _supported_attention_backends: tuple[AttentionBackendEnum, ...] = (AttentionBackendEnum.TORCH_SDPA, )
    param_names_mapping: dict = field(default_factory=lambda: {r"^(.*)$": r"\1"})

    num_layers: int = 30
    hidden_size: int = 4096
    head_dim: int = 128
    num_query_groups: int = 8
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    mm_layers: tuple[int, ...] = (0, 1, 28, 29)
    # Every layer of the release uses window attention; the others attend to
    # the whole sequence.
    local_attn_layers: tuple[int, ...] = tuple(range(30))
    post_norm_layers: tuple[int, ...] = ()
    enable_attn_gating: bool = True
    # Window attention over video tokens grouped into (t, h, w) blocks of
    # ``window_block_size`` latents: a video token attends to the blocks
    # within ``window_block_radius`` of its own block, plus every non-video
    # token; non-video tokens attend to everything.
    window_block_size: tuple[int, int, int] = (8, 4, 4)
    window_block_radius: tuple[int, int, int] = (2, 2, 2)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.num_heads_q = self.hidden_size // self.head_dim
        self.num_heads_kv = self.num_query_groups
        self.num_attention_heads = self.num_heads_q
        self.num_channels_latents = self.video_in_channels
        self.in_channels = self.video_in_channels
        self.out_channels = self.video_in_channels
        self.mm_layers = tuple(self.mm_layers)
        self.local_attn_layers = tuple(self.local_attn_layers)
        self.post_norm_layers = tuple(self.post_norm_layers)
        self.window_block_size = cast(tuple[int, int, int], tuple(self.window_block_size))
        self.window_block_radius = cast(tuple[int, int, int], tuple(self.window_block_radius))
        if self.num_heads_q % self.num_heads_kv:
            raise ValueError(f"num_heads_q ({self.num_heads_q}) must be a multiple of num_query_groups "
                             f"({self.num_heads_kv})")


@dataclass
class Magi2RefinerConfig(DiTConfig):
    """FastVideo component configuration for the MAGI-2 refiner DiT."""

    arch_config: DiTArchConfig = field(default_factory=Magi2RefinerArchConfig)
    prefix: str = "Magi2Refiner"
