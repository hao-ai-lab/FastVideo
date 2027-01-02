# SPDX-License-Identifier: Apache-2.0
"""Architecture configuration for the MAGI-2 Preview DiT.

Mirrors ``configs/magi2_preview.json`` from SandAI-org/MAGI-2-preview
(revision 073c84f2). The released checkpoint already uses the native module
names, so ``param_names_mapping`` is the identity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from fastvideo.configs.models.dits.base import DiTArchConfig, DiTConfig
from fastvideo.platforms import AttentionBackendEnum


def _is_magi2_layer(name: str, module: object) -> bool:
    """Select ``block.layers.<i>`` for FSDP sharding and regional compile."""
    del module
    parts = name.split(".")
    return len(parts) == 3 and parts[0] == "block" and parts[1] == "layers" and parts[2].isdigit()


@dataclass
class Magi2PreviewArchConfig(DiTArchConfig):
    """One-to-one copy of the released ``arch_config`` block."""

    _fsdp_shard_conditions: list = field(default_factory=lambda: [_is_magi2_layer])
    # The sink attention needs the softmax log-sum-exp, so it calls the SDPA
    # kernels directly instead of going through the backend registry.
    _supported_attention_backends: tuple[AttentionBackendEnum, ...] = (AttentionBackendEnum.TORCH_SDPA, )
    param_names_mapping: dict = field(default_factory=lambda: {r"^(.*)$": r"\1"})

    num_layers: int = 40
    hidden_size: int = 3072
    head_dim: int = 128
    num_query_groups: int = 24
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    intermediate_factor: int = 4
    mm_layers: tuple[int, ...] = (0, 1, 38, 39)
    # Attention
    attn_softcap: float = -1.0
    sink_token_num: int = 1
    # Manifold-constrained hyper-connections (mHC)
    mhc_num_stream: int = 4
    mhc_alpha_init: float = 0.01
    mhc_sinkhorn_iters: int = 20
    mhc_sinkhorn_eps: float = 1e-12
    # Multi-head MoE
    moe_num_experts: int = 256
    moe_top_k: int = 6
    moe_score_func: str = "sigmoid"
    moe_route_norm: bool = True
    moe_route_scale: float = 4.9
    moe_layers: tuple[int, ...] = tuple(range(2, 38))
    moe_expert_intermediate_size: int = 1280
    moe_shared_expert_intermediate_size: int = 1280
    moe_modality_specific_expert_intermediate_size: int = 1280
    moe_num_heads: int = 12
    # The checkpoint stores both the latest router bias and its EMA. Inference
    # pairs the EMA weights with the EMA bias (official default).
    moe_router_bias_source: str = "ema"
    # Timestep sinusoid written over the first channels of every token.
    time_channel_dim: int = 64

    def __post_init__(self) -> None:
        super().__post_init__()
        self.num_heads_q = self.hidden_size // self.head_dim
        self.num_heads_kv = self.num_query_groups
        self.num_attention_heads = self.num_heads_q
        self.num_channels_latents = self.video_in_channels
        self.in_channels = self.video_in_channels
        self.out_channels = self.video_in_channels
        if self.moe_router_bias_source not in ("ema", "main"):
            raise ValueError(f"moe_router_bias_source must be 'ema' or 'main', got {self.moe_router_bias_source!r}")


@dataclass
class Magi2PreviewConfig(DiTConfig):
    """FastVideo component configuration for the MAGI-2 Preview DiT."""

    arch_config: DiTArchConfig = field(default_factory=Magi2PreviewArchConfig)
    prefix: str = "Magi2Preview"
