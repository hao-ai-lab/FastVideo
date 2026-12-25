# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field

from fastvideo.configs.models.dits.base import DiTArchConfig, DiTConfig


def is_transformer_blocks(n: str, m) -> bool:
    return "transformer_blocks" in n and str.isdigit(n.split(".")[-1])


def _cosmos_param_names_mapping() -> dict[str, str]:
    projections = (("to_q", "to_q"), ("to_k", "to_k"), ("to_v", "to_v"), (r"to_out\.0", "to_out"), ("norm_q", "norm_q"),
                   ("norm_k", "norm_k"))
    return {
        r"^patch_embed\.(.*)$": r"patch_embed.\1",
        r"^time_embed\.time_proj\.(.*)$": r"time_embed.time_proj.\1",
        r"^time_embed\.t_embedder\.(.*)$": r"time_embed.t_embedder.\1",
        r"^time_embed\.norm\.(.*)$": r"time_embed.norm.\1",
        **{
            rf"^transformer_blocks\.(\d+)\.{attn}\.{src}\.(.*)$": rf"transformer_blocks.\1.{attn}.{dst}.\2"
            for attn in ("attn1", "attn2")
            for src, dst in projections
        },
        r"^transformer_blocks\.(\d+)\.ff\.net\.0\.proj\.(.*)$": r"transformer_blocks.\1.ff.fc_in.\2",
        r"^transformer_blocks\.(\d+)\.ff\.net\.2\.(.*)$": r"transformer_blocks.\1.ff.fc_out.\2",
        r"^norm_out\.(.*)$": r"norm_out.\1",
        r"^proj_out\.(.*)$": r"proj_out.\1",
    }


def _cosmos_lora_param_names_mapping(ff: str) -> dict[str, str]:
    """Shared by the Cosmos family, whose blocks name the feed-forward layer ``ff`` or ``mlp``."""
    return {
        **{
            rf"^transformer_blocks\.(\d+)\.{attn}\.{proj}\.(.*)$": rf"transformer_blocks.\1.{attn}.{proj}.\2"
            for attn in ("attn1", "attn2")
            for proj in ("to_q", "to_k", "to_v", "to_out")
        },
        rf"^transformer_blocks\.(\d+)\.{ff}\.(.*)$": rf"transformer_blocks.\1.{ff}.\2",
    }


@dataclass
class CosmosArchConfig(DiTArchConfig):
    _fsdp_shard_conditions: list = field(default_factory=lambda: [is_transformer_blocks])
    param_names_mapping: dict = field(default_factory=_cosmos_param_names_mapping)
    lora_param_names_mapping: dict = field(default_factory=lambda: _cosmos_lora_param_names_mapping("ff"))

    # Cosmos-specific config parameters based on transformer_cosmos.py
    # Cosmos-specific config parameters based on transformer_cosmos.py
    # in_channels includes the condition_mask channel (16 latent + 1 cond = 17)
    in_channels: int = 17
    out_channels: int = 16
    num_attention_heads: int = 16
    attention_head_dim: int = 128
    num_layers: int = 28
    mlp_ratio: float = 4.0
    text_embed_dim: int = 1024
    adaln_lora_dim: int = 256
    max_size: tuple[int, int, int] = (128, 240, 240)
    patch_size: tuple[int, int, int] = (1, 2, 2)
    rope_scale: tuple[float, float, float] = (1.0, 3.0, 3.0)
    concat_padding_mask: bool = True
    extra_pos_embed_type: str | None = None
    qk_norm: str = "rms_norm"
    eps: float = 1e-6
    exclude_lora_layers: list[str] = field(default_factory=lambda: ["embedder"])

    def __post_init__(self):
        super().__post_init__()
        self.out_channels = self.out_channels or self.in_channels
        self.hidden_size = self.num_attention_heads * self.attention_head_dim
        self.num_channels_latents = self.in_channels


@dataclass
class CosmosVideoConfig(DiTConfig):
    arch_config: DiTArchConfig = field(default_factory=CosmosArchConfig)
    prefix: str = "Cosmos"
