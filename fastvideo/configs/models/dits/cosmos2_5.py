# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field

from fastvideo.configs.models.dits.base import DiTArchConfig, DiTConfig
from fastvideo.configs.models.dits.cosmos import _cosmos_lora_param_names_mapping, is_transformer_blocks


def _cosmos25_param_names_mapping() -> dict[str, str]:
    """Remove the official checkpoint's ``net.`` prefix and map its structure to FastVideo's.

    Two groups of official keys are not mapped and can be safely ignored: ``net.pos_embedder.*``, which
    Cosmos25RotaryPosEmbed.forward() computes, and ``net.accum_*`` (training metadata), skipped at load.
    """
    src, dst = r"^net\.blocks\.(\d+)", r"transformer_blocks.\1"
    mapping = {
        r"^net\.x_embedder\.proj\.1\.(.*)$": r"patch_embed.proj.\1",
        r"^net\.t_embedder\.1\.linear_1\.(.*)$": r"time_embed.t_embedder.linear_1.\1",
        r"^net\.t_embedder\.1\.linear_2\.(.*)$": r"time_embed.t_embedder.linear_2.\1",
        r"^net\.t_embedding_norm\.(.*)$": r"time_embed.norm.\1",
        r"^net\.crossattn_proj\.0\.weight$": r"crossattn_proj.0.weight",
        r"^net\.crossattn_proj\.0\.bias$": r"crossattn_proj.0.bias",
    }
    for attn, target in (("self_attn", "attn1"), ("cross_attn", "attn2")):
        for proj, name in (("q_proj", "to_q"), ("k_proj", "to_k"), ("v_proj", "to_v"), ("output_proj", "to_out")):
            mapping[rf"{src}\.{attn}\.{proj}\.(.*)$"] = rf"{dst}.{target}.{name}.\2"
        # _extra_state is internal PyTorch RMSNorm state, recomputed automatically.
        for leaf in ("weight", "_extra_state"):
            for axis in "qk":
                mapping[rf"{src}\.{attn}\.{axis}_norm\.{leaf}$"] = rf"{dst}.{target}.norm_{axis}.{leaf}"
    mapping[rf"{src}\.mlp\.layer1\.(.*)$"] = rf"{dst}.mlp.fc_in.\2"
    mapping[rf"{src}\.mlp\.layer2\.(.*)$"] = rf"{dst}.mlp.fc_out.\2"
    # The AdaLN-LoRA modulations sit at the block level, not inside the norm layers.
    parts = ("self_attn", "cross_attn", "mlp")
    for part in parts:
        for i in (1, 2):
            mapping[rf"{src}\.adaln_modulation_{part}\.{i}\.(.*)$"] = rf"{dst}.adaln_modulation_{part}.{i}.\2"
    for i, part in enumerate(parts, start=1):
        mapping[rf"{src}\.layer_norm_{part}\._extra_state$"] = rf"{dst}.norm{i}.norm._extra_state"
    mapping[r"^net\.final_layer\.linear\.(.*)$"] = r"final_layer.proj_out.\1"
    for i in (1, 2):
        mapping[rf"^net\.final_layer\.adaln_modulation\.{i}\.(.*)$"] = rf"final_layer.linear_{i}.\1"
    return mapping


@dataclass
class Cosmos25ArchConfig(DiTArchConfig):
    """Configuration for Cosmos 2.5 architecture (MiniTrainDIT)."""

    _fsdp_shard_conditions: list = field(default_factory=lambda: [is_transformer_blocks])
    param_names_mapping: dict = field(default_factory=_cosmos25_param_names_mapping)
    lora_param_names_mapping: dict = field(default_factory=lambda: _cosmos_lora_param_names_mapping("mlp"))

    in_channels: int = 16
    out_channels: int = 16
    num_attention_heads: int = 16
    attention_head_dim: int = 128  # 2048 / 16
    num_layers: int = 28
    mlp_ratio: float = 4.0
    text_embed_dim: int = 1024
    adaln_lora_dim: int = 256
    use_adaln_lora: bool = True
    max_size: tuple[int, int, int] = (128, 240, 240)
    patch_size: tuple[int, int, int] = (1, 2, 2)
    rope_scale: tuple[float, float, float] = (1.0, 3.0, 3.0)  # T, H, W scaling
    concat_padding_mask: bool = True
    extra_pos_embed_type: str | None = None  # "learnable" or None
    # Note: Official checkpoint has use_crossattn_projection=True with 100K-dim input from Qwen 7B.
    # When enabled, must provide 100,352-dim embeddings to match the projection layer in checkpoint.
    use_crossattn_projection: bool = False
    crossattn_proj_in_channels: int = 100352  # Qwen 7B embedding dimension
    rope_enable_fps_modulation: bool = True
    qk_norm: str = "rms_norm"
    eps: float = 1e-6
    exclude_lora_layers: list[str] = field(default_factory=lambda: ["embedder"])

    def __post_init__(self):
        super().__post_init__()
        self.out_channels = self.out_channels or self.in_channels
        self.hidden_size = self.num_attention_heads * self.attention_head_dim
        self.num_channels_latents = self.in_channels


@dataclass
class Cosmos25_14BArchConfig(Cosmos25ArchConfig):
    num_attention_heads: int = 40
    attention_head_dim: int = 128  # 5120 / 40
    num_layers: int = 36


@dataclass
class Cosmos25VideoConfig(DiTConfig):
    arch_config: DiTArchConfig = field(default_factory=Cosmos25ArchConfig)
    prefix: str = "Cosmos25"


@dataclass
class Cosmos25_14BVideoConfig(DiTConfig):
    arch_config: DiTArchConfig = field(default_factory=Cosmos25_14BArchConfig)
    prefix: str = "Cosmos25"
