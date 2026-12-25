from dataclasses import dataclass, field

import torch
from fastvideo.configs.models.dits.lingbotworld import _wan_attention_rules
from fastvideo.configs.models.dits.matrixgame2 import MatrixGame2WanVideoArchConfig
from fastvideo.models.wan.config import WanVideoArchConfig, WanVideoConfig


def _is_transformer_block(param_name: str, module: torch.nn.Module) -> bool:
    return bool("blocks" in param_name and param_name.split(".")[-1].isdigit())


@dataclass
class MatrixGame3WanVideoArchConfig(WanVideoArchConfig):
    param_names_mapping: dict = field(
        default_factory=lambda: {
            r"^patch_embedding\.(weight|bias)$": r"patch_embedding.proj.\1",
            r"^patch_embedding_wancamctrl\.(.*)$": r"camera_patch_embedding.proj.\1",
            r"^time_embedding\.0\.(.*)$": r"condition_embedder.time_embedder.mlp.fc_in.\1",
            r"^time_embedding\.2\.(.*)$": r"condition_embedder.time_embedder.mlp.fc_out.\1",
            r"^time_projection\.1\.(.*)$": r"condition_embedder.time_modulation.linear.\1",
            r"^head\.head\.(.*)$": r"proj_out.\1",
            r"^head\.modulation$": r"scale_shift_table",
            **_wan_attention_rules("self_attn", ""),
            **_wan_attention_rules("cross_attn", "attn2."),
            r"^blocks\.(\d+)\.ffn\.0\.(.*)$": r"blocks.\1.ffn.fc_in.\2",
            r"^blocks\.(\d+)\.ffn\.2\.(.*)$": r"blocks.\1.ffn.fc_out.\2",
            r"^blocks\.(\d+)\.norm3\.(.*)$": r"blocks.\1.self_attn_residual_norm.norm.\2",
            r"^blocks\.(\d+)\.modulation$": r"blocks.\1.scale_shift_table",
        })
    patch_size: tuple[int, int, int] = (1, 2, 2)
    in_channels: int = 48
    out_channels: int = 48
    num_attention_heads: int = 24
    attention_head_dim: int = 128
    ffn_dim: int = 14336
    num_layers: int = 30
    text_len: int = 512
    image_dim: int = 0
    use_text_crossattn: bool = True
    use_memory: bool = True
    sigma_theta: float = 0.8
    camera_embed_in_channels: int = 1536
    action_config: dict = field(default_factory=lambda: MatrixGame2WanVideoArchConfig().action_config | {
        "img_hidden_size": 3072,
        "keyboard_dim_in": 6
    })


@dataclass
class MatrixGame3WanVideoConfig(WanVideoConfig):
    arch_config: MatrixGame3WanVideoArchConfig = field(default_factory=MatrixGame3WanVideoArchConfig)
    prefix: str = "Wan"
    _compile_conditions: list = field(default_factory=lambda: [_is_transformer_block])
