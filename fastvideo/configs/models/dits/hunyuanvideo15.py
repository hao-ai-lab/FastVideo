# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field

from fastvideo.configs.models.dits.base import DiTArchConfig, DiTConfig
from fastvideo.configs.models.dits.hunyuanvideo import (_CONTEXT_EMBEDDER_MAPPING, _DOUBLE_BLOCKS_MAPPING,
                                                        _FINAL_LAYER_MAPPING, _REFINER_BLOCK, is_refiner_block,
                                                        is_txt_in)


def is_double_block(n: str, m) -> bool:
    return "double_blocks" in n and str.isdigit(n.split(".")[-1])


@dataclass
class HunyuanVideo15ArchConfig(DiTArchConfig):
    _fsdp_shard_conditions: list = field(default_factory=lambda: [is_double_block, is_refiner_block])
    _compile_conditions: list = field(default_factory=lambda: [is_double_block, is_refiner_block, is_txt_in])
    param_names_mapping: dict = field(
        default_factory=lambda: {
            **_CONTEXT_EMBEDDER_MAPPING,
            rf"^{_REFINER_BLOCK}\.self_attn_qkv\.(.*)$": r"txt_in.refiner_blocks.\1.self_attn_qkv.\2",
            r"^context_embedder_2\.(.*)$": r"txt_in_2.\1",
            r"^x_embedder\.proj\.(.*)$": r"img_in.proj.\1",
            r"^time_embed\.timestep_embedder\.linear_1\.(.*)$": r"time_in.timestep_embedder.mlp.fc_in.\1",
            r"^time_embed\.timestep_embedder\.linear_2\.(.*)$": r"time_in.timestep_embedder.mlp.fc_out.\1",
            r"^time_embed\.timestep_embedder_r\.linear_1\.(.*)$": r"time_in.timestep_embedder_r.mlp.fc_in.\1",
            r"^time_embed\.timestep_embedder_r\.linear_2\.(.*)$": r"time_in.timestep_embedder_r.mlp.fc_out.\1",
            **_DOUBLE_BLOCKS_MAPPING,
            **_FINAL_LAYER_MAPPING,
        })
    # Reverse mapping for saving checkpoints: custom -> hf
    reverse_param_names_mapping: dict = field(default_factory=lambda: {})

    in_channels: int = 65
    out_channels: int = 32
    num_attention_heads: int = 16
    attention_head_dim: int = 128
    num_layers: int = 54
    num_refiner_layers: int = 2
    mlp_ratio: float = 4.0
    patch_size: int = 1
    patch_size_t: int = 1
    qk_norm: str = "rms_norm"
    text_embed_dim: int = 3584
    text_embed_2_dim: int = 1472
    image_embed_dim: int = 1152
    rope_theta: float = 256.0
    rope_axes_dim: tuple[int, ...] = (16, 56, 56)
    target_size: int = 640
    task_type: str = "i2v"
    use_meanflow: bool = False
    exclude_lora_layers: list[str] = field(default_factory=lambda: ["img_in", "txt_in", "time_in", "vector_in"])

    def __post_init__(self):
        super().__post_init__()
        self.hidden_size: int = self.attention_head_dim * self.num_attention_heads
        self.num_channels_latents: int = self.out_channels


@dataclass
class HunyuanVideo15Config(DiTConfig):
    arch_config: DiTArchConfig = field(default_factory=HunyuanVideo15ArchConfig)

    prefix: str = "Hunyuan15"
