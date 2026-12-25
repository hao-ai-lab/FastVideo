# SPDX-License-Identifier: Apache-2.0
import math
import re
from dataclasses import dataclass, field

from fastvideo.configs.models.dits.base import DiTArchConfig, DiTConfig

_LTX2_BLOCK_RE = re.compile(r"(?:^|\.)transformer_blocks\.\d+$")
_LTX2_PREFIXES = (r"model\.diffusion_model\.", r"diffusion_model\.", r"model\.", "")


def is_ltx2_blocks(name: str, _module) -> bool:
    return _LTX2_BLOCK_RE.search(name) is not None


def _ltx2_base_param_mapping() -> dict[str, str]:
    return {rf"^{pfx}(.*)$": r"model.\1" for pfx in _LTX2_PREFIXES}


def _ltx2_gate_param_mapping() -> dict[str, str]:
    return {rf"^{pfx}(.*)\.to_gate_compress\.(.*)$": r"model.\1.to_gate_logits.\2" for pfx in _LTX2_PREFIXES}


@dataclass
class LTX2VideoArchConfig(DiTArchConfig):
    _fsdp_shard_conditions: list = field(default_factory=lambda: [is_ltx2_blocks])
    _compile_conditions: list = field(default_factory=lambda: [is_ltx2_blocks])
    param_names_mapping: dict = field(default_factory=_ltx2_base_param_mapping)
    reverse_param_names_mapping: dict = field(default_factory=dict)
    lora_param_names_mapping: dict = field(default_factory=dict)

    num_attention_heads: int = 32
    attention_head_dim: int = 128
    num_layers: int = 48
    cross_attention_dim: int = 4096
    caption_channels: int = 3840
    norm_eps: float = 1e-6
    attention_type: str = "default"
    rope_type: str = "split"
    double_precision_rope: bool = True
    cross_attention_adaln: bool = False
    caption_proj_before_connector: bool = False
    use_prompt_adaln_single: bool = True
    ff_bias: bool = True
    audio_ff_bias: bool = True
    use_keyframes_abs_pos_embedding: bool = False

    positional_embedding_theta: float = 10000.0
    positional_embedding_max_pos: list[int] = field(default_factory=lambda: [20, 2048, 2048])
    timestep_scale_multiplier: int = 1000
    use_middle_indices_grid: bool = True

    patch_size: tuple[int, int, int] = (1, 1, 1)
    num_channels_latents: int = 128
    in_channels: int | None = None
    out_channels: int | None = None

    audio_num_attention_heads: int = 32
    audio_attention_head_dim: int = 64
    audio_in_channels: int = 128
    audio_out_channels: int = 128
    audio_cross_attention_dim: int = 2048
    audio_positional_embedding_max_pos: list[int] = field(default_factory=lambda: [20])
    av_ca_timestep_scale_multiplier: int = 1
    apply_gated_attention: bool = False

    caption_projection_first_linear: bool = True
    caption_proj_input_norm: bool = True
    caption_projection_second_linear: bool = True
    connector_num_attention_heads: int = 30
    connector_attention_head_dim: int = 128
    connector_num_layers: int = 2
    audio_connector_num_attention_heads: int = 30
    audio_connector_attention_head_dim: int = 128
    audio_connector_num_layers: int = 2

    stg_block_idx: int | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.in_channels is None:
            self.in_channels = self.num_channels_latents * math.prod(self.patch_size)
        if self.out_channels is None:
            self.out_channels = self.in_channels
        if self.stg_block_idx is None:
            self.stg_block_idx = 28 if self.caption_proj_before_connector else 29
        if self.apply_gated_attention:
            # First-match-wins: prepend gated rename rules ahead of generic prefix stripping.
            self.param_names_mapping = {**_ltx2_gate_param_mapping(), **self.param_names_mapping}


@dataclass
class LTX2VideoConfig(DiTConfig):
    arch_config: DiTArchConfig = field(default_factory=LTX2VideoArchConfig)
    prefix: str = "ltx2"
