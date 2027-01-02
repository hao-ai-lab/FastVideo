# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field

from fastvideo.configs.models.dits.base import DiTArchConfig, DiTConfig
from fastvideo.platforms import AttentionBackendEnum


def _is_kandinsky_s2v_transformer_block(n: str, m) -> bool:
    return ("text_transformer_blocks" in n or "audio_transformer_blocks" in n
            or "visual_transformer_blocks" in n) and n.split(".")[-1].isdigit()


@dataclass
class KandinskyS2VArchConfig(DiTArchConfig):
    _fsdp_shard_conditions: list = field(default_factory=lambda: [_is_kandinsky_s2v_transformer_block])

    # Dense attention only: the checkpoints were trained without NABLA, and the
    # speech cross-attention is masked block-diagonal attention (see the model file).
    _supported_attention_backends: tuple[AttentionBackendEnum, ...] = (
        AttentionBackendEnum.FLASH_ATTN,
        AttentionBackendEnum.TORCH_SDPA,
    )

    # The published checkpoints keep the training parameter names, and so does
    # the native model: no remapping.
    param_names_mapping: dict = field(default_factory=dict)
    reverse_param_names_mapping: dict = field(default_factory=dict)

    # Diffusers KandinskyS2VTransformer3DModel config fields (mirror
    # transformer/config.json 1:1). Defaults are Lite's.
    in_visual_dim: int = 16
    # 16 for a base checkpoint; the pi-Flow distilled head is widened n_grid
    # times (80 = 16 x 5), and the scheduler splits the grid.
    out_visual_dim: int = 16
    in_text_dim: int = 3584
    in_text_dim2: int = 768
    in_audio_dim: int = 3584
    time_dim: int = 512
    patch_size: tuple[int, int, int] = (1, 2, 2)
    # FramePack memory window, in latent frames, at the 4x / 2x / 1x scales.
    frame_buckets: tuple[int, int, int] = (2, 4, 24)
    enable_framepack: bool = True
    # Temporal RoPE index the reference frame is pinned to.
    index_rope_ref_image: int = 40
    patch_proj1x_coef: tuple[int, int, int] = (1, 1, 1)
    patch_proj2x_coef: tuple[int, int, int] = (2, 2, 2)
    patch_proj4x_coef: tuple[int, int, int] = (4, 4, 4)
    model_dim: int = 1792
    ff_dim: int = 7168
    num_text_blocks: int = 2
    num_audio_blocks: int = 2
    num_visual_blocks: int = 32
    axes_dims: tuple[int, int, int] = (16, 24, 24)
    # Visual blocks that carry the frame-aligned speech cross-attention.
    audio_inject_layers: tuple[int, ...] = ()
    text_rope_max_pos: int = 4096

    def __post_init__(self):
        super().__post_init__()
        head_dim = sum(self.axes_dims)
        if self.model_dim % head_dim != 0:
            raise ValueError(f"model_dim ({self.model_dim}) must be divisible by head_dim ({head_dim})")
        if self.patch_size[0] != 1:
            raise ValueError(f"temporal patch size must be 1, got {self.patch_size[0]}")
        self.hidden_size = self.model_dim
        self.num_attention_heads = self.model_dim // head_dim
        self.in_channels = self.in_visual_dim
        self.out_channels = self.out_visual_dim
        self.num_channels_latents = self.in_visual_dim


@dataclass
class KandinskyS2VConfig(DiTConfig):
    arch_config: DiTArchConfig = field(default_factory=KandinskyS2VArchConfig)
    prefix: str = "KandinskyS2V"
