# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field

from fastvideo.configs.models.dits.base import DiTArchConfig, DiTConfig
from fastvideo.configs.models.dits.cosmos import _cosmos_lora_param_names_mapping, is_transformer_blocks


def _gen3c_param_names_mapping() -> dict[str, str]:
    """Map the official GEN3C checkpoint's key names to FastVideo's.

    The official checkpoint uses nn.Sequential patterns like attn.to_q.0 (Linear) and attn.to_q.1 (RMSNorm). Its
    ``net.pos_embedder.*`` (computed dynamically), ``net.accum_*`` (training metadata) and ``logvar.*``
    (training-only module) keys are not mapped and can be safely ignored.
    """
    src, dst = r"^net\.blocks\.block(\d+)\.blocks", r"transformer_blocks.\1"
    mapping = {
        r"^net\.x_embedder\.proj\.1\.(.*)$": r"patch_embed.proj.\1",
        r"^net\.t_embedder\.0\.(.*)$": r"time_embed.time_proj.\1",
        r"^net\.t_embedder\.1\.linear_1\.(.*)$": r"time_embed.t_embedder.linear_1.\1",
        r"^net\.t_embedder\.1\.linear_2\.(.*)$": r"time_embed.t_embedder.linear_2.\1",
        r"^net\.augment_sigma_embedder\.0\.(.*)$": r"augment_sigma_embed.time_proj.\1",
        r"^net\.augment_sigma_embedder\.1\.linear_1\.(.*)$": r"augment_sigma_embed.t_embedder.linear_1.\1",
        r"^net\.augment_sigma_embedder\.1\.linear_2\.(.*)$": r"augment_sigma_embed.t_embedder.linear_2.\1",
        # "affline" is a typo in the official GEN3C checkpoint (should be "affine").
        r"^net\.affline_norm\.(.*)$": r"affine_norm.\1",
        r"^net\.extra_pos_embedder\.pos_emb_t$": r"learnable_pos_embed.pos_emb_t",
        r"^net\.extra_pos_embedder\.pos_emb_h$": r"learnable_pos_embed.pos_emb_h",
        r"^net\.extra_pos_embedder\.pos_emb_w$": r"learnable_pos_embed.pos_emb_w",
    }
    projections = ((r"to_q\.0", "to_q"), (r"to_q\.1", "norm_q"), (r"to_k\.0", "to_k"), (r"to_k\.1", "norm_k"),
                   (r"to_v\.0", "to_v"), (r"to_out\.0", "to_out"))
    for i, (target, part) in enumerate((("attn1", "self_attn"), ("attn2", "cross_attn"))):
        for official, name in projections:
            mapping[rf"{src}\.{i}\.block\.attn\.{official}\.(.*)$"] = rf"{dst}.{target}.{name}.\2"
        mapping[rf"{src}\.{i}\.adaLN_modulation\.(.*)$"] = rf"{dst}.adaln_modulation_{part}.\2"
    mapping |= {
        rf"{src}\.2\.block\.layer1\.(.*)$": rf"{dst}.mlp.fc_in.\2",
        rf"{src}\.2\.block\.layer2\.(.*)$": rf"{dst}.mlp.fc_out.\2",
        rf"{src}\.2\.adaLN_modulation\.(.*)$": rf"{dst}.adaln_modulation_mlp.\2",
        r"^net\.final_layer\.linear\.(.*)$": r"final_layer.proj_out.\1",
        r"^net\.final_layer\.adaLN_modulation\.(.*)$": r"final_layer.adaln_modulation.\1",
    }
    return mapping


@dataclass
class Gen3CArchConfig(DiTArchConfig):
    """Configuration for GEN3C architecture (VideoExtendGeneralDIT)."""

    _fsdp_shard_conditions: list = field(default_factory=lambda: [is_transformer_blocks])
    param_names_mapping: dict = field(default_factory=_gen3c_param_names_mapping)
    lora_param_names_mapping: dict = field(default_factory=lambda: _cosmos_lora_param_names_mapping("mlp"))

    # Base VAE latent channels
    in_channels: int = 16
    out_channels: int = 16
    # Channels per 3D cache buffer: 16 (warped frame latent) + 16 (warped mask latent)
    CHANNELS_PER_BUFFER: int = 32
    frame_buffer_max: int = 2
    # Attention configuration (7B model: 32 heads x 128 dim = 4096 hidden)
    num_attention_heads: int = 32
    attention_head_dim: int = 128  # 4096 / 32
    num_layers: int = 28
    mlp_ratio: float = 4.0
    text_embed_dim: int = 1024
    adaln_lora_dim: int = 256
    use_adaln_lora: bool = True
    # GEN3C-specific: augment sigma embedding for conditioning noise augmentation
    # Note: The official GEN3C-Cosmos-7B checkpoint was trained without this
    add_augment_sigma_embedding: bool = False
    max_size: tuple[int, int, int] = (128, 240, 240)  # T, H, W
    patch_size: tuple[int, int, int] = (1, 2, 2)
    rope_scale: tuple[float, float, float] = (2.0, 1.0, 1.0)  # T, H, W scaling
    # GEN3C uses learnable positional embeddings in addition to RoPE
    extra_pos_embed_type: str = "learnable"
    concat_padding_mask: bool = True
    # Cross-attention projection (not used in GEN3C 7B)
    use_crossattn_projection: bool = False
    rope_enable_fps_modulation: bool = True
    qk_norm: str = "rms_norm"
    eps: float = 1e-6
    affine_emb_norm: bool = True
    # Block format (THWBD for GEN3C compatibility)
    block_x_format: str = "THWBD"
    exclude_lora_layers: list[str] = field(default_factory=lambda: ["embedder"])

    def __post_init__(self):
        super().__post_init__()
        self.out_channels = self.out_channels or self.in_channels
        self.hidden_size = self.num_attention_heads * self.attention_head_dim
        self.num_channels_latents = self.in_channels

        self.buffer_channels = self.frame_buffer_max * self.CHANNELS_PER_BUFFER
        # VAE latent (in_channels) + condition_video_input_mask (1) + 3D cache buffers; build_patch_embed adds the
        # padding mask channel when concat_padding_mask=True.
        self.total_input_channels = self.in_channels + 1 + self.buffer_channels


@dataclass
class Gen3CVideoConfig(DiTConfig):
    arch_config: DiTArchConfig = field(default_factory=Gen3CArchConfig)
    prefix: str = "Gen3C"
