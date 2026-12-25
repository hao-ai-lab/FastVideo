"""Cosmos 2.5 (Wan2.1-style) VAE config and checkpoint-key mapping."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import torch

from fastvideo.configs.models.vaes.base import VAEArchConfig, VAEConfig
from fastvideo.configs.models.vaes.cosmosvae import CosmosVAEArchConfig


def _layer_keys(gammas: dict[str, str], layers: dict[str, str]) -> dict[str, str]:
    """Official -> FastVideo keys inside one block: norms hold a ``gamma``, layers a ``weight`` and a ``bias``."""
    return {
        f"{src}.gamma": f"{dst}.gamma"
        for src, dst in gammas.items()
    } | {
        f"{src}.{leaf}": f"{dst}.{leaf}"
        for src, dst in layers.items()
        for leaf in ("weight", "bias")
    }


_QUANT_KEYS = _layer_keys({}, {"conv1": "quant_conv", "conv2": "post_quant_conv"})
# The keys below follow an ``encoder.`` or ``decoder.`` prefix.
_SIDE_KEYS = _layer_keys({"head.0": "norm_out"}, {"conv1": "conv_in", "head.2": "conv_out"})
_RESIDUAL_KEYS = _layer_keys({
    "residual.0": "norm1",
    "residual.3": "norm2"
}, {
    "residual.2": "conv1",
    "residual.6": "conv2",
    "shortcut": "conv_shortcut"
})
_ATTENTION_KEYS = _layer_keys({"norm": "norm"}, {"to_qkv": "to_qkv", "proj": "proj"})
_RESAMPLE_KEYS = _layer_keys({}, {"resample.1": "resample.1", "time_conv": "time_conv"})
_MIDDLE_BLOCKS = {
    "0": ("resnets.0", _RESIDUAL_KEYS),
    "1": ("attentions.0", _ATTENTION_KEYS),
    "2": ("resnets.1", _RESIDUAL_KEYS)
}


@dataclass
class Cosmos25VAEArchConfig(VAEArchConfig):
    _name_or_path: str = ""
    base_dim: int = 96
    decoder_base_dim: int | None = None
    z_dim: int = 16
    dim_mult: tuple[int, ...] = (1, 2, 4, 4)
    num_res_blocks: int = 2
    attn_scales: tuple[float, ...] = ()
    temperal_downsample: tuple[bool, ...] = (False, True, True)
    dropout: float = 0.0
    is_residual: bool = False
    in_channels: int = 3
    out_channels: int = 3
    patch_size: int | None = None
    scale_factor_temporal: int = 4
    scale_factor_spatial: int = 8
    clip_output: bool = True
    latents_mean: tuple[float, ...] = CosmosVAEArchConfig.latents_mean
    latents_std: tuple[float, ...] = CosmosVAEArchConfig.latents_std

    # Simple 1:1 renames. More complex decoder remapping is handled by
    # `map_official_key()`.
    param_names_mapping: dict[str, str] = field(
        default_factory=lambda: {
            r"^conv1\.(.*)$": r"quant_conv.\1",
            r"^conv2\.(.*)$": r"post_quant_conv.\1",
            r"^encoder\.conv1\.(.*)$": r"encoder.conv_in.\1",
            r"^decoder\.conv1\.(.*)$": r"decoder.conv_in.\1",
            r"^encoder\.head\.0\.gamma$": r"encoder.norm_out.gamma",
            r"^encoder\.head\.2\.(.*)$": r"encoder.conv_out.\1",
            r"^decoder\.head\.0\.gamma$": r"decoder.norm_out.gamma",
            r"^decoder\.head\.2\.(.*)$": r"decoder.conv_out.\1",
        })

    @staticmethod
    def map_official_key(key: str) -> str | None:
        """Map a single official checkpoint key into FastVideo key space; None for a key it does not have."""
        if key in _QUANT_KEYS:
            return _QUANT_KEYS[key]
        side, _, rest = key.partition(".")
        if side not in ("encoder", "decoder"):
            return None
        if rest in _SIDE_KEYS:
            return f"{side}.{_SIDE_KEYS[rest]}"
        match = re.match(r"^(middle|downsamples|upsamples)\.(\d+)\.(.*)$", rest)
        if match is None:
            return None
        group, index, sub = match.groups()

        if group == "middle" and index in _MIDDLE_BLOCKS:
            name, keys = _MIDDLE_BLOCKS[index]
            block = f"mid_block.{name}"
        elif (side, group) == ("encoder", "downsamples"):
            block, keys = f"down_blocks.{int(index)}", _RESIDUAL_KEYS | _RESAMPLE_KEYS
        elif (side, group) == ("decoder", "upsamples") and int(index) < 15:
            # Each up block is three resnets followed by an upsampler, which the last block lacks.
            up_block, layer = divmod(int(index), 4)
            name, keys = ("upsamplers.0", _RESAMPLE_KEYS) if layer == 3 else (f"resnets.{layer}", _RESIDUAL_KEYS)
            block = f"up_blocks.{up_block}.{name}"
        else:
            return None
        return f"{side}.{block}.{keys[sub]}" if sub in keys else None

    def __post_init__(self):
        self.scaling_factor: torch.Tensor = 1.0 / torch.tensor(self.latents_std).view(1, self.z_dim, 1, 1, 1)
        self.shift_factor: torch.Tensor = torch.tensor(self.latents_mean).view(1, self.z_dim, 1, 1, 1)
        self.temporal_compression_ratio = self.scale_factor_temporal
        self.spatial_compression_ratio = self.scale_factor_spatial


@dataclass
class Cosmos25VAEConfig(VAEConfig):
    """Cosmos2.5 VAE config."""

    arch_config: Cosmos25VAEArchConfig = field(default_factory=Cosmos25VAEArchConfig)
    use_feature_cache: bool = True
    use_tiling: bool = False
    use_temporal_tiling: bool = False
    use_parallel_tiling: bool = False

    def __post_init__(self):
        self.blend_num_frames = (self.tile_sample_min_num_frames - self.tile_sample_stride_num_frames) * 2
