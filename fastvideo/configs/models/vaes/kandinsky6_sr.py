# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field
from typing import Any

from fastvideo.configs.models.vaes.base import VAEArchConfig, VAEConfig

_SHARED_KVAE_ATTRS = (
    "num_res_blocks",
    "z_channels",
    "temporal_compress_times",
    "temporal_compress_start_level",
    "norm_type",
    "padding_mode",
)


@dataclass
class Kandinsky6SRVAEArchConfig(VAEArchConfig):
    vae_type: str = "video-kvae"
    encoder_config: dict[str, Any] = field(default_factory=dict)
    decoder_config: dict[str, Any] = field(default_factory=dict)
    scaling_factor: float = 1.0
    spatial_factor: int = 16
    temporal_factor: int = 4

    in_channels: int | None = None
    out_channels: int | None = None
    z_channels: int | None = None
    ch: int | None = None
    ch_mult: list[float] | None = None
    decoder_ch: int | None = None
    decoder_ch_mult: list[float] | None = None
    num_res_blocks: int | None = None
    padding_mode: str | None = None
    temporal_compress_times: int | None = None
    temporal_compress_start_level: int | None = None
    norm_type: str | None = None
    double_z: bool | None = None
    downsample_version: int | None = None
    fix_pxs: bool | None = None

    def __post_init__(self) -> None:
        if self.vae_type != "video-kvae":
            raise ValueError(f"Kandinsky6SRVAE supports only 'video-kvae', got {self.vae_type!r}")
        self.spatial_compression_ratio = int(self.spatial_factor)
        self.temporal_compression_ratio = int(self.temporal_factor)

        if not self.encoder_config and not self.decoder_config and self.ch is not None:
            common = {attr: getattr(self, attr) for attr in _SHARED_KVAE_ATTRS}
            self.encoder_config = {
                **common,
                "ch": self.ch,
                "ch_mult": self.ch_mult,
                "in_channels": self.in_channels,
                "double_z": self.double_z,
                "downsample_version": self.downsample_version,
                "fix_pxs": self.fix_pxs,
            }
            self.decoder_config = {
                **common,
                "ch": self.decoder_ch,
                "ch_mult": self.decoder_ch_mult,
                "out_ch": self.out_channels,
            }


@dataclass
class Kandinsky6SRVAEConfig(VAEConfig):
    arch_config: VAEArchConfig = field(default_factory=Kandinsky6SRVAEArchConfig)
    use_tiling: bool = False
    use_temporal_tiling: bool = False
    use_parallel_tiling: bool = False
