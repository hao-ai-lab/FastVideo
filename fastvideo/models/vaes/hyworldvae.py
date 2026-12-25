# SPDX-License-Identifier: Apache-2.0
# Adapted from diffusers and HY-WorldPlay

# Copyright 2025 The Hunyuan Team and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import List, Optional

import torch
import torch.nn as nn
from einops import rearrange

from fastvideo.configs.models.vaes import Hunyuan15VAEConfig
from fastvideo.models.vaes.common import ParallelTiledVAE
from fastvideo.models.vaes.hunyuan15vae import (
    CACHE_T,  # noqa: F401 - re-exported
    FeatCache,
    FeatIdx,
    HunyuanVideo15AttnBlock as HYWorldAttnBlock,  # noqa: F401 - re-exported
    HunyuanVideo15CausalConv3d as HYWorldCausalConv3d,
    HunyuanVideo15Decoder3D,
    HunyuanVideo15DownBlock3D,
    HunyuanVideo15Downsample,
    HunyuanVideo15Encoder3D,
    HunyuanVideo15MidBlock,
    HunyuanVideo15ResnetBlock,
    HunyuanVideo15RMS_norm as HYWorldRMS_norm,  # noqa: F401 - re-exported
    HunyuanVideo15UpBlock3D,
    HunyuanVideo15Upsample,
    cached_conv,
)

# The blocks are the HunyuanVideo-1.5 ones run with their temporal feature cache. They differ in the name of the resnet
# shortcut and in how a chunk (instead of a whole video, whose first frame is special) is resampled in time.


class HYWorldUpsample(HunyuanVideo15Upsample):

    def forward(self,
                x: torch.Tensor,
                feat_cache: FeatCache = None,
                feat_idx: FeatIdx = None,
                first_chunk: bool = False) -> torch.Tensor:
        if self.add_temporal_upsample and not first_chunk and feat_cache is None and x.shape[2] <= 1:
            # A single frame that is not marked as the first chunk is also upsampled in time.
            return self._upsample_next_frames(self.conv(x), x)
        return super().forward(x, feat_cache, feat_idx, first_chunk)


class HYWorldDownsample(HunyuanVideo15Downsample):

    @staticmethod
    def _dcae_downsample_rearrange(tensor, r1=1, r2=2, r3=2):
        # einops, so that a size that does not divide evenly raises EinopsError naming the axis length
        return rearrange(tensor, "b c (f r1) (h r2) (w r3) -> b (r1 r2 r3 c) f h w", r1=r1, r2=r2, r3=r3)

    def forward(self, x: torch.Tensor, feat_cache: FeatCache = None, feat_idx: FeatIdx = None) -> torch.Tensor:
        h = cached_conv(self.conv, x, feat_cache, feat_idx)
        if self.add_temporal_downsample and x.shape[2] == 1:
            return self._downsample_first_frame(h, x)
        return self._downsample(h, x, r1=2 if self.add_temporal_downsample else 1)


class HYWorldResnetBlock(HunyuanVideo15ResnetBlock):
    shortcut_name = "nin_shortcut"


class HYWorldMidBlock(HunyuanVideo15MidBlock):
    resnet_class = HYWorldResnetBlock


class HYWorldDownBlock3D(HunyuanVideo15DownBlock3D):
    resnet_class = HYWorldResnetBlock
    downsample_class = HYWorldDownsample


class HYWorldUpBlock3D(HunyuanVideo15UpBlock3D):
    resnet_class = HYWorldResnetBlock
    upsample_class = HYWorldUpsample


class HYWorldEncoder3D(HunyuanVideo15Encoder3D):
    down_block_class = HYWorldDownBlock3D
    mid_block_class = HYWorldMidBlock


class HYWorldDecoder3D(HunyuanVideo15Decoder3D):
    up_block_class = HYWorldUpBlock3D
    mid_block_class = HYWorldMidBlock


class AutoencoderKLHYWorld(nn.Module, ParallelTiledVAE):
    r"""
    A VAE model with KL loss for encoding videos into latents and decoding latent representations into videos.
    Revised from HunyuanVideo-1.5 with temporal caching support for HY-WorldPlay integration.
    """

    _supports_gradient_checkpointing = True

    def __init__(
            self,
            config: Hunyuan15VAEConfig,  # HYWorld use the same VAE architecture as HunyuanVideo-1.5
    ) -> None:
        nn.Module.__init__(self)
        ParallelTiledVAE.__init__(self, config)

        self.encoder: Optional[HYWorldEncoder3D] = None
        self.decoder: Optional[HYWorldDecoder3D] = None

        if config.load_encoder:
            self.encoder = HYWorldEncoder3D(
                in_channels=config.in_channels,
                out_channels=config.latent_channels * 2,
                block_out_channels=config.block_out_channels,
                layers_per_block=config.layers_per_block,
                temporal_compression_ratio=config.temporal_compression_ratio,
                spatial_compression_ratio=config.spatial_compression_ratio,
                downsample_match_channel=config.downsample_match_channel,
            )

        if config.load_decoder:
            self.decoder = HYWorldDecoder3D(
                in_channels=config.latent_channels,
                out_channels=config.out_channels,
                block_out_channels=list(reversed(config.block_out_channels)),
                layers_per_block=config.layers_per_block,
                temporal_compression_ratio=config.temporal_compression_ratio,
                spatial_compression_ratio=config.spatial_compression_ratio,
                upsample_match_channel=config.upsample_match_channel,
            )

        # TODO: Add spatial tiling.
        self.use_tiling = False

        # The minimal tile height and width for spatial tiling to be used
        self.tile_sample_min_height = 256
        self.tile_sample_min_width = 256
        self.tile_sample_min_num_frames = 2000  # Fill in a random large number, as hy1.5 vae does not use temporal tiling

        # Cache-related attributes (initialized in clear_cache)
        self._conv_num: int = 0
        self._conv_idx: List[int] = [0]
        self._feat_map: List[Optional[torch.Tensor]] = []
        self._enc_conv_num: int = 0
        self._enc_conv_idx: List[int] = [0]
        self._enc_feat_map: List[Optional[torch.Tensor]] = []

        # Precompute and cache conv counts for encoder and decoder for clear_cache speedup
        self._cached_conv_counts = {
            name: sum(isinstance(m, HYWorldCausalConv3d) for m in codec.modules()) if codec is not None else 0
            for name, codec in (("decoder", self.decoder), ("encoder", self.encoder))
        }

    def clear_cache(self) -> None:
        """
        Reset the feature cache; must run before every new encode/decode sequence.
        """
        # Cache for decoder
        self._conv_num = self._cached_conv_counts["decoder"]
        self._conv_idx = [0]
        self._feat_map = [None] * self._conv_num

        # Cache for encoder
        self._enc_conv_num = self._cached_conv_counts["encoder"]
        self._enc_conv_idx = [0]
        self._enc_feat_map = [None] * self._enc_conv_num

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode the first frame alone, then groups of 4 frames, keeping the temporal context in the feature cache. This
        matches the HY-WorldPlay behavior for memory-efficient long video encoding.
        """
        assert self.encoder is not None, "Encoder not loaded"
        _, _, num_frame, _, _ = x.shape

        self.clear_cache()
        outs = []
        for i in range(1 + (num_frame - 1) // 4):
            self._enc_conv_idx = [0]
            chunk = x[:, :, :1, :, :] if i == 0 else x[:, :, 1 + 4 * (i - 1):1 + 4 * i, :, :]
            outs.append(self.encoder(chunk, feat_cache=self._enc_feat_map, feat_idx=self._enc_conv_idx))
        self.clear_cache()
        return torch.cat(outs, dim=2)

    def _decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode one latent frame at a time, keeping the temporal context in the feature cache. This matches the
        HY-WorldPlay behavior for memory-efficient long video decoding.
        """
        assert self.decoder is not None, "Decoder not loaded"
        _, _, num_frame, _, _ = z.shape

        self.clear_cache()
        outs = []
        for i in range(num_frame):
            self._conv_idx = [0]
            outs.append(
                self.decoder(z[:, :, i:i + 1, :, :],
                             feat_cache=self._feat_map,
                             feat_idx=self._conv_idx,
                             first_chunk=i == 0))
        self.clear_cache()
        return torch.cat(outs, dim=2)

    def forward(
        self,
        sample: torch.Tensor,
        sample_posterior: bool = False,
        return_dict: bool = True,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        # encode() and decode() use temporal caching by default (via _encode and _decode)
        posterior = self.encode(sample)
        z = posterior.sample(generator=generator) if sample_posterior else posterior.mode()
        return self.decode(z)


# Entry point for model registry
EntryClass = AutoencoderKLHYWorld
