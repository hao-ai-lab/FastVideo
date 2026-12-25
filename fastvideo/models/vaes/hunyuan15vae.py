# SPDX-License-Identifier: Apache-2.0
# Adapted from diffusers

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

from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fastvideo.layers.activation import get_act_fn
from fastvideo.configs.models.vaes import Hunyuan15VAEConfig
from fastvideo.models.vaes.common import ParallelTiledVAE

# Number of frames the temporal feature cache keeps per causal conv
CACHE_T = 2

FeatCache = Optional[List[Optional[torch.Tensor]]]
FeatIdx = Optional[List[int]]

# `feat_cache` / `feat_idx` let a causal video be processed in chunks: every causal conv takes the slot
# `feat_cache[feat_idx[0]]`, reads the last input frames of the previous chunk from it instead of padding, stores its
# own last frames there and advances the index. HunyuanVideo-1.5 runs without a cache, `hyworldvae.py` uses it.


def cached_conv(conv: nn.Module, x: torch.Tensor, feat_cache: FeatCache, feat_idx: FeatIdx) -> torch.Tensor:
    if feat_cache is None or feat_idx is None:
        return conv(x)
    idx = feat_idx[0]
    cache_x = x[:, :, -CACHE_T:, :, :].clone()
    if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
        # The chunk is shorter than the cache, so keep the last frame of the previous chunk as well.
        cache_x = torch.cat([feat_cache[idx][:, :, -1:, :, :].to(cache_x.device), cache_x], dim=2)
    x = conv(x, feat_cache[idx])
    feat_cache[idx] = cache_x
    feat_idx[0] += 1
    return x


def run_block(owner: nn.Module, block: nn.Module, x: torch.Tensor, *cache_args) -> torch.Tensor:
    """Run `block`, through `owner`'s gradient checkpointing (which bypasses the cache) when enabled."""
    if torch.is_grad_enabled() and owner.gradient_checkpointing:
        return owner._gradient_checkpointing_func(block, x)
    return block(x, *cache_args)


class HunyuanVideo15CausalConv3d(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int, int]] = 3,
        stride: Union[int, Tuple[int, int, int]] = 1,
        padding: Union[int, Tuple[int, int, int]] = 0,
        dilation: Union[int, Tuple[int, int, int]] = 1,
        bias: bool = True,
        pad_mode: str = "replicate",
    ) -> None:
        super().__init__()

        kernel_size = (kernel_size, kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size

        self.pad_mode = pad_mode
        # F.pad order (W_left, W_right, H_left, H_right, T_left, T_right); no future padding, as the conv is causal
        self.time_causal_padding = (
            kernel_size[0] // 2,
            kernel_size[0] // 2,
            kernel_size[1] // 2,
            kernel_size[1] // 2,
            kernel_size[2] - 1,
            0,
        )

        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding, dilation, bias=bias)

    def forward(self, hidden_states: torch.Tensor, cache_x: Optional[torch.Tensor] = None) -> torch.Tensor:
        padding = list(self.time_causal_padding)
        if cache_x is not None and padding[4] > 0:
            # Cached frames of the previous chunk take the place of the temporal padding.
            hidden_states = torch.cat([cache_x.to(hidden_states.device), hidden_states], dim=2)
            padding[4] -= cache_x.shape[2]
        hidden_states = F.pad(hidden_states, padding, mode=self.pad_mode)
        return self.conv(hidden_states)


class HunyuanVideo15RMS_norm(nn.Module):
    r"""
    A custom RMS normalization layer.

    Args:
        dim (int): The number of dimensions to normalize over.
        channel_first (bool, optional): Whether the input tensor has channels as the first dimension.
            Default is True.
        images (bool, optional): Whether the input represents image data. Default is True.
        bias (bool, optional): Whether to include a learnable bias term. Default is False.
    """

    def __init__(self, dim: int, channel_first: bool = True, images: bool = True, bias: bool = False) -> None:
        super().__init__()
        shape = (dim, *((1, 1) if images else (1, 1, 1))) if channel_first else (dim, )
        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.0

    def forward(self, x):
        return F.normalize(x, dim=(1 if self.channel_first else -1)) * self.scale * self.gamma + self.bias


class HunyuanVideo15AttnBlock(nn.Module):

    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

        self.norm = HunyuanVideo15RMS_norm(in_channels, images=False)

        self.to_q = nn.Conv3d(in_channels, in_channels, kernel_size=1)
        self.to_k = nn.Conv3d(in_channels, in_channels, kernel_size=1)
        self.to_v = nn.Conv3d(in_channels, in_channels, kernel_size=1)
        self.proj_out = nn.Conv3d(in_channels, in_channels, kernel_size=1)

    @staticmethod
    def prepare_causal_attention_mask(n_frame: int, n_hw: int, dtype, device, batch_size: int = None):
        """Mask of `n_frame` * `n_hw` tokens (expanded to `batch_size` if set) hiding the frames after a token's own."""
        seq_len = n_frame * n_hw
        mask = torch.full((seq_len, seq_len), float("-inf"), dtype=dtype, device=device)
        for i in range(n_frame):
            mask[i * n_hw:(i + 1) * n_hw, :(i + 1) * n_hw] = 0
        return mask if batch_size is None else mask.unsqueeze(0).expand(batch_size, -1, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = self.norm(x)
        batch_size, channels, frames, height, width = x.shape
        query, key, value = (
            proj(x).reshape(batch_size, channels, -1).permute(0, 2, 1).unsqueeze(1).contiguous()
            for proj in (self.to_q, self.to_k, self.to_v))
        attention_mask = self.prepare_causal_attention_mask(frames,
                                                            height * width,
                                                            query.dtype,
                                                            query.device,
                                                            batch_size=batch_size)
        x = F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask)
        x = x.squeeze(1).reshape(batch_size, frames, height, width, channels).permute(0, 4, 1, 2, 3)
        return self.proj_out(x) + identity


class HunyuanVideo15Upsample(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, add_temporal_upsample: bool = True):
        super().__init__()
        factor = 2 * 2 * 2 if add_temporal_upsample else 1 * 2 * 2
        self.conv = HunyuanVideo15CausalConv3d(in_channels, out_channels * factor, kernel_size=3)

        self.add_temporal_upsample = add_temporal_upsample
        self.repeats = factor * out_channels // in_channels

    @staticmethod
    def _dcae_upsample_rearrange(tensor, r1=1, r2=2, r3=2):
        """
        Convert (b, r1*r2*r3*c, f, h, w) -> (b, c, r1*f, r2*h, r3*w)
        """
        b, packed_c, f, h, w = tensor.shape
        factor = r1 * r2 * r3
        c = packed_c // factor

        tensor = tensor.view(b, r1, r2, r3, c, f, h, w).permute(0, 4, 5, 1, 6, 2, 7, 3)
        return tensor.reshape(b, c, f * r1, h * r2, w * r3)

    def _upsample_first_frame(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """The first causal frame is only upsampled spatially, so half of the channels are enough."""
        h = self._dcae_upsample_rearrange(h)
        shortcut = self._dcae_upsample_rearrange(x).repeat_interleave(repeats=self.repeats // 2, dim=1)
        return h[:, :h.shape[1] // 2] + shortcut

    def _upsample_next_frames(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        shortcut = self._dcae_upsample_rearrange(x, r1=2).repeat_interleave(repeats=self.repeats, dim=1)
        return self._dcae_upsample_rearrange(h, r1=2) + shortcut

    def forward(self,
                x: torch.Tensor,
                feat_cache: FeatCache = None,
                feat_idx: FeatIdx = None,
                first_chunk: bool = False) -> torch.Tensor:
        h = cached_conv(self.conv, x, feat_cache, feat_idx)
        if not self.add_temporal_upsample:
            shortcut = self._dcae_upsample_rearrange(x.repeat_interleave(repeats=self.repeats, dim=1))
            return self._dcae_upsample_rearrange(h) + shortcut
        if first_chunk:
            return self._upsample_first_frame(h, x)
        if feat_cache is not None:
            return self._upsample_next_frames(h, x)
        first = self._upsample_first_frame(h[:, :, :1, :, :], x[:, :, :1, :, :])
        return torch.cat([first, self._upsample_next_frames(h[:, :, 1:, :, :], x[:, :, 1:, :, :])], dim=2)


class HunyuanVideo15Downsample(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, add_temporal_downsample: bool = True):
        super().__init__()
        factor = 2 * 2 * 2 if add_temporal_downsample else 1 * 2 * 2
        self.conv = HunyuanVideo15CausalConv3d(in_channels, out_channels // factor, kernel_size=3)

        self.add_temporal_downsample = add_temporal_downsample
        self.group_size = factor * in_channels // out_channels

    @staticmethod
    def _dcae_downsample_rearrange(tensor, r1=1, r2=2, r3=2):
        """
        Convert (b, c, r1*f, r2*h, r3*w) -> (b, r1*r2*r3*c, f, h, w)

        This packs spatial/temporal dimensions into channels (opposite of upsample)
        """
        b, c, packed_f, packed_h, packed_w = tensor.shape
        f, h, w = packed_f // r1, packed_h // r2, packed_w // r3

        tensor = tensor.view(b, c, f, r1, h, r2, w, r3).permute(0, 3, 5, 7, 1, 2, 4, 6)
        return tensor.reshape(b, r1 * r2 * r3 * c, f, h, w)

    def _downsample(self, h: torch.Tensor, x: torch.Tensor, r1: int) -> torch.Tensor:
        h = self._dcae_downsample_rearrange(h, r1=r1)
        return h + self._dcae_downsample_rearrange(x, r1=r1).unflatten(1, (h.shape[1], self.group_size)).mean(dim=2)

    def _downsample_first_frame(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """The first causal frame is only downsampled spatially, so its channels are repeated."""
        h = self._dcae_downsample_rearrange(h)
        h = torch.cat([h, h], dim=1)
        return h + self._dcae_downsample_rearrange(x).unflatten(1, (h.shape[1], self.group_size // 2)).mean(dim=2)

    def forward(self, x: torch.Tensor, feat_cache: FeatCache = None, feat_idx: FeatIdx = None) -> torch.Tensor:
        h = cached_conv(self.conv, x, feat_cache, feat_idx)
        if not self.add_temporal_downsample:
            return self._downsample(h, x, r1=1)
        first = self._downsample_first_frame(h[:, :, :1, :, :], x[:, :, :1, :, :])
        return torch.cat([first, self._downsample(h[:, :, 1:, :, :], x[:, :, 1:, :, :], r1=2)], dim=2)


class HunyuanVideo15ResnetBlock(nn.Module):
    shortcut_name = "conv_shortcut"  # name of the shortcut conv in the checkpoint

    def __init__(
        self,
        in_channels: int,
        out_channels: Optional[int] = None,
        non_linearity: str = "swish",
    ) -> None:
        super().__init__()
        out_channels = out_channels or in_channels
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.nonlinearity = get_act_fn(non_linearity)

        self.norm1 = HunyuanVideo15RMS_norm(in_channels, images=False)
        self.conv1 = HunyuanVideo15CausalConv3d(in_channels, out_channels, kernel_size=3)

        self.norm2 = HunyuanVideo15RMS_norm(out_channels, images=False)
        self.conv2 = HunyuanVideo15CausalConv3d(out_channels, out_channels, kernel_size=3)

        setattr(self, self.shortcut_name,
                nn.Conv3d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else None)

    def forward(self,
                hidden_states: torch.Tensor,
                feat_cache: FeatCache = None,
                feat_idx: FeatIdx = None) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.norm1(hidden_states)
        hidden_states = self.nonlinearity(hidden_states)
        hidden_states = cached_conv(self.conv1, hidden_states, feat_cache, feat_idx)
        hidden_states = self.norm2(hidden_states)
        hidden_states = self.nonlinearity(hidden_states)
        hidden_states = cached_conv(self.conv2, hidden_states, feat_cache, feat_idx)

        shortcut = getattr(self, self.shortcut_name)
        if shortcut is not None:
            residual = shortcut(residual)
        return hidden_states + residual


class HunyuanVideo15MidBlock(nn.Module):
    resnet_class = HunyuanVideo15ResnetBlock

    def __init__(
        self,
        in_channels: int,
        num_layers: int = 1,
        add_attention: bool = True,
    ) -> None:
        super().__init__()
        self.add_attention = add_attention

        # There is always at least one resnet
        resnets = [self.resnet_class(in_channels)]
        attentions = []
        for _ in range(num_layers):
            attentions.append(HunyuanVideo15AttnBlock(in_channels) if add_attention else None)
            resnets.append(self.resnet_class(in_channels))

        self.attentions = nn.ModuleList(attentions)
        self.resnets = nn.ModuleList(resnets)

        self.gradient_checkpointing = False

    def forward(self,
                hidden_states: torch.Tensor,
                feat_cache: FeatCache = None,
                feat_idx: FeatIdx = None) -> torch.Tensor:
        hidden_states = self.resnets[0](hidden_states, feat_cache, feat_idx)
        for attn, resnet in zip(self.attentions, self.resnets[1:]):
            if attn is not None:
                hidden_states = attn(hidden_states)
            hidden_states = resnet(hidden_states, feat_cache, feat_idx)
        return hidden_states


class HunyuanVideo15DownBlock3D(nn.Module):
    resnet_class = HunyuanVideo15ResnetBlock
    downsample_class = HunyuanVideo15Downsample

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_layers: int = 1,
        downsample_out_channels: Optional[int] = None,
        add_temporal_downsample: int = True,
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [self.resnet_class(in_channels if i == 0 else out_channels, out_channels) for i in range(num_layers)])

        self.downsamplers = None
        if downsample_out_channels is not None:
            self.downsamplers = nn.ModuleList(
                [self.downsample_class(out_channels, downsample_out_channels, add_temporal_downsample)])

        self.gradient_checkpointing = False

    def forward(self,
                hidden_states: torch.Tensor,
                feat_cache: FeatCache = None,
                feat_idx: FeatIdx = None) -> torch.Tensor:
        for block in (*self.resnets, *(self.downsamplers or ())):
            hidden_states = block(hidden_states, feat_cache, feat_idx)
        return hidden_states


class HunyuanVideo15UpBlock3D(nn.Module):
    resnet_class = HunyuanVideo15ResnetBlock
    upsample_class = HunyuanVideo15Upsample

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_layers: int = 1,
        upsample_out_channels: Optional[int] = None,
        add_temporal_upsample: bool = True,
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [self.resnet_class(in_channels if i == 0 else out_channels, out_channels) for i in range(num_layers)])

        self.upsamplers = None
        if upsample_out_channels is not None:
            self.upsamplers = nn.ModuleList(
                [self.upsample_class(out_channels, upsample_out_channels, add_temporal_upsample)])

        self.gradient_checkpointing = False

    def forward(self,
                hidden_states: torch.Tensor,
                feat_cache: FeatCache = None,
                feat_idx: FeatIdx = None,
                first_chunk: bool = False) -> torch.Tensor:
        for resnet in self.resnets:
            hidden_states = run_block(self, resnet, hidden_states, feat_cache, feat_idx)
        for upsampler in self.upsamplers or ():
            hidden_states = upsampler(hidden_states, feat_cache, feat_idx, first_chunk)
        return hidden_states


class HunyuanVideo15Encoder3D(nn.Module):
    r"""
    3D vae encoder for HunyuanImageRefiner.
    """
    down_block_class = HunyuanVideo15DownBlock3D
    mid_block_class = HunyuanVideo15MidBlock

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 64,
        block_out_channels: Tuple[int, ...] = (128, 256, 512, 1024, 1024),
        layers_per_block: int = 2,
        temporal_compression_ratio: int = 4,
        spatial_compression_ratio: int = 16,
        downsample_match_channel: bool = True,
    ) -> None:
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.block_out_channels = block_out_channels
        self.group_size = block_out_channels[-1] // self.out_channels

        self.conv_in = HunyuanVideo15CausalConv3d(in_channels, block_out_channels[0], kernel_size=3)
        self.down_blocks = nn.ModuleList([])

        input_channel = block_out_channels[0]
        for i, output_channel in enumerate(block_out_channels):
            downsample_out_channels = None
            if i < np.log2(spatial_compression_ratio):
                downsample_out_channels = block_out_channels[i + 1] if downsample_match_channel else output_channel
            self.down_blocks.append(
                self.down_block_class(
                    num_layers=layers_per_block,
                    in_channels=input_channel,
                    out_channels=output_channel,
                    downsample_out_channels=downsample_out_channels,
                    add_temporal_downsample=i >= np.log2(spatial_compression_ratio // temporal_compression_ratio),
                ))
            input_channel = downsample_out_channels or output_channel

        self.mid_block = self.mid_block_class(in_channels=block_out_channels[-1])

        self.norm_out = HunyuanVideo15RMS_norm(block_out_channels[-1], images=False)
        self.conv_act = nn.SiLU()
        self.conv_out = HunyuanVideo15CausalConv3d(block_out_channels[-1], out_channels, kernel_size=3)

        self.gradient_checkpointing = False

    def forward(self,
                hidden_states: torch.Tensor,
                feat_cache: FeatCache = None,
                feat_idx: FeatIdx = None) -> torch.Tensor:
        hidden_states = cached_conv(self.conv_in, hidden_states, feat_cache, feat_idx)
        for block in (*self.down_blocks, self.mid_block):
            hidden_states = run_block(self, block, hidden_states, feat_cache, feat_idx)

        short_cut = hidden_states.unflatten(1, (-1, self.group_size)).mean(dim=2)
        hidden_states = self.norm_out(hidden_states)
        hidden_states = self.conv_act(hidden_states)
        hidden_states = cached_conv(self.conv_out, hidden_states, feat_cache, feat_idx)
        hidden_states += short_cut
        return hidden_states


class HunyuanVideo15Decoder3D(nn.Module):
    r"""
    Causal decoder for 3D video-like data used for HunyuanImage-1.5 Refiner.
    """
    up_block_class = HunyuanVideo15UpBlock3D
    mid_block_class = HunyuanVideo15MidBlock

    def __init__(
        self,
        in_channels: int = 32,
        out_channels: int = 3,
        block_out_channels: Tuple[int, ...] = (1024, 1024, 512, 256, 128),
        layers_per_block: int = 2,
        spatial_compression_ratio: int = 16,
        temporal_compression_ratio: int = 4,
        upsample_match_channel: bool = True,
    ):
        super().__init__()
        self.layers_per_block = layers_per_block
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.block_out_channels = block_out_channels
        self.repeat = block_out_channels[0] // self.in_channels

        self.conv_in = HunyuanVideo15CausalConv3d(self.in_channels, block_out_channels[0], kernel_size=3)
        self.up_blocks = nn.ModuleList([])

        # mid
        self.mid_block = self.mid_block_class(in_channels=block_out_channels[0])

        # up
        input_channel = block_out_channels[0]
        for i, output_channel in enumerate(block_out_channels):
            add_temporal_upsample = i < np.log2(temporal_compression_ratio)
            upsample_out_channels = None
            if i < np.log2(spatial_compression_ratio) or add_temporal_upsample:
                upsample_out_channels = block_out_channels[i + 1] if upsample_match_channel else output_channel
            self.up_blocks.append(
                self.up_block_class(
                    num_layers=self.layers_per_block + 1,
                    in_channels=input_channel,
                    out_channels=output_channel,
                    upsample_out_channels=upsample_out_channels,
                    add_temporal_upsample=add_temporal_upsample,
                ))
            input_channel = upsample_out_channels or output_channel

        # out
        self.norm_out = HunyuanVideo15RMS_norm(block_out_channels[-1], images=False)
        self.conv_act = nn.SiLU()
        self.conv_out = HunyuanVideo15CausalConv3d(block_out_channels[-1], out_channels, kernel_size=3)

        self.gradient_checkpointing = False

    def forward(self,
                hidden_states: torch.Tensor,
                feat_cache: FeatCache = None,
                feat_idx: FeatIdx = None,
                first_chunk: bool = False) -> torch.Tensor:
        hidden_states = (cached_conv(self.conv_in, hidden_states, feat_cache, feat_idx) +
                         hidden_states.repeat_interleave(repeats=self.repeat, dim=1))
        hidden_states = run_block(self, self.mid_block, hidden_states, feat_cache, feat_idx)
        for up_block in self.up_blocks:
            hidden_states = run_block(self, up_block, hidden_states, feat_cache, feat_idx, first_chunk)

        # post-process
        hidden_states = self.norm_out(hidden_states)
        hidden_states = self.conv_act(hidden_states)
        return cached_conv(self.conv_out, hidden_states, feat_cache, feat_idx)


class AutoencoderKLHunyuanVideo15(nn.Module, ParallelTiledVAE):
    r"""
    A VAE model with KL loss for encoding videos into latents and decoding latent representations into videos. Used for
    HunyuanVideo-1.5.

    This model inherits from [`ModelMixin`]. Check the superclass documentation for it's generic methods implemented
    for all models (such as downloading or saving).
    """

    _supports_gradient_checkpointing = True

    def __init__(
        self,
        config: Hunyuan15VAEConfig,
    ) -> None:
        nn.Module.__init__(self)
        ParallelTiledVAE.__init__(self, config)

        if config.load_encoder:
            self.encoder = HunyuanVideo15Encoder3D(
                in_channels=config.in_channels,
                out_channels=config.latent_channels * 2,
                block_out_channels=config.block_out_channels,
                layers_per_block=config.layers_per_block,
                temporal_compression_ratio=config.temporal_compression_ratio,
                spatial_compression_ratio=config.spatial_compression_ratio,
                downsample_match_channel=config.downsample_match_channel,
            )

        if config.load_decoder:
            self.decoder = HunyuanVideo15Decoder3D(
                in_channels=config.latent_channels,
                out_channels=config.out_channels,
                block_out_channels=list(reversed(config.block_out_channels)),
                layers_per_block=config.layers_per_block,
                temporal_compression_ratio=config.temporal_compression_ratio,
                spatial_compression_ratio=config.spatial_compression_ratio,
                upsample_match_channel=config.upsample_match_channel,
            )

        # When decoding spatially large video latents, the memory requirement is very high. By breaking the video latent
        # frames spatially into smaller tiles and performing multiple forward passes for decoding, and then blending the
        # intermediate tiles together, the memory requirement can be lowered.
        self.use_tiling = False

        # The minimal tile height and width for spatial tiling to be used
        self.tile_sample_min_height = 256
        self.tile_sample_min_width = 256
        self.tile_sample_min_num_frames = 2000  # Fill in a random large number, as hy1.5 vae does not use temporal tiling

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def _decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(
        self,
        sample: torch.Tensor,
        sample_posterior: bool = False,
        return_dict: bool = True,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        r"""
        Args:
            sample (`torch.Tensor`): Input sample.
            sample_posterior (`bool`, *optional*, defaults to `False`):
                Whether to sample from the posterior.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`DecoderOutput`] instead of a plain tuple.
        """
        posterior = self.encode(sample).latent_dist
        z = posterior.sample(generator=generator) if sample_posterior else posterior.mode()
        return self.decode(z)


# Entry point for model registry
EntryClass = AutoencoderKLHunyuanVideo15
