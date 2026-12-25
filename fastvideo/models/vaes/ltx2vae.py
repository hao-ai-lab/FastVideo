# SPDX-License-Identifier: Apache-2.0
"""
LTX-2 Video VAE implementation
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace
from enum import Enum
from functools import partial, reduce
from typing import Any, Callable, Iterator, List, NamedTuple, Tuple

import torch
import torch.nn as nn
from einops import rearrange

import fastvideo.envs as envs
from fastvideo.models.vaes.common import DiagonalGaussianDistribution


class NormLayerType(Enum):
    GROUP_NORM = "group_norm"
    PIXEL_NORM = "pixel_norm"


class LogVarianceType(Enum):
    PER_CHANNEL = "per_channel"
    UNIFORM = "uniform"
    CONSTANT = "constant"
    NONE = "none"


class PaddingModeType(Enum):
    ZEROS = "zeros"
    REFLECT = "reflect"
    REPLICATE = "replicate"
    CIRCULAR = "circular"


def _check_tile_size(tile_size: int, overlap: int, minimum: int, multiple: int, unit: str) -> None:
    if tile_size < minimum:
        raise ValueError(f"tile_size_in_{unit} must be at least {minimum}, got {tile_size}")
    if tile_size % multiple != 0:
        raise ValueError(f"tile_size_in_{unit} must be divisible by {multiple}, got {tile_size}")
    if overlap % multiple != 0:
        raise ValueError(f"tile_overlap_in_{unit} must be divisible by {multiple}, got {overlap}")
    if overlap >= tile_size:
        raise ValueError(f"Overlap must be less than tile size, got {overlap} and {tile_size}")


@dataclass(frozen=True)
class SpatialTilingConfig:
    """Configuration for dividing each frame into spatial tiles with optional overlap."""
    tile_size_in_pixels: int
    tile_overlap_in_pixels: int = 0

    def __post_init__(self) -> None:
        _check_tile_size(self.tile_size_in_pixels, self.tile_overlap_in_pixels, 64, 32, "pixels")


@dataclass(frozen=True)
class TemporalTilingConfig:
    """Configuration for dividing a video into temporal tiles (chunks of frames) with optional overlap."""
    tile_size_in_frames: int
    tile_overlap_in_frames: int = 0

    def __post_init__(self) -> None:
        _check_tile_size(self.tile_size_in_frames, self.tile_overlap_in_frames, 16, 8, "frames")


@dataclass(frozen=True)
class TilingConfig:
    """Configuration for splitting video into tiles with optional overlap."""
    spatial_config: SpatialTilingConfig | None = None
    temporal_config: TemporalTilingConfig | None = None

    @classmethod
    def default(cls) -> "TilingConfig":
        return cls(
            spatial_config=SpatialTilingConfig(tile_size_in_pixels=512, tile_overlap_in_pixels=64),
            temporal_config=TemporalTilingConfig(tile_size_in_frames=64, tile_overlap_in_frames=24),
        )


@dataclass(frozen=True)
class DimensionIntervals:
    """Intervals which a single dimension of the latent space is split into."""
    starts: List[int]
    ends: List[int]
    left_ramps: List[int]
    right_ramps: List[int]


@dataclass(frozen=True)
class LatentIntervals:
    """Intervals which the latent tensor of given shape is split into."""
    original_shape: torch.Size
    dimension_intervals: Tuple[DimensionIntervals, ...]


class VideoLatentShape(NamedTuple):
    """Shape of the tensor representing video in VAE latent space."""
    batch: int
    channels: int
    frames: int
    height: int
    width: int

    def to_torch_shape(self) -> torch.Size:
        return torch.Size(self)

    @staticmethod
    def from_torch_shape(shape: torch.Size) -> "VideoLatentShape":
        return VideoLatentShape(*(shape[i] for i in range(5)))

    def upscale(self, time_scale: int, spatial_scale: int) -> "VideoLatentShape":
        return self._replace(
            channels=3,
            frames=(self.frames - 1) * time_scale + 1,
            height=self.height * spatial_scale,
            width=self.width * spatial_scale,
        )


# Operation to split a single dimension of the tensor into intervals based on the length along the dimension.
SplitOperation = Callable[[int], DimensionIntervals]
# Operation to map the intervals in input dimension to slices and masks along a corresponding output dimension.
MappingOperation = Callable[[DimensionIntervals], Tuple[List[slice], List[torch.Tensor | None]]]


class Tile(NamedTuple):
    """Represents a single tile."""
    in_coords: Tuple[slice, ...]
    out_coords: Tuple[slice, ...]
    masks_1d: Tuple[torch.Tensor | None, ...]

    @property
    def blend_mask(self) -> torch.Tensor:
        num_dims = len(self.out_coords)
        per_dimension_masks: List[torch.Tensor] = []
        for dim_idx in range(num_dims):
            mask_1d = self.masks_1d[dim_idx]
            if mask_1d is None:
                mask_1d = torch.ones(1)
            view_shape = [1] * num_dims
            view_shape[dim_idx] = mask_1d.shape[0]
            per_dimension_masks.append(mask_1d.view(*view_shape))
        return reduce(torch.mul, per_dimension_masks[1:], per_dimension_masks[0])


def compute_trapezoidal_mask_1d(
    length: int,
    ramp_left: int,
    ramp_right: int,
    left_starts_from_0: bool = False,
) -> torch.Tensor:
    """Generate a 1D trapezoidal blending mask with linear ramps."""
    if length <= 0:
        raise ValueError("Mask length must be positive.")

    ramp_left = max(0, min(ramp_left, length))
    ramp_right = max(0, min(ramp_right, length))

    mask = torch.ones(length)

    if ramp_left > 0:
        interval_length = ramp_left + 1 if left_starts_from_0 else ramp_left + 2
        fade_in = torch.linspace(0.0, 1.0, interval_length)[:-1]
        if not left_starts_from_0:
            fade_in = fade_in[1:]
        mask[:ramp_left] *= fade_in

    if ramp_right > 0:
        fade_out = torch.linspace(1.0, 0.0, steps=ramp_right + 2)[1:-1]
        mask[-ramp_right:] *= fade_out

    return mask.clamp_(0, 1)


def default_split_operation(length: int) -> DimensionIntervals:
    return DimensionIntervals(starts=[0], ends=[length], left_ramps=[0], right_ramps=[0])


DEFAULT_SPLIT_OPERATION: SplitOperation = default_split_operation


def default_mapping_operation(_intervals: DimensionIntervals, ) -> Tuple[List[slice], List[torch.Tensor | None]]:
    return [slice(0, None)], [None]


DEFAULT_MAPPING_OPERATION: MappingOperation = default_mapping_operation


def split_in_spatial(size: int, overlap: int) -> SplitOperation:

    def split(dimension_size: int) -> DimensionIntervals:
        if dimension_size <= size:
            return DEFAULT_SPLIT_OPERATION(dimension_size)
        amount = (dimension_size + size - 2 * overlap - 1) // (size - overlap)
        starts = [i * (size - overlap) for i in range(amount)]
        ends = [start + size for start in starts]
        ends[-1] = dimension_size
        left_ramps = [0] + [overlap] * (amount - 1)
        right_ramps = [overlap] * (amount - 1) + [0]
        return DimensionIntervals(starts=starts, ends=ends, left_ramps=left_ramps, right_ramps=right_ramps)

    return split


def split_in_temporal(size: int, overlap: int) -> SplitOperation:
    non_causal_split = split_in_spatial(size, overlap)

    def split(dimension_size: int) -> DimensionIntervals:
        if dimension_size <= size:
            return DEFAULT_SPLIT_OPERATION(dimension_size)
        intervals = non_causal_split(dimension_size)
        starts = list(intervals.starts)
        starts[1:] = [s - 1 for s in starts[1:]]
        left_ramps = list(intervals.left_ramps)
        left_ramps[1:] = [r + 1 for r in left_ramps[1:]]
        return replace(intervals, starts=starts, left_ramps=left_ramps)

    return split


def map_temporal_slice(begin: int, end: int, left_ramp: int, right_ramp: int, scale: int) -> Tuple[slice, torch.Tensor]:
    start = begin * scale
    stop = 1 + (end - 1) * scale
    return slice(start, stop), compute_trapezoidal_mask_1d(stop - start, 1 + (left_ramp - 1) * scale,
                                                           right_ramp * scale, True)


def map_spatial_slice(begin: int, end: int, left_ramp: int, right_ramp: int, scale: int) -> Tuple[slice, torch.Tensor]:
    start = begin * scale
    stop = end * scale
    return slice(start, stop), compute_trapezoidal_mask_1d(stop - start, left_ramp * scale, right_ramp * scale, False)


def to_mapping_operation(
    map_func: Callable[[int, int, int, int, int], Tuple[slice, torch.Tensor]],
    scale: int,
) -> MappingOperation:

    def map_op(intervals: DimensionIntervals) -> Tuple[List[slice], List[torch.Tensor | None]]:
        mapped = [
            map_func(intervals.starts[i], intervals.ends[i], intervals.left_ramps[i], intervals.right_ramps[i], scale)
            for i in range(len(intervals.starts))
        ]
        return [output_slice for output_slice, _ in mapped], [mask_1d for _, mask_1d in mapped]

    return map_op


def create_tiles_from_intervals_and_mappers(
    intervals: LatentIntervals,
    mappers: List[MappingOperation],
) -> List[Tile]:
    full_dim_input_slices = []
    full_dim_output_slices = []
    full_dim_masks_1d = []
    for axis_index in range(len(intervals.original_shape)):
        dimension_intervals = intervals.dimension_intervals[axis_index]
        full_dim_input_slices.append(
            [slice(s, e) for s, e in zip(dimension_intervals.starts, dimension_intervals.ends, strict=True)])
        output_slices, masks_1d = mappers[axis_index](dimension_intervals)
        full_dim_output_slices.append(output_slices)
        full_dim_masks_1d.append(masks_1d)

    return [
        Tile(in_coords=in_coord, out_coords=out_coord, masks_1d=mask_1d) for in_coord, out_coord, mask_1d in zip(
            itertools.product(*full_dim_input_slices),
            itertools.product(*full_dim_output_slices),
            itertools.product(*full_dim_masks_1d),
            strict=True,
        )
    ]


def create_tiles(
    latent_shape: torch.Size,
    splitters: List[SplitOperation],
    mappers: List[MappingOperation],
) -> List[Tile]:
    if len(splitters) != len(latent_shape):
        raise ValueError(f"Number of splitters must be equal to number of dimensions in latent shape, "
                         f"got {len(splitters)} and {len(latent_shape)}")
    if len(mappers) != len(latent_shape):
        raise ValueError(f"Number of mappers must be equal to number of dimensions in latent shape, "
                         f"got {len(mappers)} and {len(latent_shape)}")
    intervals = [splitter(length) for splitter, length in zip(splitters, latent_shape, strict=True)]
    latent_intervals = LatentIntervals(original_shape=latent_shape, dimension_intervals=tuple(intervals))
    return create_tiles_from_intervals_and_mappers(latent_intervals, mappers)


def patchify(x: torch.Tensor, patch_size_hw: int, patch_size_t: int = 1) -> torch.Tensor:
    """
    Rearrange spatial dimensions into channels (space-to-depth), for a 4D (no temporal patching) or 5D input.

    For 5D: (B, C, F, H, W) -> (B, C*patch_size_hw^2*patch_size_t, F/patch_size_t, H/patch_size_hw, W/patch_size_hw)
    """
    if patch_size_hw == 1 and patch_size_t == 1:
        return x
    if x.dim() == 4:
        return rearrange(x, "b c (h q) (w r) -> b (c r q) h w", q=patch_size_hw, r=patch_size_hw)
    if x.dim() == 5:
        return rearrange(x,
                         "b c (f p) (h q) (w r) -> b (c p r q) f h w",
                         p=patch_size_t,
                         q=patch_size_hw,
                         r=patch_size_hw)
    raise ValueError(f"Invalid input shape: {x.shape}")


def unpatchify(x: torch.Tensor, patch_size_hw: int, patch_size_t: int = 1) -> torch.Tensor:
    """
    Rearrange channels back into spatial dimensions (depth-to-space), the inverse of `patchify`.

    For 5D: (B, C*patch_size_hw^2*patch_size_t, F, H, W) -> (B, C, F*patch_size_t, H*patch_size_hw, W*patch_size_hw)
    """
    if patch_size_hw == 1 and patch_size_t == 1:
        return x
    if x.dim() == 4:
        return rearrange(x, "b (c r q) h w -> b c (h q) (w r)", q=patch_size_hw, r=patch_size_hw)
    if x.dim() == 5:
        return rearrange(x,
                         "b (c p r q) f h w -> b c (f p) (h q) (w r)",
                         p=patch_size_t,
                         q=patch_size_hw,
                         r=patch_size_hw)
    return x


def _space_to_depth(x: torch.Tensor, stride: Tuple[int, int, int]) -> torch.Tensor:
    p1, p2, p3 = stride
    return rearrange(x, "b c (d p1) (h p2) (w p3) -> b (c p1 p2 p3) d h w", p1=p1, p2=p2, p3=p3)


def _depth_to_space(x: torch.Tensor, stride: Tuple[int, int, int]) -> torch.Tensor:
    p1, p2, p3 = stride
    return rearrange(x, "b (c p1 p2 p3) d h w -> b c (d p1) (h p2) (w p3)", p1=p1, p2=p2, p3=p3)


class PixelNorm(nn.Module):
    """
    Per-pixel (per-location) RMS normalization layer.
    Normalizes along the channel dimension using root-mean-square.
    """

    def __init__(self, dim: int = 1, eps: float = 1e-8) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean_sq = torch.mean(x**2, dim=self.dim, keepdim=True)
        return x / torch.sqrt(mean_sq + self.eps)


def _add_norm(module: nn.Module, name: str, norm_layer: NormLayerType, channels: int, groups: int, eps: float) -> None:
    if norm_layer == NormLayerType.GROUP_NORM:
        setattr(module, name, nn.GroupNorm(num_groups=groups, num_channels=channels, eps=eps, affine=True))
    elif norm_layer == NormLayerType.PIXEL_NORM:
        setattr(module, name, PixelNorm())


class PerChannelStatistics(nn.Module):
    """
    Per-channel statistics for normalizing and denormalizing the latent representation.
    Statistics are computed over the dataset and stored in the model checkpoint.
    """

    def __init__(self, latent_channels: int = 128):
        super().__init__()
        self.register_buffer("std-of-means", torch.ones(latent_channels))
        self.register_buffer("mean-of-means", torch.zeros(latent_channels))
        self.register_buffer("mean-of-stds", torch.ones(latent_channels))
        self.register_buffer("mean-of-stds_over_std-of-means", torch.ones(latent_channels))
        self.register_buffer("channel", torch.arange(latent_channels, dtype=torch.float32))

    def _mean_std(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return (self.get_buffer("mean-of-means").view(1, -1, 1, 1, 1).to(x),
                self.get_buffer("std-of-means").view(1, -1, 1, 1, 1).to(x))

    def un_normalize(self, x: torch.Tensor) -> torch.Tensor:
        mean, std = self._mean_std(x)
        return x * std + mean

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        mean, std = self._mean_std(x)
        return (x - mean) / std


class CausalConv3d(nn.Module):
    """
    Causal 3D convolution that pads temporally by repeating the first frame.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int | Tuple[int, int, int] = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        spatial_padding_mode: PaddingModeType = PaddingModeType.ZEROS,
    ) -> None:
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels

        self.time_kernel_size = kernel_size
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            (kernel_size, kernel_size, kernel_size),
            stride=stride,
            dilation=(dilation, 1, 1),
            padding=(0, kernel_size // 2, kernel_size // 2),
            padding_mode=spatial_padding_mode.value,
            groups=groups,
            bias=bias,
        )

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        pad = self.time_kernel_size - 1 if causal else (self.time_kernel_size - 1) // 2
        padded = [x[:, :, :1, :, :].repeat((1, 1, pad, 1, 1)), x]
        if not causal:
            padded.append(x[:, :, -1:, :, :].repeat((1, 1, pad, 1, 1)))
        return self.conv(torch.cat(padded, dim=2))

    @property
    def weight(self) -> torch.Tensor:
        return self.conv.weight


def make_conv_nd(
    dims: int,
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int | Tuple[int, int, int] = 1,
    padding: int = 0,
    dilation: int = 1,
    groups: int = 1,
    bias: bool = True,
    causal: bool = False,
    spatial_padding_mode: PaddingModeType = PaddingModeType.ZEROS,
) -> nn.Module:
    """Create a convolution layer (2D or 3D, causal or not)."""
    if dims not in (2, 3):
        raise ValueError(f"unsupported dimensions: {dims}")
    if dims == 3 and causal:
        return CausalConv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
            bias=bias,
            spatial_padding_mode=spatial_padding_mode,
        )
    return (nn.Conv2d if dims == 2 else nn.Conv3d)(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        bias=bias,
        padding_mode=spatial_padding_mode.value,
    )


def make_linear_nd(
    dims: int,
    in_channels: int,
    out_channels: int,
    bias: bool = True,
) -> nn.Module:
    """Create a 1x1 convolution (pointwise linear)."""
    return make_conv_nd(dims, in_channels, out_channels, kernel_size=1, bias=bias)


def _ada_values(table: torch.Tensor, embed: torch.Tensor, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
    """Shift/scale tensors for `x`: the rows of the learned `table` plus the matching parts of `embed`."""
    table = table[None, ..., None, None, None].to(device=x.device, dtype=x.dtype)
    return (table + embed.reshape(x.shape[0], table.shape[1], -1, *embed.shape[-3:])).unbind(dim=1)


class ResnetBlock3D(nn.Module):
    """A 3D ResNet block with optional timestep conditioning and noise injection."""

    def __init__(
        self,
        dims: int,
        in_channels: int,
        out_channels: int | None = None,
        dropout: float = 0.0,
        groups: int = 32,
        eps: float = 1e-6,
        norm_layer: NormLayerType = NormLayerType.PIXEL_NORM,
        inject_noise: bool = False,
        timestep_conditioning: bool = False,
        spatial_padding_mode: PaddingModeType = PaddingModeType.ZEROS,
    ):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels
        self.inject_noise = inject_noise

        make_conv = partial(make_conv_nd,
                            dims,
                            kernel_size=3,
                            stride=1,
                            padding=1,
                            causal=True,
                            spatial_padding_mode=spatial_padding_mode)

        _add_norm(self, "norm1", norm_layer, in_channels, groups, eps)
        self.non_linearity = nn.SiLU()
        self.conv1 = make_conv(in_channels=in_channels, out_channels=out_channels)
        if inject_noise:
            self.per_channel_scale1 = nn.Parameter(torch.zeros((in_channels, 1, 1)))

        _add_norm(self, "norm2", norm_layer, out_channels, groups, eps)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = make_conv(in_channels=out_channels, out_channels=out_channels)
        if inject_noise:
            self.per_channel_scale2 = nn.Parameter(torch.zeros((in_channels, 1, 1)))

        self.conv_shortcut = (make_linear_nd(dims=dims, in_channels=in_channels, out_channels=out_channels)
                              if in_channels != out_channels else nn.Identity())
        self.norm3 = (nn.GroupNorm(num_groups=1, num_channels=in_channels, eps=eps, affine=True)
                      if in_channels != out_channels else nn.Identity())

        self.timestep_conditioning = timestep_conditioning
        if timestep_conditioning:
            self.scale_shift_table = nn.Parameter(torch.randn(4, in_channels) / in_channels**0.5)

    def _feed_spatial_noise(
        self,
        hidden_states: torch.Tensor,
        per_channel_scale: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        per_channel_scale = per_channel_scale.to(device=hidden_states.device, dtype=hidden_states.dtype)
        spatial_noise = torch.randn(hidden_states.shape[-2:],
                                    device=hidden_states.device,
                                    dtype=hidden_states.dtype,
                                    generator=generator)[None]
        return hidden_states + (spatial_noise * per_channel_scale)[None, :, None, ...]

    def forward(
        self,
        input_tensor: torch.Tensor,
        causal: bool = True,
        timestep: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        hidden_states = self.norm1(input_tensor)
        if self.timestep_conditioning:
            if timestep is None:
                raise ValueError("'timestep' must be provided when 'timestep_conditioning' is True")
            shift1, scale1, shift2, scale2 = _ada_values(self.scale_shift_table, timestep, hidden_states)
            hidden_states = hidden_states * (1 + scale1) + shift1

        hidden_states = self.non_linearity(hidden_states)
        hidden_states = self.conv1(hidden_states, causal=causal)
        if self.inject_noise:
            hidden_states = self._feed_spatial_noise(hidden_states, self.per_channel_scale1, generator=generator)

        hidden_states = self.norm2(hidden_states)
        if self.timestep_conditioning:
            hidden_states = hidden_states * (1 + scale2) + shift2

        hidden_states = self.non_linearity(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.conv2(hidden_states, causal=causal)
        if self.inject_noise:
            hidden_states = self._feed_spatial_noise(hidden_states, self.per_channel_scale2, generator=generator)

        return self.conv_shortcut(self.norm3(input_tensor)) + hidden_states


class UNetMidBlock3D(nn.Module):
    """A 3D UNet mid-block with multiple residual blocks."""

    def __init__(
            self,
            dims: int,
            in_channels: int,
            dropout: float = 0.0,
            num_layers: int = 1,
            resnet_eps: float = 1e-6,
            resnet_groups: int = 32,
            norm_layer: NormLayerType = NormLayerType.GROUP_NORM,
            inject_noise: bool = False,
            timestep_conditioning: bool = False,
            spatial_padding_mode: PaddingModeType = PaddingModeType.ZEROS,
            attention_head_dim: int | None = None,  # unused, for compatibility
    ):
        super().__init__()
        resnet_groups = resnet_groups if resnet_groups is not None else min(in_channels // 4, 32)

        self.timestep_conditioning = timestep_conditioning

        if timestep_conditioning:
            self.time_embedder = PixArtAlphaCombinedTimestepSizeEmbeddings(embedding_dim=in_channels * 4,
                                                                           size_emb_dim=0)

        self.res_blocks = nn.ModuleList([
            ResnetBlock3D(
                dims=dims,
                in_channels=in_channels,
                out_channels=in_channels,
                eps=resnet_eps,
                groups=resnet_groups,
                dropout=dropout,
                norm_layer=norm_layer,
                inject_noise=inject_noise,
                timestep_conditioning=timestep_conditioning,
                spatial_padding_mode=spatial_padding_mode,
            ) for _ in range(num_layers)
        ])

    def forward(
        self,
        hidden_states: torch.Tensor,
        causal: bool = True,
        timestep: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        timestep_embed = None
        if self.timestep_conditioning:
            if timestep is None:
                raise ValueError("'timestep' must be provided when 'timestep_conditioning' is True")
            timestep_embed = self.time_embedder(timestep=timestep.flatten(), hidden_dtype=hidden_states.dtype)
            timestep_embed = timestep_embed.view(hidden_states.shape[0], timestep_embed.shape[-1], 1, 1, 1)

        for resnet in self.res_blocks:
            hidden_states = resnet(hidden_states, causal=causal, timestep=timestep_embed, generator=generator)
        return hidden_states


class PixArtAlphaCombinedTimestepSizeEmbeddings(nn.Module):
    """Timestep embeddings for decoder conditioning."""

    def __init__(self, embedding_dim: int, size_emb_dim: int = 0):
        super().__init__()
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)

    def forward(self, timestep: torch.Tensor, hidden_dtype: torch.dtype) -> torch.Tensor:
        return self.timestep_embedder(self.time_proj(timestep).to(dtype=hidden_dtype))


class Timesteps(nn.Module):
    """Sinusoidal timestep embeddings."""

    def __init__(self, num_channels: int, flip_sin_to_cos: bool = True, downscale_freq_shift: float = 0):
        super().__init__()
        self.num_channels = num_channels
        self.flip_sin_to_cos = flip_sin_to_cos
        self.downscale_freq_shift = downscale_freq_shift

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half_dim = self.num_channels // 2
        exponent = -math.log(10000) * torch.arange(start=0, end=half_dim, dtype=torch.float32, device=timesteps.device)
        exponent = exponent / (half_dim - self.downscale_freq_shift)
        emb = timesteps[:, None].float() * torch.exp(exponent)[None, :]
        sin, cos = torch.sin(emb), torch.cos(emb)
        return torch.cat([cos, sin] if self.flip_sin_to_cos else [sin, cos], dim=-1)


class TimestepEmbedding(nn.Module):
    """MLP for timestep embeddings."""

    def __init__(self, in_channels: int, time_embed_dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.act(self.linear_1(sample)))


class SpaceToDepthDownsample(nn.Module):
    """Downsampling via space-to-depth with residual connection."""

    def __init__(
        self,
        dims: int,
        in_channels: int,
        out_channels: int,
        stride: Tuple[int, int, int],
        spatial_padding_mode: PaddingModeType = PaddingModeType.ZEROS,
    ):
        super().__init__()
        self.stride = stride
        self.group_size = in_channels * math.prod(stride) // out_channels
        self.conv = make_conv_nd(
            dims=dims,
            in_channels=in_channels,
            out_channels=out_channels // math.prod(stride),
            kernel_size=3,
            stride=1,
            causal=True,
            spatial_padding_mode=spatial_padding_mode,
        )

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        if self.stride[0] == 2:
            x = torch.cat([x[:, :, :1, :, :], x], dim=2)

        x_in = rearrange(_space_to_depth(x, self.stride), "b (c g) d h w -> b c g d h w", g=self.group_size).mean(dim=2)
        return _space_to_depth(self.conv(x, causal=causal), self.stride) + x_in


class DepthToSpaceUpsample(nn.Module):
    """Upsampling via depth-to-space (pixel shuffle)."""

    def __init__(
        self,
        dims: int,
        in_channels: int,
        stride: Tuple[int, int, int],
        residual: bool = False,
        out_channels_reduction_factor: int = 1,
        spatial_padding_mode: PaddingModeType = PaddingModeType.ZEROS,
    ):
        super().__init__()
        self.stride = stride
        self.out_channels = math.prod(stride) * in_channels // out_channels_reduction_factor
        self.conv = make_conv_nd(
            dims=dims,
            in_channels=in_channels,
            out_channels=self.out_channels,
            kernel_size=3,
            stride=1,
            causal=True,
            spatial_padding_mode=spatial_padding_mode,
        )
        self.residual = residual
        self.out_channels_reduction_factor = out_channels_reduction_factor

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        # Temporal upsampling doubles the first causal frame, so its first copy is dropped.
        start = 1 if self.stride[0] == 2 else 0
        if self.residual:
            num_repeat = math.prod(self.stride) // self.out_channels_reduction_factor
            x_in = _depth_to_space(x, self.stride).repeat(1, num_repeat, 1, 1, 1)[:, :, start:, :, :]
        x = _depth_to_space(self.conv(x, causal=causal), self.stride)[:, :, start:, :, :]
        return x + x_in if self.residual else x


_BLOCK_STRIDES = {"compress_time": (2, 1, 1), "compress_space": (1, 2, 2), "compress_all": (2, 2, 2)}


def _make_encoder_block(
    block_name: str,
    block_config: dict[str, Any],
    in_channels: int,
    convolution_dimensions: int,
    norm_layer: NormLayerType,
    norm_num_groups: int,
    spatial_padding_mode: PaddingModeType,
) -> Tuple[nn.Module, int]:
    """Create an encoder block based on the block name and config."""
    common = dict(dims=convolution_dimensions, in_channels=in_channels, spatial_padding_mode=spatial_padding_mode)
    out_channels = in_channels

    if block_name == "res_x":
        block = UNetMidBlock3D(num_layers=block_config["num_layers"],
                               resnet_eps=1e-6,
                               resnet_groups=norm_num_groups,
                               norm_layer=norm_layer,
                               **common)
    elif block_name == "res_x_y":
        out_channels = in_channels * block_config.get("multiplier", 2)
        block = ResnetBlock3D(out_channels=out_channels,
                              eps=1e-6,
                              groups=norm_num_groups,
                              norm_layer=norm_layer,
                              **common)
    elif block_name in _BLOCK_STRIDES or block_name == "compress_all_x_y":
        if block_name == "compress_all_x_y":
            out_channels = in_channels * block_config.get("multiplier", 2)
        stride = _BLOCK_STRIDES[block_name.removesuffix("_x_y")]
        block = make_conv_nd(out_channels=out_channels, kernel_size=3, stride=stride, causal=True, **common)
    elif block_name in ("compress_all_res", "compress_space_res", "compress_time_res"):
        out_channels = in_channels * block_config.get("multiplier", 2)
        stride = _BLOCK_STRIDES[block_name.removesuffix("_res")]
        block = SpaceToDepthDownsample(out_channels=out_channels, stride=stride, **common)
    else:
        raise ValueError(f"unknown block: {block_name}")

    return block, out_channels


def _make_decoder_block(
    block_name: str,
    block_config: dict[str, Any],
    in_channels: int,
    convolution_dimensions: int,
    norm_layer: NormLayerType,
    timestep_conditioning: bool,
    norm_num_groups: int,
    spatial_padding_mode: PaddingModeType,
) -> Tuple[nn.Module, int]:
    """Create a decoder block based on the block name and config."""
    common = dict(dims=convolution_dimensions, in_channels=in_channels, spatial_padding_mode=spatial_padding_mode)
    out_channels = in_channels

    if block_name in ("res_x", "attn_res_x"):
        block = UNetMidBlock3D(
            num_layers=block_config["num_layers"],
            resnet_eps=1e-6,
            resnet_groups=norm_num_groups,
            norm_layer=norm_layer,
            inject_noise=block_config.get("inject_noise", False),
            timestep_conditioning=timestep_conditioning,
            attention_head_dim=block_config["attention_head_dim"] if block_name == "attn_res_x" else None,
            **common,
        )
    elif block_name == "res_x_y":
        out_channels = in_channels // block_config.get("multiplier", 2)
        block = ResnetBlock3D(
            out_channels=out_channels,
            eps=1e-6,
            groups=norm_num_groups,
            norm_layer=norm_layer,
            inject_noise=block_config.get("inject_noise", False),
            timestep_conditioning=False,
            **common,
        )
    elif block_name in _BLOCK_STRIDES:
        multiplier = block_config.get("multiplier", 1)
        out_channels = in_channels // multiplier
        block = DepthToSpaceUpsample(
            stride=_BLOCK_STRIDES[block_name],
            # Only compress_all has a residual path
            residual=block_name == "compress_all" and block_config.get("residual", False),
            out_channels_reduction_factor=multiplier,
            **common,
        )
    else:
        raise ValueError(f"unknown layer: {block_name}")

    return block, out_channels


class VideoEncoder(nn.Module):
    """
    LTX-2 Video Encoder. Encodes video frames into a latent representation.
    """

    _DEFAULT_NORM_NUM_GROUPS = 32

    def __init__(
        self,
        convolution_dimensions: int = 3,
        in_channels: int = 3,
        out_channels: int = 128,
        encoder_blocks: list[tuple[str, int]] | list[tuple[str, dict[str, Any]]] = [],
        patch_size: int = 4,
        norm_layer: NormLayerType = NormLayerType.PIXEL_NORM,
        latent_log_var: LogVarianceType = LogVarianceType.UNIFORM,
        encoder_spatial_padding_mode: PaddingModeType = PaddingModeType.ZEROS,
    ):
        super().__init__()

        self.patch_size = patch_size
        self.norm_layer = norm_layer
        self.latent_channels = out_channels
        self.latent_log_var = latent_log_var
        self._norm_num_groups = self._DEFAULT_NORM_NUM_GROUPS

        self.per_channel_statistics = PerChannelStatistics(latent_channels=out_channels)

        make_conv = partial(make_conv_nd,
                            convolution_dimensions,
                            kernel_size=3,
                            stride=1,
                            padding=1,
                            causal=True,
                            spatial_padding_mode=encoder_spatial_padding_mode)
        feature_channels = out_channels
        self.conv_in = make_conv(in_channels=in_channels * patch_size**2, out_channels=feature_channels)

        self.down_blocks = nn.ModuleList([])
        for block_name, block_params in encoder_blocks:
            block, feature_channels = _make_encoder_block(
                block_name=block_name,
                block_config={"num_layers": block_params} if isinstance(block_params, int) else block_params,
                in_channels=feature_channels,
                convolution_dimensions=convolution_dimensions,
                norm_layer=norm_layer,
                norm_num_groups=self._norm_num_groups,
                spatial_padding_mode=encoder_spatial_padding_mode,
            )
            self.down_blocks.append(block)

        _add_norm(self, "conv_norm_out", norm_layer, feature_channels, self._norm_num_groups, 1e-6)
        self.conv_act = nn.SiLU()

        conv_out_channels = out_channels
        if latent_log_var == LogVarianceType.PER_CHANNEL:
            conv_out_channels *= 2
        elif latent_log_var in {LogVarianceType.UNIFORM, LogVarianceType.CONSTANT}:
            conv_out_channels += 1
        elif latent_log_var != LogVarianceType.NONE:
            raise ValueError(f"Invalid latent_log_var: {latent_log_var}")
        self.conv_out = make_conv(in_channels=feature_channels, out_channels=conv_out_channels)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        frames_count = sample.shape[2]
        if ((frames_count - 1) % 8) != 0:
            raise ValueError("Invalid number of frames: Encode input must have 1 + 8 * x frames "
                             "(e.g., 1, 9, 17, ...). Please check your input.")

        sample = self.conv_in(patchify(sample, patch_size_hw=self.patch_size, patch_size_t=1))
        for down_block in self.down_blocks:
            sample = down_block(sample)
        sample = self.conv_norm_out(sample)
        sample = self.conv_act(sample)
        sample = self.conv_out(sample)

        if self.latent_log_var == LogVarianceType.UNIFORM:
            if sample.shape[1] < 2:
                raise ValueError(f"Invalid channel count for UNIFORM mode: expected at least 2, got {sample.shape[1]}")
            means = sample[:, :-1, ...]
            repeat_shape = [1, means.shape[1]] + [1] * (sample.ndim - 2)
            sample = torch.cat([means, sample[:, -1:, ...].repeat(*repeat_shape)], dim=1)
        elif self.latent_log_var == LogVarianceType.CONSTANT:
            means = sample[:, :-1, ...]
            approx_ln_0 = -30
            sample = torch.cat([means, torch.full_like(means, approx_ln_0)], dim=1)

        means, _ = torch.chunk(sample, 2, dim=1)
        return self.per_channel_statistics.normalize(means)


class VideoDecoder(nn.Module):
    """
    LTX-2 Video Decoder. Decodes latent representation into video frames.
    """

    _DEFAULT_NORM_NUM_GROUPS = 32

    def __init__(
        self,
        convolution_dimensions: int = 3,
        in_channels: int = 128,
        out_channels: int = 3,
        decoder_blocks: list[tuple[str, int | dict]] = [],
        patch_size: int = 4,
        norm_layer: NormLayerType = NormLayerType.PIXEL_NORM,
        causal: bool = False,
        timestep_conditioning: bool = False,
        decoder_spatial_padding_mode: PaddingModeType = PaddingModeType.REFLECT,
        base_channels: int = 128,
    ):
        super().__init__()

        self.patch_size = patch_size
        self.causal = causal
        self.timestep_conditioning = timestep_conditioning
        self._norm_num_groups = self._DEFAULT_NORM_NUM_GROUPS

        self.per_channel_statistics = PerChannelStatistics(latent_channels=in_channels)

        self.decode_noise_scale = 0.025
        self.decode_timestep = 0.05

        make_conv = partial(make_conv_nd,
                            convolution_dimensions,
                            kernel_size=3,
                            stride=1,
                            padding=1,
                            causal=True,
                            spatial_padding_mode=decoder_spatial_padding_mode)
        feature_channels = base_channels
        for block_name, block_params in decoder_blocks:
            block_config = block_params if isinstance(block_params, dict) else {}
            if block_name == "res_x_y":
                feature_channels = feature_channels * block_config.get("multiplier", 2)
            elif block_name in _BLOCK_STRIDES:
                feature_channels = feature_channels * block_config.get("multiplier", 1)
        self.conv_in = make_conv(in_channels=in_channels, out_channels=feature_channels)

        self.up_blocks = nn.ModuleList([])
        for block_name, block_params in reversed(decoder_blocks):
            block, feature_channels = _make_decoder_block(
                block_name=block_name,
                block_config={"num_layers": block_params} if isinstance(block_params, int) else block_params,
                in_channels=feature_channels,
                convolution_dimensions=convolution_dimensions,
                norm_layer=norm_layer,
                timestep_conditioning=timestep_conditioning,
                norm_num_groups=self._norm_num_groups,
                spatial_padding_mode=decoder_spatial_padding_mode,
            )
            self.up_blocks.append(block)

        _add_norm(self, "conv_norm_out", norm_layer, feature_channels, self._norm_num_groups, 1e-6)
        self.conv_act = nn.SiLU()
        self.conv_out = make_conv(in_channels=feature_channels, out_channels=out_channels * patch_size**2)

        if timestep_conditioning:
            self.timestep_scale_multiplier = nn.Parameter(torch.tensor(1000.0))
            self.last_time_embedder = PixArtAlphaCombinedTimestepSizeEmbeddings(embedding_dim=feature_channels * 2,
                                                                                size_emb_dim=0)
            self.last_scale_shift_table = nn.Parameter(torch.empty(2, feature_channels))

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        batch_size = sample.shape[0]

        if self.timestep_conditioning:
            noise = torch.randn(sample.size(), generator=generator, dtype=sample.dtype, device=sample.device)
            sample = noise * self.decode_noise_scale + (1.0 - self.decode_noise_scale) * sample

        sample = self.per_channel_statistics.un_normalize(sample)

        if timestep is None and self.timestep_conditioning:
            timestep = torch.full((batch_size, ), self.decode_timestep, device=sample.device, dtype=sample.dtype)

        sample = self.conv_in(sample, causal=self.causal)

        # After conv_in, whose output has another dtype under autocast
        scaled_timestep = timestep * self.timestep_scale_multiplier.to(sample) if self.timestep_conditioning else None

        for up_block in self.up_blocks:
            if isinstance(up_block, UNetMidBlock3D):
                sample = up_block(sample, causal=self.causal, timestep=scaled_timestep, generator=generator)
            elif isinstance(up_block, ResnetBlock3D):
                sample = up_block(sample, causal=self.causal, generator=generator)
            else:
                sample = up_block(sample, causal=self.causal)

        sample = self.conv_norm_out(sample)

        if self.timestep_conditioning:
            embed = self.last_time_embedder(timestep=scaled_timestep.flatten(), hidden_dtype=sample.dtype)
            embed = embed.view(batch_size, embed.shape[-1], 1, 1, 1)
            shift, scale = _ada_values(self.last_scale_shift_table, embed, sample)
            sample = sample * (1 + scale) + shift

        sample = self.conv_act(sample)
        sample = self.conv_out(sample, causal=self.causal)
        return unpatchify(sample, patch_size_hw=self.patch_size, patch_size_t=1)


class VideoEncoderConfigurator:
    """Configurator for creating a video VAE Encoder from a configuration dictionary."""

    @classmethod
    def from_config(cls, config: dict) -> VideoEncoder:
        config = config.get("vae", config)
        return VideoEncoder(
            convolution_dimensions=config.get("dims", 3),
            in_channels=config.get("in_channels", 3),
            out_channels=config.get("latent_channels", 128),
            encoder_spatial_padding_mode=PaddingModeType(config.get("encoder_spatial_padding_mode", "zeros")),
            encoder_blocks=config.get("encoder_blocks", []),
            patch_size=config.get("patch_size", 4),
            norm_layer=NormLayerType(config.get("norm_layer", "pixel_norm")),
            latent_log_var=LogVarianceType(config.get("latent_log_var", "uniform")),
        )


class VideoDecoderConfigurator:
    """Configurator for creating a video VAE Decoder from a configuration dictionary."""

    @classmethod
    def from_config(cls, config: dict) -> VideoDecoder:
        config = config.get("vae", config)
        return VideoDecoder(
            convolution_dimensions=config.get("dims", 3),
            in_channels=config.get("latent_channels", 128),
            decoder_spatial_padding_mode=PaddingModeType(config.get("decoder_spatial_padding_mode", "reflect")),
            out_channels=config.get("out_channels", 3),
            decoder_blocks=config.get("decoder_blocks", []),
            patch_size=config.get("patch_size", 4),
            norm_layer=NormLayerType(config.get("norm_layer", "pixel_norm")),
            causal=config.get("causal_decoder", False),
            timestep_conditioning=config.get("timestep_conditioning", True),
            base_channels=config.get("decoder_base_channels", 128),
        )


class LTX2VideoEncoder(nn.Module):
    """LTX-2 Video Encoder wrapper for FastVideo compatibility."""

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.model: VideoEncoder = VideoEncoderConfigurator.from_config(config)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        return self.model(sample)


class LTX2VideoDecoder(nn.Module):
    """LTX-2 Video Decoder wrapper for FastVideo compatibility."""

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.model: VideoDecoder = VideoDecoderConfigurator.from_config(config)

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        return self.model(sample, timestep=timestep, generator=generator)


def _is_ltx2_vae_codec(name: str, submodule: nn.Module) -> bool:
    return name in {"encoder", "decoder"} and isinstance(submodule, (VideoEncoder, VideoDecoder))


class LTX2CausalVideoAutoencoder(nn.Module):
    """
    LTX-2 VAE that exposes FastVideo's VAE encode/decode interface.
    Supports tiled decoding to reduce memory usage for high-resolution videos.
    """

    # LTX-2 VAE scale factors
    TIME_SCALE: int = 8
    SPATIAL_SCALE: int = 32
    _compile_conditions = [_is_ltx2_vae_codec]

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.config = config
        self.encoder = VideoEncoderConfigurator.from_config(config)
        self.decoder = VideoDecoderConfigurator.from_config(config)
        self._use_tiling: bool = False
        self._use_channels_last_3d: bool = False

        if envs.FASTVIDEO_LTX2_VAE_CHANNELS_LAST_3D.get():
            self.enable_channels_last_3d()

    def _as_channels_last_3d(self, tensor: torch.Tensor) -> torch.Tensor:
        if not self._use_channels_last_3d or tensor.ndim != 5 or tensor.is_contiguous(
                memory_format=torch.channels_last_3d):
            return tensor
        return tensor.contiguous(memory_format=torch.channels_last_3d)

    def _set_memory_format(self, memory_format: torch.memory_format) -> None:
        self._use_channels_last_3d = memory_format == torch.channels_last_3d
        self.encoder.to(memory_format=memory_format)
        self.decoder.to(memory_format=memory_format)

    def enable_channels_last_3d(self) -> None:
        """Enable channels-last layout for 3D VAE convolutions."""
        self._set_memory_format(torch.channels_last_3d)

    def disable_channels_last_3d(self) -> None:
        """Restore contiguous layout for 3D VAE convolutions."""
        self._set_memory_format(torch.contiguous_format)

    def encode(self, x: torch.Tensor) -> DiagonalGaussianDistribution:
        means = self.encoder(self._as_channels_last_3d(x))
        return DiagonalGaussianDistribution(torch.cat([means, torch.zeros_like(means)], dim=1), deterministic=True)

    def decode(
        self,
        z: torch.Tensor,
        timestep: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Decode latents to video, using tiling if enabled."""
        z = self._as_channels_last_3d(z)
        if self._use_tiling:
            return torch.cat(list(self.tiled_decode(z, TilingConfig.default(), timestep, generator)), dim=2)
        return self.decoder(z, timestep=timestep, generator=generator)

    def enable_tiling(self) -> None:
        """Enable tiled decoding with default configuration."""
        self._use_tiling = True

    def disable_tiling(self) -> None:
        """Disable tiled decoding."""
        self._use_tiling = False

    def _prepare_tiles(
        self,
        latent: torch.Tensor,
        tiling_config: TilingConfig | None,
    ) -> List[Tile]:
        """Prepare tiles for tiled decoding based on tiling configuration."""
        splitters: List[SplitOperation] = [DEFAULT_SPLIT_OPERATION] * 5
        mappers: List[MappingOperation] = [DEFAULT_MAPPING_OPERATION] * 5

        if tiling_config is not None and tiling_config.spatial_config is not None:
            cfg = tiling_config.spatial_config
            tile_size = cfg.tile_size_in_pixels // self.SPATIAL_SCALE
            overlap = cfg.tile_overlap_in_pixels // self.SPATIAL_SCALE
            splitters[3:] = [split_in_spatial(tile_size, overlap)] * 2
            mappers[3:] = [to_mapping_operation(map_spatial_slice, self.SPATIAL_SCALE)] * 2

        if tiling_config is not None and tiling_config.temporal_config is not None:
            cfg = tiling_config.temporal_config
            tile_size = cfg.tile_size_in_frames // self.TIME_SCALE
            overlap = cfg.tile_overlap_in_frames // self.TIME_SCALE
            splitters[2] = split_in_temporal(tile_size, overlap)
            mappers[2] = to_mapping_operation(map_temporal_slice, self.TIME_SCALE)

        return create_tiles(latent.shape, splitters, mappers)

    def _group_tiles_by_temporal_slice(self, tiles: List[Tile]) -> List[List[Tile]]:
        """Group tiles by their temporal output slice."""
        return [list(group) for _, group in itertools.groupby(tiles, key=lambda tile: tile.out_coords[2])]

    def _accumulate_temporal_group_into_buffer(
        self,
        group_tiles: List[Tile],
        buffer: torch.Tensor,
        latent: torch.Tensor,
        timestep: torch.Tensor | None,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        """Decode and accumulate all tiles of a temporal group into a local buffer."""
        temporal_slice = group_tiles[0].out_coords[2]
        weights = torch.zeros_like(buffer)

        for tile in group_tiles:
            decoded_tile = self.decoder(latent[tile.in_coords], timestep, generator)
            mask = tile.blend_mask.to(device=buffer.device, dtype=buffer.dtype)
            temporal_offset = tile.out_coords[2].start - temporal_slice.start
            expected_temporal_len = tile.out_coords[2].stop - tile.out_coords[2].start
            actual_temporal_len = min(expected_temporal_len, decoded_tile.shape[2], buffer.shape[2] - temporal_offset)

            chunk_coords = (slice(None), slice(None), slice(temporal_offset, temporal_offset + actual_temporal_len),
                            tile.out_coords[3], tile.out_coords[4])
            mask_slice = mask[:, :, :actual_temporal_len, :, :] if mask.shape[2] > 1 else mask

            buffer[chunk_coords] += decoded_tile[:, :, :actual_temporal_len, :, :] * mask_slice
            weights[chunk_coords] += mask_slice

        return weights

    def tiled_decode(
        self,
        latent: torch.Tensor,
        tiling_config: TilingConfig | None = None,
        timestep: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Iterator[torch.Tensor]:
        """
        Decode a latent tensor (B, C, F', H', W') tile by tile, and yield the video as chunks (B, C, T, H, W) of
        consecutive frames as they become available.
        """
        full_video_shape = VideoLatentShape.from_torch_shape(latent.shape).upscale(self.TIME_SCALE, self.SPATIAL_SCALE)
        temporal_groups = self._group_tiles_by_temporal_slice(self._prepare_tiles(latent, tiling_config))

        previous_chunk = None
        previous_weights = None
        previous_temporal_slice = None

        for temporal_group_tiles in temporal_groups:
            curr_temporal_slice = temporal_group_tiles[0].out_coords[2]
            buffer_shape = full_video_shape._replace(frames=curr_temporal_slice.stop - curr_temporal_slice.start)
            buffer = torch.zeros(buffer_shape.to_torch_shape(), device=latent.device, dtype=latent.dtype)
            curr_weights = self._accumulate_temporal_group_into_buffer(
                group_tiles=temporal_group_tiles,
                buffer=buffer,
                latent=latent,
                timestep=timestep,
                generator=generator,
            )

            if previous_chunk is not None:
                # Blend with the previous temporal chunk, then yield the part of it that no later chunk overlaps
                yield_len = curr_temporal_slice.start - previous_temporal_slice.start
                overlap_len = previous_temporal_slice.stop - curr_temporal_slice.start
                if overlap_len > 0:
                    previous_chunk[:, :, yield_len:, :, :] += buffer[:, :, :overlap_len, :, :]
                    previous_weights[:, :, yield_len:, :, :] += curr_weights[:, :, :overlap_len, :, :]
                    buffer[:, :, :overlap_len, :, :] = previous_chunk[:, :, yield_len:, :, :]
                    curr_weights[:, :, :overlap_len, :, :] = previous_weights[:, :, yield_len:, :, :]
                previous_weights = previous_weights.clamp(min=1e-8)
                yield (previous_chunk / previous_weights)[:, :, :yield_len, :, :]

            previous_chunk = buffer
            previous_weights = curr_weights
            previous_temporal_slice = curr_temporal_slice

        if previous_chunk is not None:
            yield previous_chunk / previous_weights.clamp(min=1e-8)


# Entry point for model registry
EntryClass = LTX2CausalVideoAutoencoder
