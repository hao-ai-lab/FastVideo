# SPDX-License-Identifier: Apache-2.0
"""Native LTX-2 Audio VAE and Vocoder implementation for FastVideo."""

from __future__ import annotations

import math
from enum import Enum
from typing import Any, NamedTuple

import einops
import torch
import torch.nn as nn
import torch.nn.functional as F

LATENT_DOWNSAMPLE_FACTOR = 4
LRELU_SLOPE = 0.1


class NormType(Enum):
    """Normalization layer types: GROUP (GroupNorm) or PIXEL (per-location RMS norm)."""
    GROUP = "group"
    PIXEL = "pixel"


class AttentionType(Enum):
    VANILLA = "vanilla"
    LINEAR = "linear"
    NONE = "none"


class CausalityAxis(Enum):
    NONE = None
    WIDTH = "width"
    HEIGHT = "height"
    WIDTH_COMPATIBILITY = "width-compatibility"


class AudioLatentShape(NamedTuple):
    """Shape of audio in VAE latent space: (batch, channels, frames, mel_bins)."""
    batch: int
    channels: int
    frames: int
    mel_bins: int

    def to_torch_shape(self) -> torch.Size:
        return torch.Size([self.batch, self.channels, self.frames, self.mel_bins])

    @staticmethod
    def from_torch_shape(shape: torch.Size) -> AudioLatentShape:
        return AudioLatentShape(shape[0], shape[1], shape[2], shape[3])


class PixelNorm(nn.Module):
    """Per-pixel (per-location) RMS normalization layer."""

    def __init__(self, dim: int = 1, eps: float = 1e-8) -> None:
        super().__init__()
        self.dim, self.eps = dim, eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / torch.sqrt(torch.mean(x**2, dim=self.dim, keepdim=True) + self.eps)


def build_normalization_layer(in_channels: int, *, num_groups: int = 32,
                              normtype: NormType = NormType.GROUP) -> nn.Module:
    if normtype == NormType.GROUP:
        return nn.GroupNorm(num_groups=num_groups, num_channels=in_channels, eps=1e-6, affine=True)
    if normtype == NormType.PIXEL:
        return PixelNorm(dim=1, eps=1e-6)
    raise ValueError(f"Invalid normalization type: {normtype}")


class PerChannelStatistics(nn.Module):
    def __init__(self, latent_channels: int = 128) -> None:
        super().__init__()
        self.register_buffer("std-of-means", torch.empty(latent_channels))
        self.register_buffer("mean-of-means", torch.empty(latent_channels))

    def un_normalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.get_buffer("std-of-means").to(x) + self.get_buffer("mean-of-means").to(x)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.get_buffer("mean-of-means").to(x)) / self.get_buffer("std-of-means").to(x)


class AudioPatchifier:
    def __init__(self, patch_size: int = 1, sample_rate: int = 16000, hop_length: int = 160,
                 audio_latent_downsample_factor: int = 4, is_causal: bool = True) -> None:
        self.patch_size, self.sample_rate, self.hop_length = patch_size, sample_rate, hop_length
        self.audio_latent_downsample_factor, self.is_causal = audio_latent_downsample_factor, is_causal

    def patchify(self, audio_latents: torch.Tensor) -> torch.Tensor:
        return einops.rearrange(audio_latents, "b c t f -> b t (c f)")

    def unpatchify(self, audio_latents: torch.Tensor, output_shape: AudioLatentShape) -> torch.Tensor:
        return einops.rearrange(audio_latents, "b t (c f) -> b c t f", c=output_shape.channels, f=output_shape.mel_bins)


class CausalConv2d(nn.Module):
    """A 2D convolution whose output at time t only depends on inputs at time t and earlier."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int | tuple[int, int], stride: int = 1,
                 dilation: int | tuple[int, int] = 1, groups: int = 1, bias: bool = True,
                 causality_axis: CausalityAxis = CausalityAxis.HEIGHT) -> None:
        super().__init__()
        self.causality_axis = causality_axis
        kernel_size = nn.modules.utils._pair(kernel_size)
        dilation = nn.modules.utils._pair(dilation)
        ph, pw = (kernel_size[0] - 1) * dilation[0], (kernel_size[1] - 1) * dilation[1]
        # The padding tuple for F.pad is (pad_left, pad_right, pad_top, pad_bottom)
        if causality_axis == CausalityAxis.NONE:
            self.padding = (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)
        elif causality_axis in (CausalityAxis.WIDTH, CausalityAxis.WIDTH_COMPATIBILITY):
            self.padding = (pw, 0, ph // 2, ph - ph // 2)
        elif causality_axis == CausalityAxis.HEIGHT:
            self.padding = (pw // 2, pw - pw // 2, ph, 0)
        else:
            raise ValueError(f"Invalid causality_axis: {causality_axis}")
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=0, dilation=dilation,
                              groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, self.padding))


def make_conv2d(in_channels: int, out_channels: int, kernel_size: int | tuple[int, int], stride: int = 1,
                padding: tuple[int, int, int, int] | None = None, dilation: int = 1, groups: int = 1,
                bias: bool = True, causality_axis: CausalityAxis | None = None) -> nn.Module:
    """Create a 2D convolution layer that can be either causal or non-causal."""
    if causality_axis is not None:
        return CausalConv2d(in_channels, out_channels, kernel_size, stride, dilation, groups, bias, causality_axis)
    if padding is None:
        padding = kernel_size // 2 if isinstance(kernel_size, int) else tuple(k // 2 for k in kernel_size)
    return nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)


class AttnBlock(nn.Module):
    """Vanilla self-attention block for 2D features."""

    def __init__(self, in_channels: int, norm_type: NormType = NormType.GROUP) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.norm = build_normalization_layer(in_channels, normtype=norm_type)
        self.q = nn.Conv2d(in_channels, in_channels, 1)
        self.k = nn.Conv2d(in_channels, in_channels, 1)
        self.v = nn.Conv2d(in_channels, in_channels, 1)
        self.proj_out = nn.Conv2d(in_channels, in_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_ = self.norm(x)
        q, k, v = self.q(h_), self.k(h_), self.v(h_)
        b, c, h, w = q.shape
        q = q.reshape(b, c, h * w).permute(0, 2, 1).contiguous()  # b, hw, c
        k = k.reshape(b, c, h * w).contiguous()  # b, c, hw
        attn = F.softmax(torch.bmm(q, k) * (int(c)**(-0.5)), dim=2)  # b, hw, hw
        v = v.reshape(b, c, h * w).contiguous()
        h_ = torch.bmm(v, attn.permute(0, 2, 1).contiguous()).reshape(b, c, h, w)
        return x + self.proj_out(h_)


def make_attn(in_channels: int, attn_type: AttentionType = AttentionType.VANILLA,
              norm_type: NormType = NormType.GROUP) -> nn.Module:
    if attn_type == AttentionType.VANILLA:
        return AttnBlock(in_channels, norm_type=norm_type)
    if attn_type == AttentionType.NONE:
        return nn.Identity()
    if attn_type == AttentionType.LINEAR:
        raise NotImplementedError(f"Attention type {attn_type.value} is not supported yet.")
    raise ValueError(f"Unknown attention type: {attn_type}")


class ResnetBlock(nn.Module):
    def __init__(self, *, in_channels: int, out_channels: int | None = None, conv_shortcut: bool = False,
                 dropout: float = 0.0, temb_channels: int = 512, norm_type: NormType = NormType.GROUP,
                 causality_axis: CausalityAxis = CausalityAxis.HEIGHT) -> None:
        super().__init__()
        if causality_axis != CausalityAxis.NONE and norm_type == NormType.GROUP:
            raise ValueError("Causal ResnetBlock with GroupNorm is not supported.")
        self.causality_axis = causality_axis
        self.in_channels = in_channels
        self.out_channels = in_channels if out_channels is None else out_channels
        self.use_conv_shortcut = conv_shortcut
        self.norm1 = build_normalization_layer(in_channels, normtype=norm_type)
        self.non_linearity = nn.SiLU()
        self.conv1 = make_conv2d(in_channels, self.out_channels, 3, causality_axis=causality_axis)
        if temb_channels > 0:
            self.temb_proj = nn.Linear(temb_channels, self.out_channels)
        self.norm2 = build_normalization_layer(self.out_channels, normtype=norm_type)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = make_conv2d(self.out_channels, self.out_channels, 3, causality_axis=causality_axis)
        if self.in_channels != self.out_channels:
            if conv_shortcut:
                self.conv_shortcut = make_conv2d(in_channels, self.out_channels, 3, causality_axis=causality_axis)
            else:
                self.nin_shortcut = make_conv2d(in_channels, self.out_channels, 1, causality_axis=causality_axis)

    def forward(self, x: torch.Tensor, temb: torch.Tensor | None = None) -> torch.Tensor:
        h = self.conv1(self.non_linearity(self.norm1(x)))
        if temb is not None:
            h = h + self.temb_proj(self.non_linearity(temb))[:, :, None, None]
        h = self.conv2(self.dropout(self.non_linearity(self.norm2(h))))
        if self.in_channels != self.out_channels:
            x = self.conv_shortcut(x) if self.use_conv_shortcut else self.nin_shortcut(x)
        return x + h


class Downsample(nn.Module):
    """Downsampling layer with strided convolution or average pooling."""

    # (left, right, top, bottom)
    _PADS = {
        CausalityAxis.NONE: (0, 1, 0, 1),
        CausalityAxis.WIDTH: (2, 0, 0, 1),
        CausalityAxis.HEIGHT: (0, 1, 2, 0),
        CausalityAxis.WIDTH_COMPATIBILITY: (1, 0, 0, 1),
    }

    def __init__(self, in_channels: int, with_conv: bool, causality_axis: CausalityAxis = CausalityAxis.WIDTH) -> None:
        super().__init__()
        if causality_axis != CausalityAxis.NONE and not with_conv:
            raise ValueError("causality is only supported when `with_conv=True`.")
        self.with_conv, self.causality_axis = with_conv, causality_axis
        if with_conv:
            self.conv = nn.Conv2d(in_channels, in_channels, 3, stride=2, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.with_conv:
            return F.avg_pool2d(x, 2, stride=2)
        pad = self._PADS.get(self.causality_axis)
        if pad is None:
            raise ValueError(f"Invalid causality_axis: {self.causality_axis}")
        return self.conv(F.pad(x, pad, mode="constant", value=0))


class Upsample(nn.Module):
    def __init__(self, in_channels: int, with_conv: bool, causality_axis: CausalityAxis = CausalityAxis.HEIGHT) -> None:
        super().__init__()
        self.with_conv, self.causality_axis = with_conv, causality_axis
        if with_conv:
            self.conv = make_conv2d(in_channels, in_channels, 3, causality_axis=causality_axis)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        if not self.with_conv:
            return x
        x = self.conv(x)
        # Drop FIRST element in the causal axis to undo encoder's padding
        if self.causality_axis == CausalityAxis.HEIGHT:
            return x[:, :, 1:, :]
        if self.causality_axis == CausalityAxis.WIDTH:
            return x[:, :, :, 1:]
        if self.causality_axis in (CausalityAxis.NONE, CausalityAxis.WIDTH_COMPATIBILITY):
            return x
        raise ValueError(f"Invalid causality_axis: {self.causality_axis}")


def _build_stage(block_in: int, block_out: int, num_blocks: int, use_attn: bool, attn_type: AttentionType,
                 **block_kwargs) -> tuple[nn.Module, int]:
    """``num_blocks`` ResNet blocks, each followed by attention when ``use_attn``, and the output channel count."""
    stage = nn.Module()
    stage.block, stage.attn = nn.ModuleList(), nn.ModuleList()
    for _ in range(num_blocks):
        stage.block.append(ResnetBlock(in_channels=block_in, out_channels=block_out, **block_kwargs))
        block_in = block_out
        if use_attn:
            stage.attn.append(make_attn(block_in, attn_type=attn_type, norm_type=block_kwargs["norm_type"]))
    return stage, block_in


def _run_stage(stage: nn.Module, h: torch.Tensor) -> torch.Tensor:
    for block_idx, block in enumerate(stage.block):
        h = block(h, temb=None)
        if stage.attn:
            h = stage.attn[block_idx](h)
    return h


def build_downsampling_path(*, ch: int, ch_mult: tuple[int, ...], num_resolutions: int, num_res_blocks: int,
                            resolution: int, temb_channels: int, dropout: float, norm_type: NormType,
                            causality_axis: CausalityAxis, attn_type: AttentionType, attn_resolutions: set[int],
                            resamp_with_conv: bool) -> tuple[nn.ModuleList, int]:
    """Build the downsampling path; returns it with its output channel count."""
    down_modules = nn.ModuleList()
    curr_res = resolution
    in_ch_mult = (1, *tuple(ch_mult))
    block_in = ch
    for level in range(num_resolutions):
        stage, block_in = _build_stage(ch * in_ch_mult[level], ch * ch_mult[level], num_res_blocks,
                                       curr_res in attn_resolutions, attn_type, temb_channels=temb_channels,
                                       dropout=dropout, norm_type=norm_type, causality_axis=causality_axis)
        if level != num_resolutions - 1:
            stage.downsample = Downsample(block_in, resamp_with_conv, causality_axis=causality_axis)
            curr_res = curr_res // 2
        down_modules.append(stage)
    return down_modules, block_in


def build_upsampling_path(*, ch: int, ch_mult: tuple[int, ...], num_resolutions: int, num_res_blocks: int,
                          resolution: int, temb_channels: int, dropout: float, norm_type: NormType,
                          causality_axis: CausalityAxis, attn_type: AttentionType, attn_resolutions: set[int],
                          resamp_with_conv: bool, initial_block_channels: int) -> tuple[nn.ModuleList, int]:
    """Build the upsampling path (index 0 = highest resolution, run in reverse) and its output channel count."""
    up_modules = nn.ModuleList()
    block_in = initial_block_channels
    curr_res = resolution // (2**(num_resolutions - 1))
    for level in reversed(range(num_resolutions)):
        stage, block_in = _build_stage(block_in, ch * ch_mult[level], num_res_blocks + 1,
                                       curr_res in attn_resolutions, attn_type, temb_channels=temb_channels,
                                       dropout=dropout, norm_type=norm_type, causality_axis=causality_axis)
        if level != 0:
            stage.upsample = Upsample(block_in, resamp_with_conv, causality_axis=causality_axis)
            curr_res *= 2
        up_modules.insert(0, stage)
    return up_modules, block_in


def build_mid_block(channels: int, temb_channels: int, dropout: float, norm_type: NormType,
                    causality_axis: CausalityAxis, attn_type: AttentionType, add_attention: bool) -> nn.Module:
    """Build the middle block with two ResNet blocks and optional attention."""
    mid = nn.Module()
    block_kwargs = dict(in_channels=channels, out_channels=channels, temb_channels=temb_channels, dropout=dropout,
                        norm_type=norm_type, causality_axis=causality_axis)
    mid.block_1 = ResnetBlock(**block_kwargs)
    mid.attn_1 = make_attn(channels, attn_type=attn_type, norm_type=norm_type) if add_attention else nn.Identity()
    mid.block_2 = ResnetBlock(**block_kwargs)
    return mid


def run_mid_block(mid: nn.Module, features: torch.Tensor) -> torch.Tensor:
    return mid.block_2(mid.attn_1(mid.block_1(features, temb=None)), temb=None)


class AudioEncoder(nn.Module):
    """Compresses spectrograms (batch, channels, time, frequency) into latents (batch, channels, frames, mel_bins)."""

    def __init__(self, *, ch: int, ch_mult: tuple[int, ...] = (1, 2, 4, 8), num_res_blocks: int,
                 attn_resolutions: set[int], dropout: float = 0.0, resamp_with_conv: bool = True,
                 in_channels: int, resolution: int, z_channels: int, double_z: bool = True,
                 attn_type: AttentionType = AttentionType.VANILLA, mid_block_add_attention: bool = True,
                 norm_type: NormType = NormType.GROUP, causality_axis: CausalityAxis = CausalityAxis.WIDTH,
                 sample_rate: int = 16000, mel_hop_length: int = 160, n_fft: int = 1024,
                 is_causal: bool = True, mel_bins: int = 64, **_ignore_kwargs) -> None:
        super().__init__()
        self.per_channel_statistics = PerChannelStatistics(latent_channels=ch)
        self.sample_rate, self.mel_hop_length, self.n_fft = sample_rate, mel_hop_length, n_fft
        self.is_causal, self.mel_bins = is_causal, mel_bins
        self.patchifier = AudioPatchifier(1, sample_rate, mel_hop_length, LATENT_DOWNSAMPLE_FACTOR, is_causal)
        self.ch, self.temb_ch, self.num_resolutions, self.num_res_blocks = ch, 0, len(ch_mult), num_res_blocks
        self.resolution, self.in_channels = resolution, in_channels
        self.z_channels, self.double_z = z_channels, double_z
        self.norm_type, self.causality_axis, self.attn_type = norm_type, causality_axis, attn_type

        self.conv_in = make_conv2d(in_channels, ch, 3, causality_axis=causality_axis)
        self.non_linearity = nn.SiLU()
        path_kwargs = dict(dropout=dropout, norm_type=norm_type, causality_axis=causality_axis, attn_type=attn_type,
                           temb_channels=self.temb_ch)
        self.down, block_in = build_downsampling_path(
            ch=ch, ch_mult=ch_mult, num_resolutions=self.num_resolutions, num_res_blocks=num_res_blocks,
            resolution=resolution, attn_resolutions=attn_resolutions, resamp_with_conv=resamp_with_conv, **path_kwargs)
        self.mid = build_mid_block(block_in, add_attention=mid_block_add_attention, **path_kwargs)
        self.norm_out = build_normalization_layer(block_in, normtype=norm_type)
        self.conv_out = make_conv2d(block_in, 2 * z_channels if double_z else z_channels, 3,
                                    causality_axis=causality_axis)

    def forward(self, spectrogram: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(spectrogram)
        for level, stage in enumerate(self.down):
            h = _run_stage(stage, h)
            if level != self.num_resolutions - 1:
                h = stage.downsample(h)
        h = run_mid_block(self.mid, h)
        means = self.conv_out(self.non_linearity(self.norm_out(h))).chunk(2, dim=1)[0]
        normalized = self.per_channel_statistics.normalize(self.patchifier.patchify(means))
        return self.patchifier.unpatchify(normalized, AudioLatentShape.from_torch_shape(means.shape))


class AudioDecoder(nn.Module):
    """Symmetric decoder that reconstructs audio spectrograms from latent features."""

    def __init__(self, *, ch: int, out_ch: int, ch_mult: tuple[int, ...] = (1, 2, 4, 8), num_res_blocks: int,
                 attn_resolutions: set[int], resolution: int, z_channels: int,
                 norm_type: NormType = NormType.GROUP, causality_axis: CausalityAxis = CausalityAxis.WIDTH,
                 dropout: float = 0.0, mid_block_add_attention: bool = True,
                 sample_rate: int = 16000, mel_hop_length: int = 160, is_causal: bool = True,
                 mel_bins: int | None = None) -> None:
        super().__init__()
        self.per_channel_statistics = PerChannelStatistics(latent_channels=ch)
        self.sample_rate, self.mel_hop_length = sample_rate, mel_hop_length
        self.is_causal, self.mel_bins = is_causal, mel_bins
        self.patchifier = AudioPatchifier(1, sample_rate, mel_hop_length, LATENT_DOWNSAMPLE_FACTOR, is_causal)
        self.ch, self.temb_ch, self.num_resolutions, self.num_res_blocks = ch, 0, len(ch_mult), num_res_blocks
        self.resolution, self.out_ch, self.give_pre_end, self.tanh_out = resolution, out_ch, False, False
        self.norm_type, self.z_channels, self.channel_multipliers = norm_type, z_channels, ch_mult
        self.attn_resolutions, self.causality_axis = attn_resolutions, causality_axis
        self.attn_type = AttentionType.VANILLA

        base_ch = ch * ch_mult[-1]
        base_res = resolution // (2 ** (self.num_resolutions - 1))
        self.z_shape = (1, z_channels, base_res, base_res)
        self.conv_in = make_conv2d(z_channels, base_ch, 3, causality_axis=causality_axis)
        self.non_linearity = nn.SiLU()
        path_kwargs = dict(dropout=dropout, norm_type=norm_type, causality_axis=causality_axis,
                           attn_type=self.attn_type, temb_channels=self.temb_ch)
        self.mid = build_mid_block(base_ch, add_attention=mid_block_add_attention, **path_kwargs)
        self.up, block_in = build_upsampling_path(
            ch=ch, ch_mult=ch_mult, num_resolutions=self.num_resolutions, num_res_blocks=num_res_blocks,
            resolution=resolution, attn_resolutions=attn_resolutions, resamp_with_conv=True,
            initial_block_channels=base_ch, **path_kwargs)
        self.norm_out = build_normalization_layer(block_in, normtype=norm_type)
        self.conv_out = make_conv2d(block_in, out_ch, 3, causality_axis=causality_axis)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        shape = AudioLatentShape.from_torch_shape(sample.shape)
        x = self.per_channel_statistics.un_normalize(self.patchifier.patchify(sample))
        x = self.patchifier.unpatchify(x, shape)
        target_t = shape.frames * LATENT_DOWNSAMPLE_FACTOR
        if self.causality_axis != CausalityAxis.NONE:
            target_t = max(target_t - (LATENT_DOWNSAMPLE_FACTOR - 1), 1)
        target_f = self.mel_bins if self.mel_bins is not None else shape.mel_bins

        h = run_mid_block(self.mid, self.conv_in(x))
        for level in reversed(range(self.num_resolutions)):
            stage = self.up[level]
            h = _run_stage(stage, h)
            if level != 0 and hasattr(stage, "upsample"):
                h = stage.upsample(h)
        if not self.give_pre_end:
            h = self.conv_out(self.non_linearity(self.norm_out(h)))
            if self.tanh_out:
                h = torch.tanh(h)

        # Crop, then pad, to the target dimensions for variable-length audio
        h = h[:, :self.out_ch, :target_t, :target_f]
        pad_t, pad_f = max(target_t - h.shape[2], 0), max(target_f - h.shape[3], 0)
        if pad_t or pad_f:
            h = F.pad(h, (0, pad_f, 0, pad_t))
        return h


# ---- Vocoder & BigVGAN v2 / BWE ----


def get_padding(kernel_size: int, dilation: int = 1) -> int:
    return int((kernel_size * dilation - dilation) / 2)


def _sinc(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x == 0, torch.tensor(1.0, device=x.device, dtype=x.dtype), torch.sin(math.pi * x) / math.pi / x)


def kaiser_sinc_filter1d(cutoff: float, half_width: float, kernel_size: int) -> torch.Tensor:
    even = kernel_size % 2 == 0
    half_size = kernel_size // 2
    delta_f = 4 * half_width
    amplitude = 2.285 * (half_size - 1) * math.pi * delta_f + 7.95
    if amplitude > 50.0:
        beta = 0.1102 * (amplitude - 8.7)
    elif amplitude >= 21.0:
        beta = 0.5842 * (amplitude - 21)**0.4 + 0.07886 * (amplitude - 21.0)
    else:
        beta = 0.0
    window = torch.kaiser_window(kernel_size, beta=beta, periodic=False)
    time = (torch.arange(-half_size, half_size) + 0.5 if even else torch.arange(kernel_size) - half_size)
    if cutoff == 0:
        filter_ = torch.zeros_like(time)
    else:
        filter_ = 2 * cutoff * window * _sinc(2 * cutoff * time)
        filter_ /= filter_.sum()
    return filter_.view(1, 1, kernel_size)


class LowPassFilter1d(nn.Module):
    def __init__(self, cutoff: float = 0.5, half_width: float = 0.6, stride: int = 1,
                 padding: bool = True, padding_mode: str = "replicate", kernel_size: int = 12) -> None:
        super().__init__()
        self.kernel_size, self.even = kernel_size, kernel_size % 2 == 0
        self.pad_left, self.pad_right = kernel_size // 2 - int(self.even), kernel_size // 2
        self.stride, self.padding, self.padding_mode = stride, padding, padding_mode
        self.register_buffer("filter", kaiser_sinc_filter1d(cutoff, half_width, kernel_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        if self.padding:
            x = F.pad(x, (self.pad_left, self.pad_right), mode=self.padding_mode)
        return F.conv1d(x, self.filter.expand(c, -1, -1), stride=self.stride, groups=c)


class UpSample1d(nn.Module):
    def __init__(self, ratio: int = 2, kernel_size: int | None = None, persistent: bool = True,
                 window_type: str = "kaiser") -> None:
        super().__init__()
        self.ratio = self.stride = ratio
        if window_type == "hann":
            rolloff, lowpass_filter_width = 0.99, 6
            width = math.ceil(lowpass_filter_width / rolloff)
            self.kernel_size, self.pad = 2 * width * ratio + 1, width
            self.pad_left, self.pad_right = 2 * width * ratio, self.kernel_size - ratio
            time_axis = (torch.arange(self.kernel_size) / ratio - width) * rolloff
            time_clamped = time_axis.clamp(-lowpass_filter_width, lowpass_filter_width)
            window = torch.cos(time_clamped * math.pi / lowpass_filter_width / 2)**2
            filt = (torch.sinc(time_axis) * window * rolloff / ratio).view(1, 1, -1)
        else:
            self.kernel_size = int(6 * ratio // 2) * 2 if kernel_size is None else kernel_size
            self.pad = self.kernel_size // ratio - 1
            self.pad_left = self.pad * ratio + (self.kernel_size - ratio) // 2
            self.pad_right = self.pad * ratio + (self.kernel_size - ratio + 1) // 2
            filt = kaiser_sinc_filter1d(0.5 / ratio, 0.6 / ratio, self.kernel_size)
        self.register_buffer("filter", filt, persistent=persistent)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        filt = self.filter.to(dtype=x.dtype, device=x.device).expand(c, -1, -1)
        x = F.pad(x, (self.pad, self.pad), mode="replicate")
        x = self.ratio * F.conv_transpose1d(x, filt, stride=self.stride, groups=c)
        return x[..., self.pad_left:-self.pad_right]


class DownSample1d(nn.Module):
    def __init__(self, ratio: int = 2, kernel_size: int | None = None) -> None:
        super().__init__()
        self.ratio = ratio
        self.kernel_size = int(6 * ratio // 2) * 2 if kernel_size is None else kernel_size
        self.lowpass = LowPassFilter1d(0.5 / ratio, 0.6 / ratio, stride=ratio, kernel_size=self.kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lowpass(x)


class Activation1d(nn.Module):
    def __init__(self, activation: nn.Module, up_ratio: int = 2, down_ratio: int = 2,
                 up_kernel_size: int = 12, down_kernel_size: int = 12) -> None:
        super().__init__()
        self.act = activation
        self.upsample = UpSample1d(up_ratio, up_kernel_size)
        self.downsample = DownSample1d(down_ratio, down_kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.downsample(self.act(self.upsample(x)))


def _snake_parameter(in_features: int, alpha: float, trainable: bool, logscale: bool) -> nn.Parameter:
    init = torch.zeros(in_features) if logscale else torch.ones(in_features) * alpha
    return nn.Parameter(init, requires_grad=trainable)


class Snake(nn.Module):
    def __init__(self, in_features: int, alpha: float = 1.0, alpha_trainable: bool = True,
                 alpha_logscale: bool = True) -> None:
        super().__init__()
        self.alpha_logscale, self.eps = alpha_logscale, 1e-9
        self.alpha = _snake_parameter(in_features, alpha, alpha_trainable, alpha_logscale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.unsqueeze(0).unsqueeze(-1)
        if self.alpha_logscale:
            alpha = torch.exp(alpha)
        return x + (1.0 / (alpha + self.eps)) * torch.sin(x * alpha).pow(2)


class SnakeBeta(nn.Module):
    def __init__(self, in_features: int, alpha: float = 1.0, alpha_trainable: bool = True,
                 alpha_logscale: bool = True) -> None:
        super().__init__()
        self.alpha_logscale, self.eps = alpha_logscale, 1e-9
        self.alpha = _snake_parameter(in_features, alpha, alpha_trainable, alpha_logscale)
        self.beta = _snake_parameter(in_features, alpha, alpha_trainable, alpha_logscale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha, beta = self.alpha.unsqueeze(0).unsqueeze(-1), self.beta.unsqueeze(0).unsqueeze(-1)
        if self.alpha_logscale:
            alpha, beta = torch.exp(alpha), torch.exp(beta)
        return x + (1.0 / (beta + self.eps)) * torch.sin(x * alpha).pow(2)


class ResBlock1(nn.Module):
    """1D ResBlock for vocoder with dilated convolutions."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: tuple[int, int, int] = (1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList([
            nn.Conv1d(channels, channels, kernel_size, 1, dilation=dilation[i], padding="same") for i in range(3)
        ])
        self.convs2 = nn.ModuleList([
            nn.Conv1d(channels, channels, kernel_size, 1, dilation=1, padding="same") for _ in range(3)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv1, conv2 in zip(self.convs1, self.convs2, strict=True):
            x = conv2(F.leaky_relu(conv1(F.leaky_relu(x, LRELU_SLOPE)), LRELU_SLOPE)) + x
        return x


class ResBlock2(nn.Module):
    """1D ResBlock for vocoder; uses only the first two dilations."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: tuple[int, int] = (1, 3)):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(channels, channels, kernel_size, 1, dilation=dilation[i], padding="same") for i in range(2)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv in self.convs:
            x = conv(F.leaky_relu(x, LRELU_SLOPE)) + x
        return x


class AMPBlock1(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: tuple[int, int, int] = (1, 3, 5),
                 activation: str = "snake") -> None:
        super().__init__()
        act_cls = SnakeBeta if activation == "snakebeta" else Snake

        def convs(rates):
            return nn.ModuleList([
                nn.Conv1d(channels, channels, kernel_size, 1, dilation=rate, padding=get_padding(kernel_size, rate))
                for rate in rates
            ])

        self.convs1 = convs([dilation[i] for i in range(3)])
        self.convs2 = convs([1, 1, 1])
        self.acts1 = nn.ModuleList([Activation1d(act_cls(channels)) for _ in range(3)])
        self.acts2 = nn.ModuleList([Activation1d(act_cls(channels)) for _ in range(3)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2, a1, a2 in zip(self.convs1, self.convs2, self.acts1, self.acts2, strict=True):
            x = x + c2(a2(c1(a1(x))))
        return x


class Vocoder(nn.Module):
    """Synthesizes waveforms (batch, out_channels, samples) from mel spectrograms (batch, channels, time, mel_bins)."""

    def __init__(self, resblock_kernel_sizes: list[int] | None = None, upsample_rates: list[int] | None = None,
                 upsample_kernel_sizes: list[int] | None = None, resblock_dilation_sizes: list[list[int]] | None = None,
                 upsample_initial_channel: int = 1024, stereo: bool = True, resblock: str = "1",
                 output_sample_rate: int = 24000, activation: str = "snake", use_tanh_at_final: bool = True,
                 apply_final_activation: bool = True, use_bias_at_final: bool = True) -> None:
        super().__init__()
        ks_list = [3, 7, 11] if resblock_kernel_sizes is None else resblock_kernel_sizes
        rates = [6, 5, 2, 2, 2] if upsample_rates is None else upsample_rates
        up_ks = [16, 15, 8, 4, 4] if upsample_kernel_sizes is None else upsample_kernel_sizes
        dils = [[1, 3, 5]] * 3 if resblock_dilation_sizes is None else resblock_dilation_sizes

        self.output_sample_rate = output_sample_rate
        self.num_kernels, self.num_upsamples = len(ks_list), len(rates)
        self.use_tanh_at_final, self.apply_final_activation = use_tanh_at_final, apply_final_activation
        self.is_amp = resblock == "AMP1"

        self.conv_pre = nn.Conv1d(128 if stereo else 64, upsample_initial_channel, 7, 1, padding=3)
        self.ups = nn.ModuleList([
            nn.ConvTranspose1d(upsample_initial_channel // (2**i), upsample_initial_channel // (2**(i + 1)), k, r,
                               padding=(k - r) // 2)
            for i, (r, k) in enumerate(zip(rates, up_ks, strict=True))
        ])
        rb_cls = ResBlock1 if resblock == "1" else (AMPBlock1 if self.is_amp else ResBlock2)
        rb_kw = {"activation": activation} if self.is_amp else {}
        self.resblocks = nn.ModuleList([
            rb_cls(upsample_initial_channel // (2**(i + 1)), k, d, **rb_kw)
            for i in range(self.num_upsamples)
            for k, d in zip(ks_list, dils, strict=True)
        ])
        final_ch = upsample_initial_channel // (2**self.num_upsamples)
        self.act_post: nn.Module = Activation1d(SnakeBeta(final_ch)) if self.is_amp else nn.LeakyReLU()
        self.conv_post = nn.Conv1d(final_ch, 2 if stereo else 1, 7, 1, padding=3, bias=use_bias_at_final)
        self.upsample_factor = math.prod(layer.stride[0] for layer in self.ups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(2, 3)
        if x.dim() == 4:
            assert x.shape[1] == 2, "Input must have 2 channels for stereo"
            x = einops.rearrange(x, "b s c t -> b (s c) t")
        x = self.conv_pre(x)
        for i, up in enumerate(self.ups):
            x = up(x if self.is_amp else F.leaky_relu(x, LRELU_SLOPE))
            base = i * self.num_kernels
            x = torch.stack([self.resblocks[base + k](x) for k in range(self.num_kernels)], dim=0).mean(dim=0)
        x = self.conv_post(self.act_post(x))
        if self.apply_final_activation:
            return torch.tanh(x) if self.use_tanh_at_final else torch.clamp(x, -1, 1)
        return x


# The BWE mel front-end buffers below are built deterministically because ``VocoderLoader`` loads with ``strict=False``:
# a checkpoint that omits them would otherwise leave zero placeholders and silently feed BWE a constant-zero magnitude.
def _build_stft_basis(filter_length: int, win_length: int) -> torch.Tensor:
    """Hann-windowed FFT basis used by ``_STFTFn`` as a Conv1d kernel: real rows, then imaginary rows.

    Shape ``(2*(filter_length//2 + 1), 1, filter_length)``, float32.
    """
    fft_basis = torch.fft.fft(torch.eye(filter_length, dtype=torch.float32))[:filter_length // 2 + 1]
    window = torch.hann_window(win_length, periodic=True, dtype=torch.float32)
    if win_length < filter_length:
        pad_left = (filter_length - win_length) // 2
        window = F.pad(window, (pad_left, filter_length - win_length - pad_left))
    elif win_length > filter_length:
        window = window[:filter_length]
    windowed_basis = fft_basis * window.unsqueeze(0)
    return torch.cat([windowed_basis.real, windowed_basis.imag], dim=0).unsqueeze(1).contiguous()


def _build_mel_basis(sampling_rate: int, n_fft: int, n_mel_channels: int, fmin: float = 0.0,
                     fmax: float | None = None) -> torch.Tensor:
    """Slaney-normalised triangular mel filterbank, shape ``(n_mel_channels, n_fft // 2 + 1)``, float32."""
    if fmax is None:
        fmax = sampling_rate / 2.0
    freqs = torch.linspace(0.0, sampling_rate / 2.0, n_fft // 2 + 1, dtype=torch.float32)
    mel_lo, mel_hi = (2595.0 * math.log10(1.0 + hz / 700.0) for hz in (fmin, fmax))
    mel_edges = torch.linspace(mel_lo, mel_hi, n_mel_channels + 2, dtype=torch.float32)
    edges_hz = 700.0 * (torch.pow(torch.tensor(10.0), mel_edges / 2595.0) - 1.0)
    lo, ctr, hi = edges_hz[:-2, None], edges_hz[1:-1, None], edges_hz[2:, None]
    weights = torch.clamp(torch.minimum((freqs - lo) / (ctr - lo), (hi - freqs) / (hi - ctr)), min=0.0)
    return weights * (2.0 / (hi - lo))


class _STFTFn(nn.Module):
    def __init__(self, filter_length: int, hop_length: int, win_length: int) -> None:
        super().__init__()
        self.hop_length, self.win_length = hop_length, win_length
        forward_basis = _build_stft_basis(filter_length, win_length)
        # ``inverse_basis`` is kept for state-dict compatibility but is currently unused at runtime.
        self.register_buffer("forward_basis", forward_basis)
        self.register_buffer("inverse_basis", forward_basis.clone())

    def forward(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if y.dim() == 2:
            y = y.unsqueeze(1)
        y = F.pad(y, (max(0, self.win_length - self.hop_length), 0))
        spec = F.conv1d(y, self.forward_basis.to(y.dtype), stride=self.hop_length, padding=0)
        n_freqs = spec.shape[1] // 2
        real, imag = spec[:, :n_freqs], spec[:, n_freqs:]
        return torch.sqrt(real**2 + imag**2), torch.atan2(imag.float(), real.float()).to(real.dtype)


class MelSTFT(nn.Module):
    def __init__(self, filter_length: int, hop_length: int, win_length: int, n_mel_channels: int,
                 sampling_rate: int) -> None:
        super().__init__()
        self.stft_fn = _STFTFn(filter_length, hop_length, win_length)
        self.register_buffer("mel_basis", _build_mel_basis(sampling_rate, filter_length, n_mel_channels))

    def mel_spectrogram(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        magnitude, phase = self.stft_fn(y)
        mel = torch.matmul(self.mel_basis.to(magnitude.dtype), magnitude)
        return torch.log(torch.clamp(mel, min=1e-5)), magnitude, phase, torch.norm(magnitude, dim=1)


class VocoderWithBWE(nn.Module):
    def __init__(self, vocoder: Vocoder, bwe_generator: Vocoder, mel_stft: MelSTFT,
                 input_sampling_rate: int, output_sampling_rate: int, hop_length: int) -> None:
        super().__init__()
        self.vocoder, self.bwe_generator, self.mel_stft = vocoder, bwe_generator, mel_stft
        self.input_sampling_rate, self.output_sampling_rate = input_sampling_rate, output_sampling_rate
        self.hop_length = hop_length
        with torch.device("cpu"):
            self.resampler = UpSample1d(ratio=output_sampling_rate // input_sampling_rate, persistent=False,
                                        window_type="hann")

    @property
    def conv_pre(self) -> nn.Conv1d:
        return self.vocoder.conv_pre

    @property
    def conv_post(self) -> nn.Conv1d:
        return self.vocoder.conv_post

    def forward(self, mel_spec: torch.Tensor) -> torch.Tensor:
        x = self.vocoder(mel_spec)
        b, c, low_len = x.shape
        out_len = low_len * self.output_sampling_rate // self.input_sampling_rate
        rem = low_len % self.hop_length
        if rem:
            x = F.pad(x, (0, self.hop_length - rem))
        mel, _, _, _ = self.mel_stft.mel_spectrogram(x.reshape(b * c, -1))
        residual = self.bwe_generator(mel.reshape(b, c, mel.shape[1], mel.shape[2]).transpose(2, 3))
        skip = self.resampler(x)
        assert residual.shape == skip.shape, f"residual {residual.shape} != skip {skip.shape}"
        return torch.clamp(residual + skip, -1, 1)[..., :out_len]


# ---- Configurators & public wrappers ----


def _extract_audio_vae_params(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    vae = config.get("audio_vae", {})
    mparams = vae.get("model", {}).get("params", {})
    dd, prep = mparams.get("ddconfig", {}), vae.get("preprocessing", {})
    stft = prep.get("stft", {})
    mel_bins = (dd.get("mel_bins") or prep.get("mel", {}).get("n_mel_channels")
                or vae.get("variables", {}).get("mel_bins"))
    common = dict(
        ch=dd.get("ch", 128), ch_mult=tuple(dd.get("ch_mult", (1, 2, 4))),
        num_res_blocks=dd.get("num_res_blocks", 2), attn_resolutions=set(dd.get("attn_resolutions", {8, 16, 32})),
        resolution=dd.get("resolution", 256), z_channels=dd.get("z_channels", 8), dropout=dd.get("dropout", 0.0),
        mid_block_add_attention=dd.get("mid_block_add_attention", True),
        norm_type=NormType(dd.get("norm_type", "pixel")),
        causality_axis=CausalityAxis(dd.get("causality_axis", "height")),
        sample_rate=mparams.get("sampling_rate", 16000), mel_hop_length=stft.get("hop_length", 160),
        is_causal=stft.get("causal", True), mel_bins=mel_bins,
    )
    return dd, stft, common


def _vocoder_from_dict(cfg: dict[str, Any], *, resblock: str, activation: str, apply_final: bool,
                       sr: int) -> Vocoder:
    return Vocoder(
        resblock_kernel_sizes=cfg.get("resblock_kernel_sizes", [3, 7, 11]),
        upsample_rates=cfg.get("upsample_rates", [6, 5, 2, 2, 2]),
        upsample_kernel_sizes=cfg.get("upsample_kernel_sizes", [16, 15, 8, 4, 4]),
        resblock_dilation_sizes=cfg.get("resblock_dilation_sizes", [[1, 3, 5]] * 3),
        upsample_initial_channel=cfg.get("upsample_initial_channel", 1024),
        stereo=cfg.get("stereo", True), resblock=cfg.get("resblock", resblock), output_sample_rate=sr,
        activation=cfg.get("activation", activation), use_tanh_at_final=cfg.get("use_tanh_at_final", True),
        apply_final_activation=cfg.get("apply_final_activation", apply_final),
        use_bias_at_final=cfg.get("use_bias_at_final", True),
    )


class AudioEncoderConfigurator:
    @classmethod
    def from_config(cls, config: dict) -> AudioEncoder:
        dd, stft, common = _extract_audio_vae_params(config)
        return AudioEncoder(
            **common, double_z=dd.get("double_z", True), resamp_with_conv=dd.get("resamp_with_conv", True),
            in_channels=dd.get("in_channels", 2), attn_type=AttentionType(dd.get("attn_type", "vanilla")),
            n_fft=stft.get("filter_length", 1024),
        )


class AudioDecoderConfigurator:
    @classmethod
    def from_config(cls, config: dict) -> AudioDecoder:
        dd, _, common = _extract_audio_vae_params(config)
        return AudioDecoder(**common, out_ch=dd.get("out_ch", 2))


class VocoderConfigurator:
    @classmethod
    def from_config(cls, config: dict) -> nn.Module:
        vcfg = config.get("vocoder", {})
        if "bwe" not in vcfg:
            return _vocoder_from_dict(vcfg, resblock="1", activation="snake", apply_final=True,
                                      sr=vcfg.get("output_sample_rate", 24000))
        base_cfg, bwe_cfg = vcfg.get("vocoder", {}), vcfg.get("bwe", {})
        in_sr, out_sr = bwe_cfg.get("input_sampling_rate", 16000), bwe_cfg.get("output_sampling_rate", 48000)
        n_fft, hop = bwe_cfg.get("n_fft", 512), bwe_cfg.get("hop_length", 80)
        base_voc = _vocoder_from_dict(
            base_cfg, resblock="AMP1", activation="snakebeta", apply_final=True,
            sr=bwe_cfg.get("input_sampling_rate", base_cfg.get("output_sampling_rate", 24000)),
        )
        bwe_gen = _vocoder_from_dict(
            bwe_cfg, resblock="AMP1", activation="snakebeta", apply_final=False,
            sr=bwe_cfg.get("output_sampling_rate", 24000),
        )
        mel_stft = MelSTFT(n_fft, hop, n_fft, bwe_cfg.get("num_mels", 64), in_sr)
        return VocoderWithBWE(base_voc, bwe_gen, mel_stft, in_sr, out_sr, hop)


class LTX2AudioEncoder(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.model: AudioEncoder = AudioEncoderConfigurator.from_config(config)

    def forward(self, spectrogram: torch.Tensor) -> torch.Tensor:
        return self.model(spectrogram)


class LTX2AudioDecoder(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.model: AudioDecoder = AudioDecoderConfigurator.from_config(config)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        return self.model(sample)


class LTX2Vocoder(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.model: nn.Module = VocoderConfigurator.from_config(config)

    def forward(self, spectrogram: torch.Tensor) -> torch.Tensor:
        return self.model(spectrogram)


def decode_audio(latent: torch.Tensor, audio_decoder: AudioDecoder, vocoder: Vocoder) -> torch.Tensor:
    """Decode an audio latent into a waveform with the given audio decoder and vocoder."""
    return vocoder(audio_decoder(latent)).squeeze(0).float()


EntryClass = [LTX2AudioEncoder, LTX2AudioDecoder, LTX2Vocoder]
