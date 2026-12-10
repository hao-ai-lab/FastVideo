# SPDX-License-Identifier: Apache-2.0
# Adapted from SandAI-org/MAGI-2-preview (Apache-2.0), revision 073c84f2,
# inference/model/turbo_vaed.py.
"""MAGI-2 Turbo VAE decoder (``TurboV3-Wan22-TinyShallow_7_7``).

A decoder-only, non-causal distillation of the Wan2.2 (z=48) VAE decoder:
the same latent space (16x spatial, 4x temporal compression), a shallow conv
stack, and a sliding-window decode over chunks of 7 latent frames with one
frame of context on each side. The release decodes every MAGI-2 video with
it, in bf16. Parameter names follow the release checkpoint's ``decoder.*``
keys; the training-only ``aligned_feature_projection_heads`` are not part of
the model.
"""

from __future__ import annotations

import json
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# Per-channel latent statistics of the Wan2.2 z48 VAE.
LATENT_MEAN = (-0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813, 0.0891,
               0.1570, -0.0098, 0.0375, -0.1825, -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
               -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230, -0.0313, -0.1649, 0.0117, 0.0723,
               -0.2839, -0.2083, -0.0520, 0.3748, 0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667)
LATENT_STD = (0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901, 0.6885,
              0.6165, 0.8454, 0.4978, 0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659, 0.7069, 0.5338,
              0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093, 0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458,
              1.6887, 0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744)


def _rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Channel RMSNorm (dim 1) without affine, computed as the release does."""
    variance = x.to(torch.float32).pow(2).mean(1, keepdim=True)
    return (x * torch.rsqrt(variance + eps)).to(x.dtype)


class TurboVAEDConv3d(nn.Module):
    """3D conv padded spatially with zeros and temporally by edge replication."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int | tuple[int, int, int] = 3) -> None:
        super().__init__()
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, ) * 3
        self.conv = nn.Conv3d(in_channels,
                              out_channels,
                              self.kernel_size,
                              stride=1,
                              padding=(0, self.kernel_size[1] // 2, self.kernel_size[2] // 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad = (self.kernel_size[0] - 1) // 2
        if pad > 0:
            x = torch.cat([x[:, :, :1].repeat(1, 1, pad, 1, 1), x, x[:, :, -1:].repeat(1, 1, pad, 1, 1)], dim=2)
        return self.conv(x)


class TurboVAEDResNetBlock3d(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, eps: float = 1e-6, is_upsampler_modified: bool = False):
        super().__init__()
        self.eps = eps
        self.is_upsampler_modified = is_upsampler_modified
        self.conv1 = TurboVAEDConv3d(in_channels, out_channels, 3)
        self.conv2 = TurboVAEDConv3d(out_channels, out_channels, 3)
        self.conv_shortcut = TurboVAEDConv3d(in_channels, out_channels, 1) if in_channels != out_channels else None

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = _rms_norm(inputs, 1e-8)
        x = F.relu(x) if self.is_upsampler_modified else F.silu(x)
        x = self.conv1(x)
        x = F.silu(_rms_norm(x, 1e-8))
        x = self.conv2(x)
        if self.conv_shortcut is not None:
            inputs = self.conv_shortcut(_rms_norm(inputs, self.eps))
        return x + inputs


class _Upsample2x(nn.Module):
    """Nearest-exact 2x spatial upsampling computed in fp32, as ``WanUpsample``."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x.float(), scale_factor=(2.0, 2.0), mode="nearest-exact").type_as(x)


class WanResample(nn.Module):

    def __init__(self, dim: int, mode: str, upsample_out_dim: int) -> None:
        super().__init__()
        self.mode = mode
        self.resample = nn.Sequential(_Upsample2x(), nn.Conv2d(dim, upsample_out_dim, 3, padding=1))
        if mode == "upsample3d":
            self.time_conv = TurboVAEDConv3d(dim, dim * 2, (3, 1, 1))

    def forward(self, x: torch.Tensor, is_first_chunk: bool) -> torch.Tensor:
        b, c, t, h, w = x.shape
        if self.mode == "upsample3d":
            x = self.time_conv(x)
            # "b (n_split c) t h w -> b c (t n_split) h w"
            x = x.view(b, 2, c, t, h, w).permute(0, 2, 3, 1, 4, 5).reshape(b, c, t * 2, h, w)
            if is_first_chunk:
                x = x[:, :, 1:]
        t = x.shape[2]
        x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x = self.resample(x)
        return x.reshape(b, t, *x.shape[1:]).permute(0, 2, 1, 3, 4)


class TurboVAEDMidBlock3d(nn.Module):

    def __init__(self, channels: int, num_layers: int, eps: float) -> None:
        super().__init__()
        self.resnets = nn.ModuleList([TurboVAEDResNetBlock3d(channels, channels, eps) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for resnet in self.resnets:
            x = resnet(x)
        return x


class TurboVAEDUpBlock3d(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, num_layers: int, eps: float, spatio_temporal_scale: bool,
                 spatio_only: bool) -> None:
        super().__init__()
        self.conv_in = TurboVAEDResNetBlock3d(in_channels, out_channels, eps) if in_channels != out_channels else None
        self.upsamplers = None
        if spatio_temporal_scale:
            self.upsamplers = nn.ModuleList(
                [WanResample(out_channels, "upsample2d" if spatio_only else "upsample3d", out_channels)])
        self.resnets = nn.ModuleList([
            TurboVAEDResNetBlock3d(out_channels, out_channels, eps, is_upsampler_modified=spatio_temporal_scale)
            for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor, is_first_chunk: bool) -> torch.Tensor:
        if self.conv_in is not None:
            x = self.conv_in(x)
        if self.upsamplers is not None:
            for upsampler in self.upsamplers:
                x = upsampler(x, is_first_chunk=is_first_chunk)
        for resnet in self.resnets:
            x = resnet(x)
        return x


class TurboVAEDDecoder3d(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, block_out_channels: tuple[int, ...],
                 spatio_temporal_scaling: tuple[bool, ...], layers_per_block: tuple[int, ...], patch_size: int,
                 resnet_norm_eps: float, spatio_only: tuple[bool, ...]) -> None:
        super().__init__()
        if patch_size != 2:
            raise ValueError("The Turbo VAE decoder supports patch_size 2 with unpatchify only")
        self.patch_size = patch_size
        block_out_channels = tuple(reversed(block_out_channels))
        spatio_temporal_scaling = tuple(reversed(spatio_temporal_scaling))
        layers_per_block = tuple(reversed(layers_per_block))
        spatio_only = tuple(reversed(spatio_only))
        channels = block_out_channels[0]
        self.conv_in = TurboVAEDConv3d(in_channels, channels, 3)
        self.mid_block = TurboVAEDMidBlock3d(channels, layers_per_block[0], resnet_norm_eps)
        self.up_blocks = nn.ModuleList()
        for i, out in enumerate(block_out_channels):
            self.up_blocks.append(
                TurboVAEDUpBlock3d(channels, out, layers_per_block[i + 1], resnet_norm_eps, spatio_temporal_scaling[i],
                                   spatio_only[i]))
            channels = out
        self.conv_out = TurboVAEDConv3d(channels, out_channels * patch_size * patch_size, 3)

    def forward(self, x: torch.Tensor, is_first_chunk: bool) -> torch.Tensor:
        x = self.conv_in(x)
        x = self.mid_block(x)
        for up_block in self.up_blocks:
            x = up_block(x, is_first_chunk=is_first_chunk)
        x = F.silu(_rms_norm(x, 1e-8))
        x = self.conv_out(x)
        # Unpatchify: [b, c * p * p, f, h, w] -> [b, c, f, h * p, w * p], channel order (c, p_w, p_h).
        b, cpp, f, h, w = x.shape
        p = self.patch_size
        x = x.view(b, cpp // (p * p), p, p, f, h, w).permute(0, 1, 4, 5, 3, 6, 2).contiguous()
        return x.view(b, cpp // (p * p), f, h * p, w * p)


class Magi2TurboVAE(nn.Module):
    """Turbo VAE decoder with the release's sliding-window ``decode``."""

    handles_latent_denorm = True

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        if config.get("decoder_causal", False) or not config.get("use_unpatchify", False):
            raise ValueError("Only the released non-causal, unpatchify Turbo VAE decoder is supported")
        if any(config.get("decoder_is_dw_conv", ())):
            raise ValueError("Depthwise-separable Turbo VAE convolutions are not supported")
        self.config = config
        self.z_dim = int(config["latent_channels"])
        self.first_chunk_size = int(config.get("first_chunk_size", 3))
        self.step_size = int(config.get("step_size", 5))
        self.temporal_compression_ratio = int(config.get("temporal_compression_ratio", 4))
        self.spatial_compression_ratio = int(config.get("spatial_compression_ratio", 16))
        self.decoder = TurboVAEDDecoder3d(in_channels=self.z_dim,
                                          out_channels=int(config.get("out_channels", 3)),
                                          block_out_channels=tuple(config["decoder_block_out_channels"]),
                                          spatio_temporal_scaling=tuple(config["decoder_spatio_temporal_scaling"]),
                                          layers_per_block=tuple(config["decoder_layers_per_block"]),
                                          patch_size=int(config["patch_size"]),
                                          resnet_norm_eps=float(config.get("resnet_norm_eps", 1e-6)),
                                          spatio_only=tuple(config["decoder_spatio_only"]))
        if self.z_dim != len(LATENT_MEAN):
            raise ValueError(f"Turbo VAE latent statistics are for {len(LATENT_MEAN)} channels, not {self.z_dim}")

    @property
    def dtype(self) -> torch.dtype:
        return self.decoder.conv_in.conv.weight.dtype

    @classmethod
    def from_pretrained(cls, path: str, dtype: torch.dtype = torch.bfloat16) -> Magi2TurboVAE:
        from safetensors.torch import load_file
        with open(os.path.join(path, "config.json")) as f:
            config = json.load(f)
        model = cls(config)
        model.load_state_dict(load_file(os.path.join(path, "diffusion_pytorch_model.safetensors")), strict=True)
        return model.to(dtype=dtype).eval().requires_grad_(False)

    @torch.no_grad()
    def decode(self, z: torch.Tensor, output_offload: bool = False) -> torch.Tensor:
        """``[B, 48, T, H, W]`` latent -> ``[B, 3, 4 (T - 1) + 1, 16 H, 16 W]`` in ``[-1, 1]``.

        Decodes ``first_chunk_size`` latents first, then ``step_size`` at a
        time, each with one latent of context per side whose pixels are
        dropped. With ``output_offload`` the decoded chunks are moved to the
        CPU as they are produced.
        """
        z_dtype = z.dtype
        # fp32 statistics whatever the weight dtype, as the release keeps them.
        mean = torch.tensor(LATENT_MEAN, dtype=torch.float32, device=z.device).view(1, self.z_dim, 1, 1, 1)
        inv_std = 1.0 / torch.tensor(LATENT_STD, dtype=torch.float32, device=z.device).view(1, self.z_dim, 1, 1, 1)
        z = (z / inv_std + mean).to(z_dtype)

        first, step = self.first_chunk_size, self.step_size
        overlap = self.temporal_compression_ratio
        num_frames = z.shape[2]
        pad = 0
        if num_frames < first:
            pad = first - num_frames
        elif (num_frames - first) % step:
            pad = step - (num_frames - first) % step
        if pad:
            z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad, 1, 1)], dim=2)
            num_frames += pad

        def keep(chunk: torch.Tensor) -> torch.Tensor:
            return chunk.cpu() if output_offload else chunk

        chunks = []
        if num_frames == first:
            chunks.append(keep(self.decoder(z, is_first_chunk=True)))
        else:
            chunks.append(keep(self.decoder(z[:, :, :first + 1], is_first_chunk=True)[:, :, :-overlap]))
            for i in range(first, num_frames, step):
                last = i + step == num_frames
                out = self.decoder(z[:, :, i - 1:(i + step if last else i + step + 1)], is_first_chunk=False)
                chunks.append(keep(out[:, :, overlap:] if last else out[:, :, overlap:-overlap]))
        out = torch.cat(chunks, dim=2)
        if pad:
            out = out[:, :, :-pad * overlap]
        return out


__all__ = ["LATENT_MEAN", "LATENT_STD", "Magi2TurboVAE"]
