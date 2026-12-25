# SPDX-License-Identifier: Apache-2.0
"""
GEN3C tokenizer-backed VAE adapter.

This wrapper loads the available tokenizer checkpoint (`tokenizer.pth`) and
adapts it to GEN3C's latent-time contract (T=16 for 121 output frames).

Why this exists:
- The converted GEN3C bundle includes tokenizer-style VAE weights, not a
  standard diffusers Wan VAE contract.
- GEN3C diffusion expects 8x temporal compression (121 -> 16), while the
  available tokenizer checkpoint follows a 4x temporal path.

To bridge this at inference time, we:
- keep the inner tokenizer model as-is,
- downsample encoded latent time from inner-T to target-T for DiT input,
- upsample generated latent time back to inner-T before decoding.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from fastvideo.logger import init_logger
from fastvideo.models.vaes.cosmos25wanvae import _TensorLatentDist

logger = init_logger(__name__)

_BF16_FP16_MISMATCH_ERRORS = (
    "Input type (CUDABFloat16Type) and weight type (torch.cuda.HalfTensor)",
    "Input type (torch.cuda.HalfTensor) and weight type (CUDABFloat16Type)",
)


class _JITGen3CTokenizerInner(nn.Module):
    """Minimal wrapper around official tokenizer JIT encoder/decoder exports."""

    def __init__(
        self,
        *,
        encoder_path: str,
        decoder_path: str,
        mean_std_path: str,
        dtype: torch.dtype,
        device: torch.device,
        latent_channels: int = 16,
        latent_chunk_duration: int = 16,
    ) -> None:
        super().__init__()
        self._dtype = dtype
        self._forced_bf16 = False
        self.encoder = torch.jit.load(encoder_path, map_location=device).eval().to(device=device, dtype=dtype)
        self.decoder = torch.jit.load(decoder_path, map_location=device).eval().to(device=device, dtype=dtype)

        latent_stats = torch.load(mean_std_path, map_location="cpu")
        for name, stat in zip(("_latent_mean", "_latent_std"), latent_stats, strict=True):
            stat = stat.view(latent_channels, -1)[:, :latent_chunk_duration].to(torch.float32)
            self.register_buffer(name, stat.view(1, latent_channels, latent_chunk_duration, 1, 1), persistent=False)

    def _match_stats(self, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self._latent_mean.to(device=like.device, dtype=like.dtype)
        std = self._latent_std.to(device=like.device, dtype=like.dtype)
        t = like.shape[2]
        if mean.shape[2] == t:
            return mean, std
        if t < mean.shape[2]:
            return mean[:, :, :t], std[:, :, :t]
        # fallback for non-default lengths
        mean = F.interpolate(mean, size=(t, 1, 1), mode="trilinear", align_corners=False)
        std = F.interpolate(std, size=(t, 1, 1), mode="trilinear", align_corners=False)
        return mean, std

    @staticmethod
    def _module_dtype_device(module: torch.nn.Module) -> tuple[torch.dtype, torch.device]:
        for tensor in (*module.parameters(), *module.buffers()):
            return tensor.dtype, tensor.device
        raise RuntimeError("Tokenizer JIT module has no parameters/buffers to infer dtype/device.")

    def _coerce_modules_to_bf16(self) -> None:
        if self._forced_bf16:
            return
        self.encoder = self.encoder.to(dtype=torch.bfloat16)
        self.decoder = self.decoder.to(dtype=torch.bfloat16)
        self._dtype = torch.bfloat16
        self._forced_bf16 = True
        logger.warning("GEN3C tokenizer JIT hit fp16/bf16 mismatch; coercing tokenizer encoder/decoder to bf16.")

    def _run_jit(self, module: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        dtype, device = self._module_dtype_device(module)
        x = x.to(device=device, dtype=dtype)
        with torch.autocast(device_type=device.type, enabled=False):
            out = module(x)
        return out[0] if isinstance(out, tuple) else out

    def encode(self, x: torch.Tensor) -> _TensorLatentDist:
        try:
            z = self._run_jit(self.encoder, x)
        except RuntimeError as e:
            if not any(token in str(e) for token in _BF16_FP16_MISMATCH_ERRORS):
                raise
            self._coerce_modules_to_bf16()
            z = self._run_jit(self.encoder, x)
        z = z.to(dtype=x.dtype, device=x.device)
        mean, std = self._match_stats(z)
        return _TensorLatentDist((z - mean) / std)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        mean, std = self._match_stats(z)
        return self._run_jit(self.decoder, z * std + mean).to(dtype=z.dtype, device=z.device)


class AutoencoderKLGen3CTokenizer(nn.Module):
    """
    GEN3C VAE wrapper with temporal contract adaptation.

    Interface contract:
    - `encode(x)` returns normalized latents in the *target* temporal layout.
    - `decode(z)` expects normalized latents in the *target* temporal layout.
    """

    handles_latent_norm: bool = True
    handles_latent_denorm: bool = True

    def __init__(
        self,
        inner: nn.Module,
        *,
        target_temporal_compression: int = 8,
        inner_temporal_compression: int = 4,
        spatial_compression_factor: int = 8,
        pixel_chunk_duration: int = 121,
    ) -> None:
        super().__init__()
        self.inner = inner
        self.config = getattr(inner, "config", None)
        self._target_temporal_compression = int(target_temporal_compression)
        self._inner_temporal_compression = int(inner_temporal_compression)
        self._spatial_compression_factor = int(spatial_compression_factor)
        self._pixel_chunk_duration = int(pixel_chunk_duration)

    @staticmethod
    def _extract_latents(encoder_output: Any) -> torch.Tensor:
        if hasattr(encoder_output, "latent_dist"):
            dist = encoder_output.latent_dist
            if hasattr(dist, "mode"):
                return dist.mode()
            return dist.mean if hasattr(dist, "mean") else dist.sample()
        if hasattr(encoder_output, "mode"):
            return encoder_output.mode()
        if hasattr(encoder_output, "latents"):
            return encoder_output.latents
        if hasattr(encoder_output, "sample"):
            return encoder_output.sample()
        if isinstance(encoder_output, torch.Tensor):
            return encoder_output
        raise TypeError(f"Unsupported encoder output type: {type(encoder_output)}")

    def _inner_to_target_time(self, z_inner: torch.Tensor) -> torch.Tensor:
        if z_inner.shape[2] <= 1:
            return z_inner

        # Common GEN3C case: inner=4x, target=8x => keep every other latent frame.
        if self._target_temporal_compression == 2 * self._inner_temporal_compression:
            return z_inner[:, :, 0::2, :, :].contiguous()

        # Generic fallback: keep boundary latents and sample uniformly.
        t_inner = z_inner.shape[2]
        t_target = 1 + (t_inner - 1) * self._inner_temporal_compression // self._target_temporal_compression
        idx = torch.linspace(0, t_inner - 1, t_target, device=z_inner.device).round().long()
        return z_inner.index_select(2, idx).contiguous()

    def _target_to_inner_time(self, z_target: torch.Tensor) -> torch.Tensor:
        if z_target.shape[2] <= 1:
            return z_target

        # Common GEN3C case: inner=4x, target=8x => insert midpoint frames.
        if self._target_temporal_compression == 2 * self._inner_temporal_compression:
            b, c, t, h, w = z_target.shape
            out = torch.empty(b, c, 2 * t - 1, h, w, device=z_target.device, dtype=z_target.dtype)
            out[:, :, 0::2, :, :] = z_target
            out[:, :, 1::2, :, :] = 0.5 * (z_target[:, :, :-1, :, :] + z_target[:, :, 1:, :, :])
            return out.contiguous()

        # Generic fallback: linear index interpolation in time. `frac` is fp32, so half precision latents come out as
        # fp32 here, also when both compressions are equal (JIT tokenizer).
        t_target = z_target.shape[2]
        t_inner = 1 + (t_target - 1) * self._target_temporal_compression // self._inner_temporal_compression
        idx = torch.linspace(0, t_target - 1, t_inner, device=z_target.device)
        idx0 = idx.floor().long()
        idx1 = idx.ceil().long().clamp_max(t_target - 1)
        frac = (idx - idx0).view(1, 1, -1, 1, 1)
        return (z_target.index_select(2, idx0) * (1.0 - frac) + z_target.index_select(2, idx1) * frac).contiguous()

    def encode(self, x: torch.Tensor) -> _TensorLatentDist:
        return _TensorLatentDist(self._inner_to_target_time(self._extract_latents(self.inner.encode(x))))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        out = self.inner.decode(self._target_to_inner_time(z))
        return out.sample if hasattr(out, "sample") else out

    def enable_tiling(self) -> None:
        if hasattr(self.inner, "enable_tiling"):
            self.inner.enable_tiling()

    def disable_tiling(self) -> None:
        if hasattr(self.inner, "disable_tiling"):
            self.inner.disable_tiling()

    def get_latent_num_frames(self, num_pixel_frames: int) -> int:
        return 1 + (max(int(num_pixel_frames), 1) - 1) // self._target_temporal_compression

    def get_pixel_num_frames(self, num_latent_frames: int) -> int:
        return (max(int(num_latent_frames), 1) - 1) * self._target_temporal_compression + 1

    @property
    def spatial_compression_factor(self) -> int:
        return self._spatial_compression_factor

    @property
    def temporal_compression_factor(self) -> int:
        return self._target_temporal_compression

    @property
    def temporal_compression_ratio(self) -> int:
        return self._target_temporal_compression

    @property
    def pixel_chunk_duration(self) -> int:
        return self._pixel_chunk_duration

    @property
    def latent_chunk_duration(self) -> int:
        return self.get_latent_num_frames(self._pixel_chunk_duration)

    @classmethod
    def from_tokenizer_checkpoint(
        cls,
        checkpoint_path: str,
        *,
        device: torch.device,
        dtype: torch.dtype,
        target_temporal_compression: int = 8,
        pixel_chunk_duration: int = 121,
    ) -> "AutoencoderKLGen3CTokenizer":
        from fastvideo.models.vaes.cosmos25wanvae import Cosmos25WanVAE

        inner = Cosmos25WanVAE(device=device, dtype=dtype)
        loaded = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(loaded, dict):
            for key in ("state_dict", "model", "ema", "model_state_dict"):
                if key in loaded and isinstance(loaded[key], dict):
                    loaded = loaded[key]
                    break
        missing, unexpected = inner.load_state_dict(loaded, strict=False)
        if missing:
            logger.warning("GEN3C tokenizer VAE missing keys (%d). Example: %s", len(missing), missing[:5])
        if unexpected:
            logger.warning("GEN3C tokenizer VAE unexpected keys (%d). Example: %s", len(unexpected), unexpected[:5])
        return cls(
            inner,
            target_temporal_compression=target_temporal_compression,
            inner_temporal_compression=4,
            spatial_compression_factor=8,
            pixel_chunk_duration=pixel_chunk_duration,
        )

    @classmethod
    def from_jit_tokenizer(
        cls,
        tokenizer_dir: str,
        *,
        device: torch.device,
        dtype: torch.dtype,
        target_temporal_compression: int = 8,
        pixel_chunk_duration: int = 121,
    ) -> "AutoencoderKLGen3CTokenizer":
        inner = _JITGen3CTokenizerInner(
            encoder_path=f"{tokenizer_dir}/encoder.jit",
            decoder_path=f"{tokenizer_dir}/decoder.jit",
            mean_std_path=f"{tokenizer_dir}/mean_std.pt",
            dtype=dtype,
            device=device,
            latent_channels=16,
            latent_chunk_duration=1 + (pixel_chunk_duration - 1) // target_temporal_compression,
        )
        return cls(
            inner,
            target_temporal_compression=target_temporal_compression,
            inner_temporal_compression=target_temporal_compression,
            spatial_compression_factor=8,
            pixel_chunk_duration=pixel_chunk_duration,
        )
