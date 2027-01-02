# SPDX-License-Identifier: Apache-2.0
# Adapted from SandAI-org/MAGI-2-preview (Apache-2.0), revision 073c84f2,
# inference/pipeline/inference_engine.py (``evaluate_magi2_refiner_with_latent``,
# ``decode_video``, ``ZeroSNRDDPMDiscretization``) and
# inference/pipeline/refiner_data_proxy.py (``SingleData``, ``process_input``,
# ``process_output``).
"""MAGI-2 1080p refinement: the refiner DiT and the Turbo VAE decode.

The release's 1080p path takes the preview latent (``[1, 48, 32, 32, 56]``
for a 10 s 896x512 clip), upsamples it trilinearly to twice the frame rate
and the target grid (``[1, 48, 63, 68, 120]`` for 1920x1088), re-noises it
to a fixed level of a zero-terminal-SNR DDPM schedule and runs 5 flow-UniPC
steps (shift 5) of the refiner with video CFG 2.0 (cond and uncond as two
forward passes). The refiner sees only video and text tokens: the audio from
the preview is kept as is. The refined latent is decoded with the Turbo VAE
at 25 fps.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.forward_context import set_forward_context
from fastvideo.logger import init_logger
from fastvideo.models.dits.magi2.layers import Modality, get_coords
from fastvideo.models.dits.magi2.window_attention import video_block_order
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.base import PipelineStage
from fastvideo.pipelines.stages.decoding import DecodingStage
from fastvideo.utils import pixels_to_uint8
from fastvideo.pipelines.stages.validators import StageValidators as V
from fastvideo.pipelines.stages.validators import VerificationResult

logger = init_logger(__name__)

# Spatial stride of the Wan2.2 z48 latent space shared by preview and refiner.
_SPATIAL_STRIDE = 16


def _first(value: Any) -> Any:
    return value[0] if isinstance(value, list) else value


def zero_snr_sigmas(num_timesteps: int = 1000,
                    linear_start: float = 0.00085,
                    linear_end: float = 0.0120) -> torch.Tensor:
    """``ZeroSNRDDPMDiscretization()(1000, do_append_zero=False, flip=True)`` of the release.

    ``sqrt(alpha_bar)`` of the scaled-linear DDPM schedule, rescaled to reach
    exactly 0 at the last step, indexed from clean (about 1.0) to pure noise (0.0).
    """
    betas = torch.linspace(linear_start**0.5, linear_end**0.5, num_timesteps, dtype=torch.float64)**2
    alphas_cumprod = np.cumprod(1.0 - betas.numpy(), axis=0)
    sqrt_ac = torch.tensor(alphas_cumprod, dtype=torch.float32).sqrt()
    first, last = sqrt_ac[0].clone(), sqrt_ac[-1].clone()
    sqrt_ac -= last
    sqrt_ac *= first / (first - last)
    # get_sigmas flips to noise-first and __call__(flip=True) flips back.
    return sqrt_ac


@dataclass
class Magi2RefinerPacked:
    """One refiner forward's inputs (tokens in window-block order)."""

    tokens: torch.Tensor
    coords: torch.Tensor
    modality: torch.Tensor
    restore_order: torch.Tensor
    video_shape: tuple[int, int, int]
    video_channels: int


def pack_refiner(video: torch.Tensor, text: torch.Tensor, block_size: tuple[int, int, int]) -> Magi2RefinerPacked:
    """Pack ``video [C, T, H, W]`` and ``text [L, C_text]`` like the release's refiner data proxy.

    Tokens are ``[video, text]`` (patch size 1, no audio, no reference
    tokens), zero-padded to a common width, with video RoPE coordinates on the
    latent grid and text coordinates ``(-L..-1, 0, 0)`` against a ``(1, 1, 1)``
    reference. The video tokens are then put in window-block order.
    """
    channels, t, h, w = video.shape
    video_tokens = video.reshape(channels, -1).transpose(0, 1)
    width = max(channels, text.shape[-1])
    tokens = torch.cat([F.pad(video_tokens, (0, width - channels)), F.pad(text, (0, width - text.shape[-1]))], dim=0)
    device, dtype = video.device, video.dtype
    video_coords = get_coords((t, h, w), (t, h, w), device=device, dtype=dtype)
    text_coords = get_coords((text.shape[0], 1, 1), (1, 1, 1),
                             offset_thw=(-text.shape[0], 0, 0),
                             device=device,
                             dtype=dtype)
    coords = torch.cat([video_coords, text_coords], dim=0)
    modality = torch.cat([
        torch.full((video_tokens.shape[0], ), int(Modality.VIDEO), dtype=torch.int64, device=device),
        torch.full((text.shape[0], ), int(Modality.TEXT), dtype=torch.int64, device=device),
    ])
    num_video = video_tokens.shape[0]
    order = torch.cat([
        video_block_order((t, h, w), block_size).to(device),
        torch.arange(num_video, tokens.shape[0], dtype=torch.int64, device=device)
    ])
    restore = torch.empty_like(order)
    restore[order] = torch.arange(order.numel(), dtype=order.dtype, device=device)
    return Magi2RefinerPacked(tokens=tokens[order],
                              coords=coords[order],
                              modality=modality[order],
                              restore_order=restore,
                              video_shape=(t, h, w),
                              video_channels=channels)


def unpack_refiner(packed: Magi2RefinerPacked, out: torch.Tensor) -> torch.Tensor:
    """Model output ``[L, C_out]`` -> video velocity ``[C, T, H, W]``."""
    t, h, w = packed.video_shape
    out = out[packed.restore_order]
    return out[:t * h * w, :packed.video_channels].transpose(0, 1).reshape(packed.video_channels, t, h, w).contiguous()


def refiner_initial_latent(latent: torch.Tensor, height: int, width: int, noise_level: int,
                           noise: torch.Tensor | None) -> torch.Tensor:
    """Upsample the preview latent to ``2T - 1`` frames and the target grid, then re-noise it."""
    upsampled = F.interpolate(latent.float(),
                              size=(latent.shape[2] * 2 - 1, height // _SPATIAL_STRIDE, width // _SPATIAL_STRIDE),
                              mode="trilinear",
                              align_corners=True)
    if noise_level == 0:
        return upsampled
    if noise is None:
        raise ValueError("a non-zero refiner noise level needs noise")
    sigma = zero_snr_sigmas().to(upsampled.device)[noise_level]
    return upsampled * sigma + noise.to(upsampled.device) * (1 - sigma**2)**0.5


class _HostSwap:
    """Moves a module's weights between the GPU and reusable host buffers.

    The release runs the preview DiT and the refiner with ``ROUNDTRIP``
    offload: each model is on the GPU only while it samples. Here the
    weights are swapped into host buffers (pinned when ``pin``), allocated on
    the first swap and reused afterwards, so later swaps are plain copies.
    """

    def __init__(self, module: torch.nn.Module, pin: bool) -> None:
        self.module = module
        self.pin = pin
        self._host: dict[str, torch.Tensor] = {}

    def _tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        for name, param in self.module.named_parameters(recurse=True):
            yield f"p:{name}", param
        for name, buf in self.module.named_buffers(recurse=True):
            if buf is not None:
                yield f"b:{name}", buf

    @torch.no_grad()
    def to_host(self) -> None:
        moved = False
        for key, tensor in self._tensors():
            if tensor.device.type == "cpu":
                continue
            host = self._host.get(key)
            if host is None:
                host = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=self.pin)
                self._host[key] = host
            host.copy_(tensor, non_blocking=self.pin)
            tensor.data = host
            moved = True
        if moved:
            torch.cuda.synchronize()

    @property
    def on_host(self) -> bool:
        """Whether any weight is in host memory."""
        return any(tensor.device.type == "cpu" for _, tensor in self._tensors())

    @torch.no_grad()
    def to_device(self, device: torch.device) -> None:
        moved = False
        for _, tensor in self._tensors():
            if tensor.device.type == "cpu":
                tensor.data = tensor.data.to(device, non_blocking=self.pin)
                moved = True
        if moved:
            torch.cuda.synchronize()


class Magi2RefinerStage(PipelineStage):
    """Refines the preview latent to the refiner resolution (video only).

    With ``preview_transformer`` set, only one DiT is on the GPU at a time, as
    with the release's ``ROUNDTRIP`` offload: the preview DiT's weights move to
    host memory for the refiner and stay there through the video and audio
    decode, until :class:`Magi2PreviewReloadStage` brings them back before the
    next preview denoising. The refiner's weights wait in host memory outside
    refinement. Keeping the preview off the GPU during the Turbo VAE decode is
    what lets 1080p fit on 80-94 GB GPUs at ``num_gpus=4``.
    """

    def __init__(self, transformer, scheduler, preview_transformer=None, pin_memory: bool = True) -> None:
        super().__init__()
        self.transformer = transformer
        self.scheduler = scheduler
        self._preview_swap = _HostSwap(preview_transformer, pin_memory) if preview_transformer is not None else None
        self._refiner_swap = _HostSwap(transformer, pin_memory) if preview_transformer is not None else None
        if self._refiner_swap is not None:
            # The loader puts the refiner on the GPU; it waits in host memory
            # until the first refinement.
            self._refiner_swap.to_host()

    def _velocity(self, latent: torch.Tensor, text: torch.Tensor, block_size: tuple[int, int, int]) -> torch.Tensor:
        packed = pack_refiner(latent[0], text, block_size)
        with set_forward_context(current_timestep=0, attn_metadata=None):
            out = self.transformer(packed.tokens,
                                   coords_mapping=packed.coords,
                                   modality_mapping=packed.modality,
                                   video_shape=packed.video_shape)
        return unpack_refiner(packed, out).unsqueeze(0)

    @torch.no_grad()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        pipeline_config = fastvideo_args.pipeline_config
        device = get_local_torch_device()
        height, width = pipeline_config.refiner_height, pipeline_config.refiner_width
        if height % _SPATIAL_STRIDE or width % _SPATIAL_STRIDE:
            raise ValueError(f"MAGI-2 refiner size must be a multiple of {_SPATIAL_STRIDE}, got {height}x{width}.")
        steps = fastvideo_args.refine_num_inference_steps or pipeline_config.refiner_num_inference_steps
        scale = fastvideo_args.refine_guidance_scale
        scale = float(pipeline_config.refiner_guidance_scale if scale is None else scale)
        block_size = tuple(self.transformer.arch.window_block_size)

        latent = batch.latents.to(device=device, dtype=torch.float32)
        target_shape = (1, latent.shape[1], latent.shape[2] * 2 - 1, height // _SPATIAL_STRIDE,
                        width // _SPATIAL_STRIDE)
        noise = None
        if pipeline_config.refiner_noise_level != 0:
            if fastvideo_args.refine_noise_path:
                # Externally supplied noise (e.g. for parity runs against the release).
                noise = torch.load(fastvideo_args.refine_noise_path, map_location="cpu", weights_only=True)
                if tuple(noise.shape) != target_shape:
                    raise ValueError(f"refine_noise_path must hold a tensor of shape {target_shape}, "
                                     f"got {tuple(noise.shape)}")
            else:
                # Continues the request RNG after the preview's video and audio
                # noise, as the release's global RNG does.
                generator = _first(batch.generator)
                gen_device = generator.device if generator is not None else device
                noise = torch.randn(target_shape, generator=generator, device=gen_device, dtype=torch.float32)
        latent = refiner_initial_latent(latent, height, width, pipeline_config.refiner_noise_level, noise)

        scheduler = copy.deepcopy(self.scheduler)
        scheduler.set_timesteps(steps, device=device, shift=pipeline_config.refiner_flow_shift)
        if not batch.negative_prompt_embeds:
            raise ValueError("The MAGI-2 refiner needs negative prompt embeddings (its CFG branch)")
        cond_text = batch.prompt_embeds[0][0].to(device=device, dtype=torch.float32)
        uncond_text = batch.negative_prompt_embeds[0][0].to(device=device, dtype=torch.float32)
        cfg = torch.tensor(scale, device=device)

        if self._preview_swap is not None:
            started = time.perf_counter()
            self._preview_swap.to_host()
            self._refiner_swap.to_device(device)
            logger.info("MAGI-2 refiner: preview DiT to host, refiner to GPU in %.1f s", time.perf_counter() - started)
        try:
            latent = self._sample(latent, scheduler, cond_text, uncond_text, cfg, scale, block_size, fastvideo_args)
        finally:
            if self._refiner_swap is not None:
                # The preview DiT stays in host memory until the next request
                # needs it (Magi2PreviewReloadStage), so the decode has the GPU.
                started = time.perf_counter()
                self._refiner_swap.to_host()
                torch.cuda.empty_cache()
                logger.info(
                    "MAGI-2 refiner: refiner to host in %.1f s; the preview DiT stays there until the "
                    "next request",
                    time.perf_counter() - started)

        batch.latents = latent
        # The refined clip has twice the preview's frame rate.
        batch.extra["output_fps"] = 2 * float(_first(batch.fps))
        return batch

    def reload_preview(self, device: torch.device) -> None:
        """Move the preview DiT back to the GPU if the last refinement left it in host memory."""
        if self._preview_swap is None or not self._preview_swap.on_host:
            return
        started = time.perf_counter()
        # Hand the decode's cached blocks back first, so the weights land as they did for the first request.
        torch.cuda.empty_cache()
        self._preview_swap.to_device(device)
        logger.info("MAGI-2 refiner: preview DiT back to GPU in %.1f s", time.perf_counter() - started)

    def _sample(self, latent: torch.Tensor, scheduler, cond_text: torch.Tensor, uncond_text: torch.Tensor,
                cfg: torch.Tensor, scale: float, block_size: tuple[int, int,
                                                                   int], fastvideo_args: FastVideoArgs) -> torch.Tensor:
        disable_tqdm = not getattr(fastvideo_args, "log_level_progress", True)
        for t in tqdm(scheduler.timesteps, disable=disable_tqdm):
            # As the release: guidance 0 runs the unconditional branch alone,
            # any other scale runs both branches.
            if scale == 0.0:
                v = self._velocity(latent, uncond_text, block_size)
            else:
                cond = self._velocity(latent, cond_text, block_size)
                uncond = self._velocity(latent, uncond_text, block_size)
                v = uncond + cfg * (cond - uncond)
            latent = scheduler.step(v, t, latent, return_dict=False)[0]
        return latent

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])
        result.add_check("prompt_embeds", batch.prompt_embeds, V.list_not_empty)
        return result


class Magi2PreviewReloadStage(PipelineStage):
    """Brings the preview DiT back to the GPU before the preview denoising.

    :class:`Magi2RefinerStage` leaves the preview DiT in host memory after
    refining; this runs before the next request's denoising stage. A no-op
    when the preview is already on the GPU (the first request).
    """

    def __init__(self, refiner_stage: Magi2RefinerStage) -> None:
        super().__init__()
        self.refiner_stage = refiner_stage

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        self.refiner_stage.reload_preview(get_local_torch_device())
        return batch


# cuDNN before 9.20 has no fast kernels for the Turbo VAE's 3D convolutions on Hopper: on H100 the 1080p decode took
# 630 s with 9.10.2 (pinned by torch's CUDA 12.6 wheels) and 13 s with 9.20, 9.24 or 9.29, at the same peak memory.
_FAST_TURBO_VAE_CUDNN = 92000


def slow_cudnn_for_turbo_vae(device: torch.device) -> int | None:
    """The loaded cuDNN version if it is known to run the Turbo VAE decode slowly on ``device``, else None."""
    if device.type != "cuda" or not torch.backends.cudnn.is_available():
        return None
    version = torch.backends.cudnn.version()
    if version is None or version >= _FAST_TURBO_VAE_CUDNN or torch.cuda.get_device_capability(device)[0] != 9:
        return None
    return version


class Magi2DecodingStage(DecodingStage):
    """Video decode with the Wan2.2 VAE or the release's Turbo VAE decoder.

    The Turbo VAE runs as the release does: bf16 weights and latent, its own
    latent de-normalization and sliding-window decode, no autocast.
    """

    def __init__(self, vae, turbo_vae=None, pipeline=None) -> None:
        super().__init__(vae=vae, pipeline=pipeline)
        self.turbo_vae = turbo_vae
        self._checked_cudnn = False

    @torch.no_grad()
    def decode(self, latents: torch.Tensor, fastvideo_args: FastVideoArgs) -> torch.Tensor:
        if self.turbo_vae is None:
            return super().decode(latents, fastvideo_args)
        device = get_local_torch_device()
        if not self._checked_cudnn:
            self._checked_cudnn = True
            version = slow_cudnn_for_turbo_vae(device)
            if version is not None:
                logger.warning(
                    "MAGI-2 Turbo VAE: cuDNN %d.%d.%d decodes about 48x slower on Hopper than 9.20 or newer (630 s "
                    "instead of 13 s for 1080p on H100). torch's CUDA 12.6 wheels pin cuDNN 9.10; use torch's CUDA 13 "
                    "wheels, or install nvidia-cudnn-cu12>=9.20 in this environment.", version // 10000,
                    version // 100 % 100, version % 100)
        self.turbo_vae = self.turbo_vae.to(device)
        image = self.turbo_vae.decode(latents.to(device=device, dtype=self.turbo_vae.dtype))
        if fastvideo_args.vae_cpu_offload:
            self.turbo_vae = self.turbo_vae.to("cpu")
        return (image.float() / 2 + 0.5).clamp(0, 1)

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        batch = super().forward(batch, fastvideo_args)
        output = batch.output
        if fastvideo_args.output_type != "latent" and isinstance(output, torch.Tensor) and output.is_cuda:
            # Quantize here and hand the main process host memory, as the MiniMax-H3 decode does. Otherwise the
            # main process quantizes the worker's CUDA tensor itself: at 1080p that leaves its own allocator holding
            # about 7.4 GB of GPU 0 for good, and the next request's preview denoising runs out of memory on H100.
            # Same bytes: the main process applies the same `pixels_to_uint8`.
            batch.output = pixels_to_uint8(output).cpu()
            del output
        return batch


__all__ = [
    "Magi2DecodingStage",
    "Magi2PreviewReloadStage",
    "Magi2RefinerPacked",
    "Magi2RefinerStage",
    "pack_refiner",
    "refiner_initial_latent",
    "unpack_refiner",
    "zero_snr_sigmas",
]
