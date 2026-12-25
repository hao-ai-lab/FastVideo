# SPDX-License-Identifier: Apache-2.0
"""Latent preparation stage for LTX-2 pipelines."""

import math
from pathlib import Path

import torch
from diffusers.utils.torch_utils import randn_tensor

from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.models.dits.ltx2 import VideoLatentShape
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.base import PipelineStage
from fastvideo.pipelines.basic.ltx2.stages.ltx2_image_conditioning import (LTX2_VIDEO_CLEAN_LATENT_KEY,
                                                                           LTX2_VIDEO_DENOISE_MASK_KEY,
                                                                           apply_ltx2_gaussian_noiser,
                                                                           build_ltx2_image_conditioning)
from fastvideo.pipelines.stages.validators import StageValidators as V
from fastvideo.pipelines.stages.validators import VerificationResult

logger = init_logger(__name__)


def _randn_ltx2_video_latents(
    *,
    shape: tuple[int, int, int, int, int],
    transformer,
    generator,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Match official LTX-2 video noise sampling order.

    Official code builds a patchified latent state first, then samples noise in
    token order. FastVideo stores latents in [B, C, T, H, W], so we sample in
    token order here and unpatchify back to native layout.
    """
    patchifier = getattr(transformer, "patchifier", None)
    if patchifier is None or not callable(getattr(patchifier, "unpatchify", None)):
        return randn_tensor(shape, generator=generator, device=device, dtype=dtype)

    video_shape = VideoLatentShape.from_torch_shape(torch.Size(shape))
    patch_volume = math.prod(getattr(patchifier, "patch_size", (1, 1, 1)))
    patch_shape = (shape[0], patchifier.get_token_count(video_shape), shape[1] * patch_volume)
    # `torch.randn` accepts only a single torch.Generator. Some callers
    # (e.g. InputValidationStage) hand us a one-element list when
    # num_videos_per_prompt == 1; unwrap it here. For batched sampling
    # (>1 sample) this collapses to the first generator — match this
    # against expected reproducibility semantics if that path is ever used.
    if isinstance(generator, list):
        generator = generator[0] if generator else None
    patch_noise = torch.randn(patch_shape, generator=generator, device=device, dtype=dtype)
    return patchifier.unpatchify(patch_noise, video_shape)


def _generator_on_device(batch: ForwardBatch, device: torch.device):
    """Return ``batch.generator``, reseeded on ``device`` (and stored on the batch) when it lives on another type."""
    generator = batch.generator
    if isinstance(generator, list):
        if generator and generator[0].device.type != device.type:
            seeds = batch.seeds
            if seeds is None and batch.seed is not None:
                seeds = [batch.seed + i for i in range(len(generator))]
            if seeds is not None:
                generator = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    elif generator is not None and generator.device.type != device.type:
        generator = torch.Generator(device=device)
        if batch.seed is not None:
            generator.manual_seed(batch.seed)
    batch.generator = generator
    return generator


class LTX2LatentPreparationStage(PipelineStage):
    """Prepare initial LTX-2 latents without relying on a diffusers scheduler."""

    def __init__(self, transformer, vae) -> None:
        super().__init__()
        self.transformer = transformer
        self.vae = vae

    def forward(
        self,
        batch: ForwardBatch,
        fastvideo_args: FastVideoArgs,
    ) -> ForwardBatch:
        latent_num_frames = self._adjust_video_length(batch, fastvideo_args)
        if not batch.prompt_embeds:
            batch_size = 1
        elif isinstance(batch.prompt, list):
            batch_size = len(batch.prompt)
        elif batch.prompt is not None:
            batch_size = 1
        else:
            batch_size = batch.prompt_embeds[0].shape[0]
        batch_size *= batch.num_videos_per_prompt

        device = get_local_torch_device()
        if not batch.prompt_embeds:
            transformer_dtype = next(self.transformer.parameters()).dtype
            batch.prompt_embeds = [
                torch.zeros(batch_size, 0, self.transformer.hidden_size, device=device, dtype=transformer_dtype)
            ]
            batch.negative_prompt_embeds = []
            batch.do_classifier_free_guidance = False

        dtype = batch.prompt_embeds[0].dtype
        legacy_noise_order = fastvideo_args.ltx2_legacy_native_noise_order
        generator = batch.generator if legacy_noise_order else _generator_on_device(batch, device)
        num_frames = latent_num_frames if latent_num_frames is not None else batch.num_frames
        height, width = batch.height, batch.width
        if height is None or width is None:
            raise ValueError("Height and width must be provided")

        spatial_ratio = fastvideo_args.pipeline_config.vae_config.arch_config.spatial_compression_ratio
        if height % spatial_ratio != 0 or width % spatial_ratio != 0:
            raise ValueError(f"Height and width must be divisible by {spatial_ratio} "
                             f"but are {height} and {width}.")
        shape = (batch_size, self.transformer.num_channels_latents, num_frames, height // spatial_ratio,
                 width // spatial_ratio)

        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(f"You have passed a list of generators of length {len(generator)}, "
                             f"but requested an effective batch size of {batch_size}.")

        latents = batch.latents
        latent_path = fastvideo_args.ltx2_initial_latent_path
        if latents is not None:
            latents = latents.to(device)
        elif latent_path:
            latents = self._load_initial_latent(latent_path, device, dtype)
        if latents is None:
            if legacy_noise_order:
                latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
            else:
                latents = _randn_ltx2_video_latents(shape=shape,
                                                    transformer=self.transformer,
                                                    generator=generator,
                                                    device=device,
                                                    dtype=dtype)
            if latent_path and fastvideo_args.is_output_rank:
                self._save_initial_latent(latent_path, latents)

        image_conditioning = build_ltx2_image_conditioning(batch=batch,
                                                           latents=latents,
                                                           vae=self.vae,
                                                           height=height,
                                                           width=width)
        if image_conditioning is None:
            batch.extra.pop(LTX2_VIDEO_CLEAN_LATENT_KEY, None)
            batch.extra.pop(LTX2_VIDEO_DENOISE_MASK_KEY, None)
        else:
            latents = apply_ltx2_gaussian_noiser(
                noise=latents,
                clean_latent=image_conditioning.clean_latent,
                denoise_mask=image_conditioning.denoise_mask,
                noise_scale=1.0,
            )
            batch.extra[LTX2_VIDEO_CLEAN_LATENT_KEY] = image_conditioning.clean_latent
            batch.extra[LTX2_VIDEO_DENOISE_MASK_KEY] = image_conditioning.denoise_mask
            logger.info(
                "[LTX2] Applied conditioning for stage-1: images=%d latent=%s.",
                len(image_conditioning.images),
                image_conditioning.latent_conditioned,
            )

        batch.latents = latents
        batch.raw_latent_shape = shape
        return batch

    def _adjust_video_length(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> int | None:
        vae_config = fastvideo_args.pipeline_config.vae_config
        if not vae_config.use_temporal_scaling_frames:
            return None
        return int((batch.num_frames - 1) // vae_config.arch_config.temporal_compression_ratio + 1)

    def _load_initial_latent(self, latent_path: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
        path = Path(latent_path)
        if not path.exists():
            return None
        latent = torch.load(path, map_location=device)
        if isinstance(latent, dict):
            latent = latent.get("video_latent", latent.get("latent"))
        if not torch.is_tensor(latent):
            raise TypeError(f"Expected tensor for initial latent in {path}")
        logger.info("[LTX2] Loaded initial latent from %s", path)
        return latent.to(device=device, dtype=dtype)

    def _save_initial_latent(self, latent_path: str, latents: torch.Tensor) -> None:
        path = Path(latent_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            return
        torch.save({"video_latent": latents.detach().cpu()}, path)
        logger.info("[LTX2] Saved initial latent to %s", path)

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check(
            "prompt_or_embeds",
            None,
            lambda _: V.string_or_list_strings(batch.prompt) or not batch.prompt_embeds or V.list_not_empty(
                batch.prompt_embeds),
        )
        if batch.prompt_embeds:
            result.add_check("prompt_embeds", batch.prompt_embeds, V.list_of_tensors)
        result.add_check("num_videos_per_prompt", batch.num_videos_per_prompt, V.positive_int)
        result.add_check("generator", batch.generator, V.generator_or_list_generators)
        result.add_check("num_frames", batch.num_frames, V.positive_int)
        result.add_check("height", batch.height, V.positive_int)
        result.add_check("width", batch.width, V.positive_int)
        result.add_check("latents", batch.latents, V.none_or_tensor)
        return result

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])
        result.add_check("raw_latent_shape", batch.raw_latent_shape, V.is_tuple)
        return result
