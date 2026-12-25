# SPDX-License-Identifier: Apache-2.0
from typing import Any

import numpy as np
import torch
from diffusers.utils.torch_utils import randn_tensor

import fastvideo.envs as envs
from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.image_processor import ImageProcessor
from fastvideo.logger import init_logger
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.base import PipelineStage
from fastvideo.pipelines.stages.validators import StageValidators as V
from fastvideo.pipelines.stages.validators import VerificationResult

logger = init_logger(__name__)

_COSMOS_SPATIAL_SCALE = 8
_COSMOS_TEMPORAL_SCALE = 4


def _prompt_batch_size(batch: ForwardBatch) -> int:
    if isinstance(batch.prompt, list):
        base = len(batch.prompt)
    elif batch.prompt is not None:
        base = 1
    else:
        base = batch.prompt_embeds[0].shape[0]
    return base * batch.num_videos_per_prompt


def _require_hw(batch: ForwardBatch) -> tuple[int, int]:
    if batch.height is None or batch.width is None:
        raise ValueError("Height and width must be provided")
    return batch.height, batch.width


def _resolve_batch_seeds(batch: ForwardBatch, batch_size: int) -> list[int]:
    if batch.seeds and len(batch.seeds) == batch_size:
        return list(batch.seeds)
    base_seed = int(batch.seed if batch.seed is not None else 0)
    return [base_seed + i for i in range(batch_size)]


def _extract_vae_latents(encoder_output: Any, generator: Any | None = None) -> torch.Tensor:
    if hasattr(encoder_output, "latent_dist"):
        return encoder_output.latent_dist.sample(generator)
    if hasattr(encoder_output, "latents"):
        return encoder_output.latents
    if hasattr(encoder_output, "sample"):
        return encoder_output.sample(generator)
    if isinstance(encoder_output, torch.Tensor):
        return encoder_output
    attrs = [a for a in dir(encoder_output) if not a.startswith("_")]
    raise AttributeError(f"Could not access latents of provided encoder_output. Available attributes: {attrs}")


def _encode_cosmos_condition_video(
    vae: Any,
    video: torch.Tensor,
    batch_size: int,
    generator: Any,
    device: torch.device,
    out_dtype: torch.dtype,
    scheduler: Any,
    *,
    respect_handles_norm: bool,
) -> torch.Tensor:
    clips = (video[i] for i in range(batch_size)) if isinstance(generator, list) else video
    encoded = [
        _extract_vae_latents(vae.encode(clip.unsqueeze(0)),
                             torch.Generator(device="cpu").manual_seed(100)) for clip in clips
    ]
    init_latents = torch.cat(encoded, dim=0).to(out_dtype)

    # Only Cosmos 2.5 VAEs may normalize internally or come without a config.
    cfg = getattr(vae, "config", None) if respect_handles_norm else vae.config
    skip_norm = respect_handles_norm and bool(getattr(vae, "handles_latent_norm", False))
    if not skip_norm and cfg is not None and hasattr(cfg, "latents_mean") and hasattr(cfg, "latents_std"):
        mean = torch.tensor(cfg.latents_mean).view(1, cfg.z_dim, 1, 1, 1).to(device, out_dtype)
        std = torch.tensor(cfg.latents_std).view(1, cfg.z_dim, 1, 1, 1).to(device, out_dtype)
        # Read only here: schedulers used with self-normalizing VAEs may have no sigma_data.
        init_latents = (init_latents - mean) / std * scheduler.sigma_data
    return init_latents


def _clear_cosmos_cond(batch: ForwardBatch, *, always_clear_padding: bool = False) -> None:
    batch.conditioning_latents = None
    batch.cond_indicator = None
    batch.uncond_indicator = None
    batch.cond_mask = None
    batch.uncond_mask = None
    if always_clear_padding or hasattr(batch, "padding_mask"):
        batch.padding_mask = None


def _build_cosmos_masks(
    latents: torch.Tensor,
    batch_size: int,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    num_cond_latent_frames: int,
    do_cfg: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    pad_shape = (batch_size, 1, num_latent_frames, latent_height, latent_width)
    ones = latents.new_ones(pad_shape)
    zeros = latents.new_zeros(pad_shape)

    cond_ind = latents.new_zeros(1, 1, latents.size(2), 1, 1)
    cond_ind[:, :, :num_cond_latent_frames] = 1.0
    cond_mask = cond_ind * ones + (1 - cond_ind) * zeros

    if not do_cfg:
        return cond_ind, cond_mask, None, None

    uncond_ind = latents.new_zeros(1, 1, latents.size(2), 1, 1)
    uncond_ind[:, :, :num_cond_latent_frames] = 1.0
    uncond_mask = uncond_ind * ones + (1 - uncond_ind) * zeros
    return cond_ind, cond_mask, uncond_ind, uncond_mask


class LatentPreparationStage(PipelineStage):

    def __init__(
        self,
        scheduler,
        transformer,
        use_btchw_layout: bool = False,
        latent_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.scheduler = scheduler
        self.transformer = transformer
        self.use_btchw_layout = use_btchw_layout
        self.latent_dtype = latent_dtype

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        vae_arch = fastvideo_args.pipeline_config.vae_config.arch_config
        latent_num_frames = (batch.num_frames - 1) // vae_arch.temporal_compression_ratio + 1

        if not batch.prompt_embeds:
            if batch.keyboard_cond is not None:
                base_bs = batch.keyboard_cond.shape[0]
            elif batch.mouse_cond is not None:
                base_bs = batch.mouse_cond.shape[0]
            elif batch.image_embeds:
                base_bs = batch.image_embeds[0].shape[0]
            else:
                base_bs = 1
            batch_size = base_bs * batch.num_videos_per_prompt
        else:
            batch_size = _prompt_batch_size(batch)

        device = get_local_torch_device()
        if not batch.prompt_embeds:
            # Create a dummy zero-length text embedding to satisfy downstream checks.
            # Matrix-Game models have text_dim=0 and ignore encoder_hidden_states.
            t_dtype = next(self.transformer.parameters()).dtype
            batch.prompt_embeds = [
                torch.zeros(batch_size, 0, self.transformer.hidden_size, device=device, dtype=t_dtype)
            ]
            batch.negative_prompt_embeds = []
            batch.do_classifier_free_guidance = False

        dtype = self.latent_dtype or batch.prompt_embeds[0].dtype
        height, width = _require_hw(batch)
        num_frames = latent_num_frames if latent_num_frames is not None else batch.num_frames
        lat_h = height // vae_arch.spatial_compression_ratio
        lat_w = width // vae_arch.spatial_compression_ratio
        channels = self.transformer.num_channels_latents

        if self.use_btchw_layout:
            shape = (batch_size, num_frames, channels, lat_h, lat_w)
            bcthw_shape = (batch_size, channels, num_frames, lat_h, lat_w)
        else:
            shape = (batch_size, channels, num_frames, lat_h, lat_w)
            bcthw_shape = shape

        generator = batch.generator
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators.")

        latents = batch.latents
        if latents is None:
            latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        else:
            latents = latents.to(device)

        if hasattr(self.scheduler, "init_noise_sigma"):
            latents = latents * self.scheduler.init_noise_sigma

        batch.latents = latents
        batch.raw_latent_shape = bcthw_shape
        return batch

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


class CosmosLatentPreparationStage(PipelineStage):
    """Replicates the logic from diffusers' Cosmos2VideoToWorldPipeline.prepare_latents()."""

    def __init__(self, scheduler, transformer, vae=None) -> None:
        super().__init__()
        self.scheduler = scheduler
        self.transformer = transformer
        self.vae = vae

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        batch_size = _prompt_batch_size(batch)
        height, width = _require_hw(batch)
        dtype = torch.float32
        device = get_local_torch_device()
        num_frames = batch.num_frames

        lat_h = height // _COSMOS_SPATIAL_SCALE
        lat_w = width // _COSMOS_SPATIAL_SCALE
        num_latent_frames = (num_frames - 1) // _COSMOS_TEMPORAL_SCALE + 1
        # Cosmos transformer expects in_channels - 1 for the latent channels
        shape = (batch_size, self.transformer.config.in_channels - 1, num_latent_frames, lat_h, lat_w)

        video: torch.Tensor | None = None
        if getattr(batch, "video", None) is not None:
            video = batch.video
        elif getattr(batch, "pil_image", None) is not None:
            proc = ImageProcessor(vae_scale_factor=_COSMOS_SPATIAL_SCALE)
            video = proc.preprocess(batch.pil_image, height, width).unsqueeze(2).to(device=device, dtype=torch.bfloat16)
        elif getattr(batch, "preprocessed_image", None) is not None:
            pre = batch.preprocessed_image
            if isinstance(pre, torch.Tensor):
                if pre.dim() == 4:  # [B, C, H, W] -> [B, C, T, H, W]
                    video = pre.unsqueeze(2)
                elif pre.dim() == 5:
                    video = pre
        else:
            logger.info("CosmosLatentPreparationStage - No video input sources found")

        conditioning_latents: torch.Tensor | None = None
        num_cond_latent_frames = 0
        if video is not None:
            num_cond_frames = video.size(2)
            if num_cond_frames >= num_frames:
                num_cond_latent_frames = (num_frames - 1) // _COSMOS_TEMPORAL_SCALE + 1
                video = video[:, :, -num_frames:]
            else:
                num_cond_latent_frames = (num_cond_frames - 1) // _COSMOS_TEMPORAL_SCALE + 1
                pad = video[:, :, -1:].repeat(1, 1, num_frames - num_cond_frames, 1, 1)
                video = torch.cat([video, pad], dim=2)

            if self.vae is not None:
                self.vae = self.vae.to(device)
                self.vae = self.vae.to(dtype=video.dtype)
                conditioning_latents = _encode_cosmos_condition_video(
                    self.vae,
                    video,
                    batch_size,
                    batch.generator,
                    device,
                    dtype,
                    self.scheduler,
                    respect_handles_norm=False,
                )
                # Offload VAE to CPU after encoding to save memory
                self.vae.to("cpu")

        if batch.latents is None:
            latents = randn_tensor(
                shape,
                generator=torch.Generator(device="cpu").manual_seed(200),
                device=device,
                dtype=dtype,
            )
        else:
            latents = batch.latents.to(device=device, dtype=dtype)
        latents = latents * self.scheduler.sigma_max

        cond_ind, cond_mask, uncond_ind, uncond_mask = _build_cosmos_masks(
            latents,
            batch_size,
            num_latent_frames,
            lat_h,
            lat_w,
            num_cond_latent_frames,
            batch.do_classifier_free_guidance,
        )

        batch.latents = latents
        batch.raw_latent_shape = latents.shape
        batch.conditioning_latents = conditioning_latents
        batch.cond_indicator = cond_ind
        batch.uncond_indicator = uncond_ind
        batch.cond_mask = cond_mask
        batch.uncond_mask = uncond_mask
        return batch


class Cosmos25LatentPreparationStage(CosmosLatentPreparationStage):

    @staticmethod
    def _arch_invariant_randn(
        shape: tuple[int, ...],
        *,
        seed: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Architecture-invariant RNG (matches cosmos_predict2.misc.arch_invariant_rand)."""
        arr = np.random.RandomState(seed).standard_normal(shape).astype(np.float32)
        return torch.from_numpy(arr).to(device=device, dtype=dtype)

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        batch_size = _prompt_batch_size(batch)
        height, width = _require_hw(batch)
        dtype = torch.float32
        device = get_local_torch_device()
        num_frames = batch.num_frames

        lat_h = height // _COSMOS_SPATIAL_SCALE
        lat_w = width // _COSMOS_SPATIAL_SCALE
        num_latent_frames = (num_frames - 1) // _COSMOS_TEMPORAL_SCALE + 1
        shape = (batch_size, self.transformer.config.in_channels, num_latent_frames, lat_h, lat_w)

        video: torch.Tensor | None = None
        image_conditioning = False
        if getattr(batch, "pil_image", None) is not None:
            proc = ImageProcessor(vae_scale_factor=_COSMOS_SPATIAL_SCALE)
            video = proc._preprocess_cosmos25(batch.pil_image, height, width).unsqueeze(2).to(device=device,
                                                                                              dtype=torch.bfloat16)
            image_conditioning = True
        elif getattr(batch, "preprocessed_image", None) is not None:
            pre = batch.preprocessed_image
            if isinstance(pre, torch.Tensor):
                if pre.dim() == 4:
                    video = pre.unsqueeze(2)
                    image_conditioning = True
                elif pre.dim() == 5:
                    video = pre
        elif isinstance(getattr(batch, "video_latent", None), torch.Tensor):
            if batch.video_latent.dim() == 5:
                video = batch.video_latent
        else:
            logger.info("CosmosLatentPreparationStage - No video input sources found")

        conditioning_latents: torch.Tensor | None = None
        num_cond_latent_frames = 0
        if video is not None:
            # Avoid missing CUDA fallback kernels in some builds by using fp16 contiguous input.
            video = video.to(device=device, dtype=torch.float16).contiguous()
            num_video_frames = int(video.size(2))

            ncf = getattr(batch, "num_cond_frames", None)
            if isinstance(ncf, int) and ncf > 0:
                num_cond_frames_eff = min(int(ncf), num_video_frames)
            else:
                num_cond_frames_eff = num_video_frames if image_conditioning else 1

            if num_video_frames >= num_cond_frames_eff:
                cond_video = video[:, :, -num_cond_frames_eff:]
            else:
                pad = video[:, :, -1:].repeat(1, 1, num_cond_frames_eff - num_video_frames, 1, 1)
                cond_video = torch.cat([video, pad], dim=2)

            if num_cond_frames_eff >= num_frames:
                video = cond_video[:, :, -num_frames:]
                num_cond_latent_frames = (num_frames - 1) // _COSMOS_TEMPORAL_SCALE + 1
            else:
                num_cond_latent_frames = (num_cond_frames_eff - 1) // _COSMOS_TEMPORAL_SCALE + 1
                num_pad = num_frames - num_cond_frames_eff
                if image_conditioning:
                    pad = cond_video.new_full(
                        (cond_video.size(0), cond_video.size(1), num_pad, cond_video.size(3), cond_video.size(4)),
                        -1.0,
                    )
                else:
                    pad = cond_video[:, :, -1:].repeat(1, 1, num_pad, 1, 1)
                video = torch.cat([cond_video, pad], dim=2)

            if envs.FASTVIDEO_COSMOS25_LOG_KNOBS.get():
                logger.info(
                    "[Cosmos2.5 latent_prep] using conditioning input: image=%s video_latent=%s video_path=%s | "
                    "num_video_frames=%s num_cond_frames=%s num_frames=%s",
                    bool(image_conditioning),
                    isinstance(getattr(batch, "video_latent", None), torch.Tensor),
                    getattr(batch, "video_path", None),
                    num_video_frames,
                    num_cond_frames_eff,
                    num_frames,
                )

            if self.vae is not None:
                self.vae = self.vae.to(device)
                self.vae = self.vae.to(dtype=video.dtype)
                conditioning_latents = _encode_cosmos_condition_video(
                    self.vae,
                    video,
                    batch_size,
                    batch.generator,
                    device,
                    dtype,
                    self.scheduler,
                    respect_handles_norm=True,
                )
                # Offload VAE to CPU after encoding to save memory
                self.vae.to("cpu")

        if batch.latents is None:
            seed = int(batch.seed if batch.seed is not None else 0)
            latents = self._arch_invariant_randn(shape, seed=seed, device=device,
                                                 dtype=torch.float32).to(torch.bfloat16)
        else:
            latents = batch.latents.to(device=device, dtype=torch.bfloat16)

        cond_ind, cond_mask, uncond_ind, uncond_mask = _build_cosmos_masks(
            latents,
            batch_size,
            num_latent_frames,
            lat_h,
            lat_w,
            num_cond_latent_frames,
            batch.do_classifier_free_guidance,
        )

        batch.latents = latents
        batch.raw_latent_shape = latents.shape
        batch.conditioning_latents = conditioning_latents
        batch.cond_indicator = cond_ind
        batch.uncond_indicator = uncond_ind
        batch.cond_mask = cond_mask
        batch.uncond_mask = uncond_mask
        batch.padding_mask = latents.new_zeros(batch_size, 1, height, width)
        return batch

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check(
            "prompt_or_embeds",
            None,
            lambda _: V.string_or_list_strings(batch.prompt) or V.list_not_empty(batch.prompt_embeds),
        )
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


class Cosmos25T2WLatentPreparationStage(PipelineStage):

    def __init__(self, scheduler, transformer) -> None:
        super().__init__()
        self.scheduler = scheduler
        self.transformer = transformer

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        batch_size = _prompt_batch_size(batch)
        height, width = _require_hw(batch)
        device = get_local_torch_device()
        num_latent_frames = (batch.num_frames - 1) // _COSMOS_TEMPORAL_SCALE + 1
        shape = (
            batch_size,
            self.transformer.config.in_channels,
            num_latent_frames,
            height // _COSMOS_SPATIAL_SCALE,
            width // _COSMOS_SPATIAL_SCALE,
        )

        if batch.latents is None:
            seed = int(batch.seed if batch.seed is not None else 0)
            latents = Cosmos25LatentPreparationStage._arch_invariant_randn(shape,
                                                                           seed=seed,
                                                                           device=device,
                                                                           dtype=torch.float32).to(torch.bfloat16)
        else:
            latents = batch.latents.to(device=device, dtype=torch.bfloat16)

        batch.latents = latents
        batch.raw_latent_shape = latents.shape
        _clear_cosmos_cond(batch)
        return batch

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        return Cosmos25LatentPreparationStage.verify_input(self, batch, fastvideo_args)  # type: ignore[arg-type]

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        return Cosmos25LatentPreparationStage.verify_output(self, batch, fastvideo_args)  # type: ignore[arg-type]


class Cosmos25DistilledT2WLatentPreparationStage(Cosmos25T2WLatentPreparationStage):

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        batch_size = _prompt_batch_size(batch)
        height, width = _require_hw(batch)
        device = get_local_torch_device()
        shape = (
            batch_size,
            self.transformer.config.in_channels,
            (batch.num_frames - 1) // _COSMOS_TEMPORAL_SCALE + 1,
            height // _COSMOS_SPATIAL_SCALE,
            width // _COSMOS_SPATIAL_SCALE,
        )

        if batch.latents is None:
            # NVIDIA's released distilled inference creates FP32 noise on the
            # execution device, then carries the sampler state in FP64.
            seeds = _resolve_batch_seeds(batch, batch_size)
            latents = torch.stack([
                torch.randn(
                    shape[1:],
                    generator=torch.Generator(device=device).manual_seed(seed),
                    device=device,
                    dtype=torch.float32,
                ) for seed in seeds
            ])
        else:
            latents = batch.latents.to(device=device, dtype=torch.float32)

        batch.latents = latents
        batch.raw_latent_shape = latents.shape
        _clear_cosmos_cond(batch, always_clear_padding=True)
        return batch


class Cosmos25DFDV2WLatentPreparationStage(PipelineStage):

    def __init__(self, scheduler, transformer, vae) -> None:
        super().__init__()
        self.scheduler = scheduler
        self.transformer = transformer
        self.vae = vae

    @staticmethod
    def _batch_size(batch: ForwardBatch) -> int:
        return _prompt_batch_size(batch)

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        batch_size = self._batch_size(batch)
        height, width = _require_hw(batch)
        if batch.pil_image is None and batch.preprocessed_image is None:
            raise ValueError("Cosmos Predict2.5 DFD requires one conditioning image")

        device = get_local_torch_device()
        latent_frames = (batch.num_frames - 1) // _COSMOS_TEMPORAL_SCALE + 1
        shape = (
            batch_size,
            self.transformer.config.in_channels,
            latent_frames,
            height // _COSMOS_SPATIAL_SCALE,
            width // _COSMOS_SPATIAL_SCALE,
        )

        # FastGen creates BF16 noise directly on the execution device before
        # encoding the conditioning image. Keep that RNG and cast boundary.
        if batch.latents is None:
            seeds = _resolve_batch_seeds(batch, batch_size)
            noise = torch.stack([
                torch.randn(
                    shape[1:],
                    generator=torch.Generator(device=device).manual_seed(seed),
                    device=device,
                    dtype=torch.bfloat16,
                ) for seed in seeds
            ])
            latents = self.scheduler.scale_noise(torch.zeros_like(noise), noise=noise)
        else:
            latents = batch.latents.to(device=device, dtype=torch.bfloat16)

        if batch.preprocessed_image is not None:
            img = batch.preprocessed_image
            if img.ndim == 4:
                img = img.unsqueeze(2)
            elif img.ndim != 5:
                raise ValueError(f"preprocessed_image must be 4D or 5D, got {img.ndim}D")
            img = img[:, :, :1]
        else:
            img = ImageProcessor(vae_scale_factor=_COSMOS_SPATIAL_SCALE)._preprocess_cosmos25(
                batch.pil_image, height, width).unsqueeze(2)

        if img.shape[0] == 1 and batch_size > 1:
            img = img.repeat(batch_size, 1, 1, 1, 1)
        if img.shape[0] != batch_size:
            raise ValueError(f"conditioning image batch is {img.shape[0]}, expected {batch_size}")
        img = img.to(device=device, dtype=torch.float16).contiguous()

        self.vae = self.vae.to(device=device, dtype=img.dtype)
        encoded = self.vae.encode(img)
        if hasattr(encoded, "latent_dist"):
            encoded = encoded.latent_dist

        if hasattr(encoded, "sample"):
            # FastGen builds this condition deterministically (``mode="argmax"``);
            # ``Cosmos25WanVAE`` therefore returns the posterior mean from ``sample``.
            gens = batch.generator if isinstance(batch.generator, list) else None
            samples = []
            for idx in range(batch_size):
                gen = gens[idx] if gens and idx < len(gens) else None
                if batch_size == 1:
                    samples.append(encoded.sample(gen))
                else:
                    samples.append(self.vae.encode(img[idx:idx + 1]).sample(gen))
            cond_latents = torch.cat(samples, dim=0)
        elif hasattr(encoded, "latents"):
            cond_latents = encoded.latents
        elif torch.is_tensor(encoded):
            cond_latents = encoded
        else:
            raise TypeError(f"Unsupported Cosmos25 VAE encoder output: {type(encoded)}")

        cfg = getattr(self.vae, "config", None)
        if (not bool(getattr(self.vae, "handles_latent_norm", False)) and cfg is not None
                and getattr(cfg, "latents_mean", None) is not None and getattr(cfg, "latents_std", None) is not None):
            mean = torch.tensor(cfg.latents_mean, device=device, dtype=cond_latents.dtype).view(1, -1, 1, 1, 1)
            std = torch.tensor(cfg.latents_std, device=device, dtype=cond_latents.dtype).view(1, -1, 1, 1, 1)
            cond_latents = (cond_latents - mean) / std
        cond_latents = cond_latents[:, :, :1].to(torch.bfloat16)
        self.vae.to("cpu")

        cond_ind = latents.new_zeros(batch_size, 1, latent_frames, 1, 1)
        cond_ind[:, :, :1] = 1
        cond_mask = cond_ind.expand(-1, 1, -1, shape[-2], shape[-1]).contiguous()

        batch.latents = latents
        batch.raw_latent_shape = latents.shape
        batch.conditioning_latents = cond_latents
        batch.cond_indicator = cond_ind
        batch.cond_mask = cond_mask
        batch.uncond_indicator = None
        batch.uncond_mask = None
        batch.padding_mask = latents.new_zeros(batch_size, 1, shape[-2], shape[-1])
        return batch

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        return Cosmos25LatentPreparationStage.verify_input(self, batch, fastvideo_args)  # type: ignore[arg-type]

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = Cosmos25LatentPreparationStage.verify_output(self, batch, fastvideo_args)  # type: ignore[arg-type]
        result.add_check("conditioning_latents", batch.conditioning_latents, [V.is_tensor, V.with_dims(5)])
        result.add_check("cond_mask", batch.cond_mask, [V.is_tensor, V.with_dims(5)])
        return result


class Cosmos25V2WLatentPreparationStage(Cosmos25LatentPreparationStage):
    """Cosmos 2.5 V2W/I2W latent preparation stage (conditioning-aware)."""


class Cosmos25AutoLatentPreparationStage(PipelineStage):

    def __init__(self, scheduler, transformer, vae=None) -> None:
        super().__init__()
        self._t2w = Cosmos25T2WLatentPreparationStage(scheduler=scheduler, transformer=transformer)
        self._v2w = Cosmos25V2WLatentPreparationStage(scheduler=scheduler, transformer=transformer, vae=vae)

    @staticmethod
    def _has_conditioning_input(batch: ForwardBatch) -> bool:
        return (getattr(batch, "pil_image", None) is not None or getattr(batch, "preprocessed_image", None) is not None
                or bool(getattr(batch, "video_path", None))
                or isinstance(getattr(batch, "video_latent", None), torch.Tensor))

    def _select_delegate(self, batch: ForwardBatch) -> PipelineStage:
        return self._v2w if self._has_conditioning_input(batch) else self._t2w

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        return self._select_delegate(batch).forward(batch, fastvideo_args)

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        return self._select_delegate(batch).verify_input(batch, fastvideo_args)

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        return self._select_delegate(batch).verify_output(batch, fastvideo_args)
