# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 Preview pipeline stages: reference-image encoding, prompt encoding,
joint video/audio latents and the packed CFG denoising loop."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

import torch
from torch.distributed.tensor import DTensor
from tqdm import tqdm

from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.forward_context import set_forward_context
from fastvideo.logger import init_logger
from fastvideo.pipelines.basic.magi2.packing import Magi2RefImage, Magi2Sample, pack, unpack
from fastvideo.pipelines.basic.magi2.prompt import isolate_cjk_characters, normalize_prompt
from fastvideo.pipelines.basic.magi2.reference_image import (FIGURE_TOKEN, add_figure_reference, figure_token_indices,
                                                             pool_special_token, preprocess_reference_image)
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.base import PipelineStage
from fastvideo.pipelines.stages.input_validation import InputValidationStage
from fastvideo.pipelines.stages.text_encoding import TextEncodingStage
from fastvideo.pipelines.stages.validators import StageValidators as V
from fastvideo.pipelines.stages.validators import VerificationResult

logger = init_logger(__name__)

# Spatial stride of the Wan2.2 z48 VAE; the preview DiT uses patch size 1.
_SPATIAL_STRIDE = 16
# The preview latent advances one step per 8 frames of a 25 fps clip.
_PREVIEW_TEMPORAL_STRIDE = 8
_BASE_FPS = 25.0
# The only clip the model supports: 10 s, which the Wan2.2 VAE decodes to 125 frames at 12.5 fps.
_NUM_FRAMES = 125
_OUTPUT_FPS = 12.5
# ForwardBatch.extra key of the reference images' special tokens, [M, C_text].
REF_SPECIAL_TOKENS_KEY = "magi2_ref_image_special_tokens"


def _first(value: Any) -> Any:
    return value[0] if isinstance(value, list) else value


def clip_seconds(batch: ForwardBatch) -> float:
    """Clip length implied by the request (num_frames at fps)."""
    return float(_first(batch.num_frames)) / float(_first(batch.fps))


class Magi2InputValidationStage(InputValidationStage):
    """Checks the request and fills MAGI-2's default negative prompt.

    Rejects timings, video counts and trajectory outputs the pipeline cannot
    produce, and enables the negative branch when either the video or the audio
    scale needs it. Loads the request's ``image_path`` into ``batch.pil_image``.
    """

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        if not batch.negative_prompt:
            batch.negative_prompt = fastvideo_args.pipeline_config.negative_prompt
        batch = super().forward(batch, fastvideo_args)
        height, width = _first(batch.height), _first(batch.width)
        if height % _SPATIAL_STRIDE or width % _SPATIAL_STRIDE:
            raise ValueError(f"MAGI-2 height and width must be multiples of {_SPATIAL_STRIDE}, got {height}x{width}.")
        num_frames, fps = _first(batch.num_frames), _first(batch.fps)
        if num_frames != _NUM_FRAMES or fps != _OUTPUT_FPS:
            raise ValueError(f"MAGI-2 generates {_NUM_FRAMES} frames at {_OUTPUT_FPS} fps (10 s), "
                             f"got num_frames={num_frames}, fps={fps}.")
        if batch.num_videos_per_prompt != 1:
            raise ValueError("MAGI-2 generates one video per request, got "
                             f"num_videos_per_prompt={batch.num_videos_per_prompt}.")
        if batch.return_trajectory_latents or batch.return_trajectory_decoded:
            raise ValueError("MAGI-2 does not record the denoising trajectory; omit return_trajectory_latents "
                             "and return_trajectory_decoded.")
        # ForwardBatch derives this from the video scale alone.
        batch.do_classifier_free_guidance = (batch.guidance_scale > 1.0
                                             or fastvideo_args.pipeline_config.audio_guidance_scale > 1.0)
        return batch


class Magi2ReferenceImageStage(PipelineStage):
    """Image-to-video: encodes the reference image and points the prompt at it.

    The image is letterboxed to the generation's long edge, floored to a
    multiple of 32, rounded through bf16 and encoded with the Wan2.2 VAE
    (normalized posterior mean) into ``batch.image_latent`` ``[1, C, 1, h, w]``.
    The prompt gains the release's ``<Figure 1>`` hint, which the text stage
    pools into the image's special token. Without an image this is a no-op.
    """

    def __init__(self, vae) -> None:
        super().__init__()
        self.vae = vae

    @torch.no_grad()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        batch.image_latent = None
        batch.extra.pop(REF_SPECIAL_TOKENS_KEY, None)
        if batch.pil_image is None:
            return batch
        if not isinstance(batch.prompt, str):
            raise ValueError("MAGI-2 image-to-video takes one prompt per request.")
        pipeline_config = fastvideo_args.pipeline_config
        if not getattr(pipeline_config.vae_config, "load_encoder", False):
            raise ValueError("MAGI-2 image-to-video needs the VAE encoder; set vae_config.load_encoder=True.")
        device = get_local_torch_device()
        pixels = preprocess_reference_image(batch.pil_image,
                                            _first(batch.height),
                                            _first(batch.width),
                                            ref_image_type=pipeline_config.ref_image_type).to(device)
        vae_param = next(self.vae.parameters())
        original_device = vae_param.device
        self.vae = self.vae.to(device)
        latent = self.vae.encode(pixels.to(vae_param.dtype)).mean.float()
        if fastvideo_args.vae_cpu_offload:
            self.vae = self.vae.to(original_device)
        shift = self.vae.shift_factor
        scale = self.vae.scaling_factor
        latent = (latent - shift.to(latent.device, latent.dtype)) * scale.to(latent.device, latent.dtype)
        batch.image_latent = latent
        batch.prompt = add_figure_reference(batch.prompt)
        return batch

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        if batch.pil_image is not None:
            result.add_check("image_latent", batch.image_latent, [V.is_tensor, V.with_dims(5)])
        return result


class Magi2TextEncodingStage(TextEncodingStage):
    """Encodes a prompt as the release does.

    JSON prompts are rendered to compact markdown, the tokenizer isolates CJK
    characters, no chat template is applied, and the embedding is the text
    encoder's ``hidden_states[-(skip_layers + 1)]`` over the real tokens.
    """

    @torch.no_grad()
    def encode_text(
        self,
        text: str | list[str],
        fastvideo_args: FastVideoArgs,
        encoder_index: int | list[int] | None = None,
        return_attention_mask: bool = False,
        return_type: str = "list",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        max_length: int | Sequence[int | None] | None = None,
        truncation: bool | None = None,
        padding: bool | str | None = None,
    ):
        pipeline_config = fastvideo_args.pipeline_config
        texts = [text] if isinstance(text, str) else list(text)
        if len(texts) != 1:
            raise ValueError(f"MAGI-2 encodes one prompt per request, got {len(texts)}.")
        if isinstance(max_length, Sequence):
            max_length = max_length[0]
        max_length = max_length or pipeline_config.text_max_sequence_length

        tokenizer = isolate_cjk_characters(self.tokenizers[0])
        text_encoder = self.text_encoders[0]
        target_device = torch.device(device) if device is not None else get_local_torch_device()
        first_param = next(text_encoder.parameters(), None)
        input_device = first_param.device if first_param is not None else target_device
        moved_for_forward = False
        if (first_param is not None and not isinstance(first_param, DTensor)
                and input_device.type != target_device.type):
            text_encoder = text_encoder.to(target_device)
            input_device = target_device
            moved_for_forward = True

        inputs = tokenizer([normalize_prompt(texts[0])],
                           return_tensors="pt",
                           padding="longest",
                           max_length=max_length,
                           truncation=True)
        with set_forward_context(current_timestep=0, attn_metadata=None):
            outputs = text_encoder(input_ids=inputs["input_ids"].to(input_device),
                                   attention_mask=inputs["attention_mask"].to(input_device),
                                   output_hidden_states=True)
        prompt_embeds = outputs.hidden_states[-(pipeline_config.text_encoder_skip_layers + 1)]
        # The release casts the encoder output to bf16; keep it bf16-exact.
        prompt_embeds = prompt_embeds.to(device=target_device, dtype=dtype or torch.bfloat16, copy=True)
        attention_mask = torch.ones(prompt_embeds.shape[:2], dtype=torch.long, device=target_device)
        if moved_for_forward and fastvideo_args.text_encoder_cpu_offload:
            text_encoder.to("cpu")
        return self.return_embeds([prompt_embeds], [attention_mask], return_type, return_attention_mask, [0])

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        batch = super().forward(batch, fastvideo_args)
        if batch.image_latent is not None:
            # The image's special token: the prompt embedding pooled over the
            # tokens that spell "<Figure 1>" (zeros if the prompt lacks it).
            tokenizer = isolate_cjk_characters(self.tokenizers[0])
            max_length = batch.max_sequence_length or fastvideo_args.pipeline_config.text_max_sequence_length
            indices = figure_token_indices(tokenizer, normalize_prompt(batch.prompt), FIGURE_TOKEN, max_length)
            if not indices:
                logger.warning(
                    "MAGI-2 image-to-video: %s is not in the first %d prompt tokens, so the image's special "
                    "token is zero. Shorten the prompt or raise max_sequence_length.", FIGURE_TOKEN, max_length)
            special = pool_special_token(batch.prompt_embeds[0], indices)
            batch.extra[REF_SPECIAL_TOKENS_KEY] = special.unsqueeze(0)
        return batch


class Magi2LatentPreparationStage(PipelineStage):
    """Draws the video latent, then the audio latent, from the request generator.

    Order matters: the release draws ``[1, 48, T, H/16, W/16]`` first and the
    ``[1, L_audio, 64]`` audio noise second from the same RNG.
    """

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        pipeline_config = fastvideo_args.pipeline_config
        device = get_local_torch_device()
        seconds = clip_seconds(batch)
        video_frames = int(round(seconds * _BASE_FPS))
        latent_t = (video_frames - 1) // _PREVIEW_TEMPORAL_STRIDE + 1
        audio_len = int(round(seconds * pipeline_config.audio_latent_fps))
        latent_h = _first(batch.height) // _SPATIAL_STRIDE
        latent_w = _first(batch.width) // _SPATIAL_STRIDE
        channels = pipeline_config.dit_config.arch_config.video_in_channels
        generator = _first(batch.generator)
        gen_device = generator.device if generator is not None else device
        if batch.latents is None:
            batch.latents = torch.randn(1,
                                        channels,
                                        latent_t,
                                        latent_h,
                                        latent_w,
                                        generator=generator,
                                        device=gen_device,
                                        dtype=torch.float32).to(device)
        if batch.audio_latents is None:
            batch.audio_latents = torch.randn(1,
                                              audio_len,
                                              pipeline_config.audio_latent_channels,
                                              generator=generator,
                                              device=gen_device,
                                              dtype=torch.float32).to(device)
        batch.raw_latent_shape = batch.latents.shape
        return batch

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])
        result.add_check("audio_latents", batch.audio_latents, [V.is_tensor, V.with_dims(3)])
        return result


class Magi2DenoisingStage(PipelineStage):
    """Joint video/audio flow-UniPC sampling with packed CFG.

    Every step packs ``[cond, uncond]`` into one varlen sequence, runs the DiT
    once, and guides video and audio with their own scales; a scale of 1 or
    less leaves that modality unguided. Video and audio have separate
    scheduler instances with the same timesteps.
    """

    def __init__(self, transformer, scheduler) -> None:
        super().__init__()
        self.transformer = transformer
        self.scheduler = scheduler

    @torch.no_grad()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        pipeline_config = fastvideo_args.pipeline_config
        device = get_local_torch_device()
        video_scheduler = self.scheduler
        audio_scheduler = copy.deepcopy(self.scheduler)
        for scheduler in (video_scheduler, audio_scheduler):
            scheduler.set_timesteps(batch.num_inference_steps, device=device)
        batch.timesteps = video_scheduler.timesteps

        video_scale = float(batch.guidance_scale)
        audio_scale = float(pipeline_config.audio_guidance_scale)
        cond_text = batch.prompt_embeds[0][0]
        uncond_text = batch.negative_prompt_embeds[0][0] if batch.do_classifier_free_guidance else None
        time_dim = pipeline_config.dit_config.arch_config.time_channel_dim
        cond_refs: list[Magi2RefImage] = []
        uncond_refs: list[Magi2RefImage] = []
        if batch.image_latent is not None:
            # Image-to-video: the clean image follows the text in both CFG
            # halves (zeroed in the uncond half unless ref_image_for_uncond),
            # with the same special token.
            image = batch.image_latent[0].to(device=device, dtype=torch.float32)
            special = batch.extra[REF_SPECIAL_TOKENS_KEY][0]
            cond_refs = [Magi2RefImage(latent=image, special_token=special)]
            uncond_image = image if pipeline_config.ref_image_for_uncond else torch.zeros_like(image)
            uncond_refs = [Magi2RefImage(latent=uncond_image, special_token=special)]

        latent = batch.latents.to(device=device, dtype=torch.float32)
        audio = batch.audio_latents.to(device=device, dtype=torch.float32)
        disable_tqdm = not getattr(fastvideo_args, "log_level_progress", True)
        for t in tqdm(batch.timesteps, disable=disable_tqdm):
            t_norm = t.reshape(-1)[0].to(torch.float32) / 1000.0
            samples = [Magi2Sample(video=latent[0], audio=audio[0], text=cond_text, t=t_norm, ref_images=cond_refs)]
            if uncond_text is not None:
                samples.append(
                    Magi2Sample(video=latent[0], audio=audio[0], text=uncond_text, t=t_norm, ref_images=uncond_refs))
            packed = pack(samples, time_channel_dim=time_dim)
            with set_forward_context(current_timestep=0, attn_metadata=None):
                out = self.transformer(packed.tokens,
                                       coords_mapping=packed.coords,
                                       modality_mapping=packed.modality,
                                       seqlens=packed.seqlens,
                                       time_token_sequence=packed.time_tokens)
            videos, audios = unpack(packed, out)
            v_video, v_audio = videos[0].unsqueeze(0), audios[0].unsqueeze(0)
            if uncond_text is not None and video_scale > 1.0:
                v_video = videos[1].unsqueeze(0) + video_scale * (v_video - videos[1].unsqueeze(0))
            if uncond_text is not None and audio_scale > 1.0:
                v_audio = audios[1].unsqueeze(0) + audio_scale * (v_audio - audios[1].unsqueeze(0))
            latent = video_scheduler.step(v_video, t, latent, return_dict=False)[0]
            audio = audio_scheduler.step(v_audio, t, audio, return_dict=False)[0]

        batch.latents = latent
        batch.audio_latents = audio
        return batch

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])
        result.add_check("audio_latents", batch.audio_latents, [V.is_tensor, V.with_dims(3)])
        result.add_check("prompt_embeds", batch.prompt_embeds, V.list_not_empty)
        return result


__all__ = [
    "Magi2DenoisingStage",
    "Magi2InputValidationStage",
    "Magi2LatentPreparationStage",
    "Magi2ReferenceImageStage",
    "Magi2TextEncodingStage",
    "clip_seconds",
]
