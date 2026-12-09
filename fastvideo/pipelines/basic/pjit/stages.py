# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Linum Inc.
# Sampling arithmetic adapted from https://github.com/Linum-AI/pjit-21k/blob/main/pjit_21k/sampler.py
"""P-JiT caption conditioning and pixel-space Euler sampling."""

from __future__ import annotations

import math
from typing import cast

import torch
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

from fastvideo.configs.models.dits.pjit import PJiTArchConfig
from fastvideo.configs.pipelines.pjit import PJiTPipelineConfig
from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.forward_context import set_forward_context
from fastvideo.models import pinned_offload
from fastvideo.models.encoders.pjit_21k import PJiTTextConditioner
from fastvideo.pipelines.lazy_module import is_lazy_module
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.base import PipelineStage
from fastvideo.pipelines.stages.validators import V, VerificationResult


def _one_caption(prompt: str | list[str] | None) -> str:
    if isinstance(prompt, list) and len(prompt) == 1:
        prompt = prompt[0]
    if not isinstance(prompt, str):
        raise ValueError("P-JiT requires one caption per request.")
    return prompt


def _one_caption_embedding(embeddings: list[torch.Tensor], arch: PJiTArchConfig) -> torch.Tensor:
    if len(embeddings) != 1 or not isinstance(embeddings[0], torch.Tensor):
        raise ValueError("P-JiT requires one tensor per caption embedding.")
    embedding = embeddings[0]
    if embedding.ndim == 3 and embedding.shape[0] == 1:
        embedding = embedding[0]  # Precomputed embeddings may include a singleton batch dimension.
    if (embedding.ndim != 2 or not 1 <= embedding.shape[0] <= arch.text_len or embedding.shape[1] != arch.text_dim
            or not embedding.is_floating_point()):
        raise ValueError(f"P-JiT requires a floating-point caption embedding of shape [L, {arch.text_dim}] "
                         f"with 1 <= L <= {arch.text_len}. Got {tuple(embedding.shape)} with dtype {embedding.dtype}.")
    return embedding


def _validate_request(batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> None:
    if batch.num_frames != 1:
        raise ValueError("P-JiT generates still images and requires num_frames=1.")
    if type(batch.num_videos_per_prompt) is not int or batch.num_videos_per_prompt < 1:
        raise ValueError("P-JiT num_videos_per_prompt must be a positive integer.")
    if (batch.image_path or batch.video_path or batch.references or batch.pil_image is not None
            or batch.last_image is not None):
        raise ValueError("P-JiT accepts text-to-image requests without image or video conditioning.")
    height, width = batch.height, batch.width
    if not isinstance(height, int) or not isinstance(width, int) or min(height, width) < 1:
        raise ValueError("P-JiT requires positive integer image dimensions.")
    if not V.positive_int(batch.num_inference_steps):
        raise ValueError("P-JiT requires a positive integer number of Euler steps.")
    if batch.sigmas is not None:
        raise ValueError("P-JiT uses a uniform Euler schedule. Set num_inference_steps instead of sigmas.")
    if not math.isfinite(batch.guidance_scale):
        raise ValueError("P-JiT guidance_scale must be finite.")
    if (batch.guidance_scale_2 != batch.guidance_scale or batch.true_cfg_scale != 1.0 or batch.guidance_rescale != 0.0
            or batch.use_embedded_guidance):
        raise ValueError("P-JiT uses guidance_scale for adaptive projected guidance. Secondary, rescaled, "
                         "and embedded CFG are unsupported.")

    arch = cast(PJiTPipelineConfig, fastvideo_args.pipeline_config).dit_config.arch_config
    limit = batch.max_sequence_length
    if limit is not None and (type(limit) is not int or not 1 <= limit <= arch.text_len):
        raise ValueError(f"P-JiT max_sequence_length must be an integer from 1 to {arch.text_len}.")
    _, patch_height, patch_width = arch.patch
    if height > patch_height * arch.rope_max_positions or width > patch_width * arch.rope_max_positions:
        raise ValueError("P-JiT image dimensions exceed the checkpoint's RoPE table length.")
    captions = (
        (batch.prompt, batch.prompt_embeds),
        (batch.negative_prompt or "", batch.negative_prompt_embeds),
    )
    for caption, embeddings in captions:
        if embeddings:
            embedding = _one_caption_embedding(embeddings, arch)
            if limit is not None and embedding.size(0) > limit:
                raise ValueError("Precomputed P-JiT caption embedding exceeds max_sequence_length.")
        else:
            _one_caption(caption)


class PJiTInputValidationStage(PipelineStage):
    """Validate a batch of still images sharing one caption before loading the encoder."""

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        # Request checks also run when stage verification is disabled.
        _validate_request(batch, fastvideo_args)
        return batch


class PJiTTextEncodingStage(PipelineStage):
    performance_component_metric = "text_encoder_time_s"

    def __init__(self, text_encoder, tokenizer) -> None:
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        arch = cast(PJiTPipelineConfig, fastvideo_args.pipeline_config).dit_config.arch_config

        def valid_caption(embeddings: list[torch.Tensor]) -> bool:
            return V.is_list(embeddings) and V.is_tensor(_one_caption_embedding(embeddings, arch))

        result = VerificationResult()
        result.add_check("prompt_embeds", batch.prompt_embeds, valid_caption)
        result.add_check("negative_prompt_embeds", batch.negative_prompt_embeds, valid_caption)
        return result

    @torch.inference_mode()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        if batch.prompt_embeds and batch.negative_prompt_embeds:
            return batch
        arch = cast(PJiTPipelineConfig, fastvideo_args.pipeline_config).dit_config.arch_config
        device = get_local_torch_device()
        param = next(self.text_encoder.parameters(), None)
        move = param is not None and not isinstance(param, DTensor) and param.device.type != device.type
        try:
            if move:
                self.text_encoder.to(device)
            encode = PJiTTextConditioner(self.text_encoder,
                                         self.tokenizer,
                                         arch.text_layers,
                                         batch.max_sequence_length or arch.text_len,
                                         device=device)
            # Linum runs Qwen twice with no batch padding, including the empty negative caption.
            with set_forward_context(current_timestep=0, attn_metadata=None):
                if not batch.prompt_embeds:
                    batch.prompt_embeds = encode([_one_caption(batch.prompt)])
                if not batch.negative_prompt_embeds:
                    batch.negative_prompt_embeds = encode([_one_caption(batch.negative_prompt or "")])
        finally:
            if move and fastvideo_args.text_encoder_cpu_offload:
                self.text_encoder.to("cpu")
        return batch


def _pad_captions(embeddings: tuple[torch.Tensor, torch.Tensor], length: int, num_images: int,
                  device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    # A caller can supply CPU embeddings alongside a caption just encoded on-device.
    rows = []
    lengths = []
    for embedding in embeddings:
        padded = F.pad(embedding.to(device=device, dtype=torch.bfloat16), (0, 0, 0, length - embedding.shape[0]))
        rows.append(padded.expand(num_images, -1, -1))
        lengths.extend([embedding.shape[0]] * num_images)
    return torch.cat(rows), torch.tensor(lengths, dtype=torch.int32, device=device)


def _apg_step(state: torch.Tensor, rounded: torch.Tensor, clean_cond: torch.Tensor, clean_uncond: torch.Tensor,
              t: torch.Tensor, t_next: torch.Tensor, previous_momentum: torch.Tensor, guidance: float,
              config: PJiTPipelineConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """APG acts on velocities of the rounded model input; Euler updates the fp32 state."""
    cond = (rounded - clean_cond.float()) / t
    uncond = (rounded - clean_uncond.float()) / t
    momentum = (cond - uncond) + config.apg_momentum * previous_momentum.bfloat16().float()
    diff = momentum
    if config.apg_rescale > 0:
        norm = diff.norm(p=2, dim=(1, 3, 4), keepdim=True)
        diff = diff * torch.minimum(torch.ones_like(norm), config.apg_rescale / norm)

    # The reference projects in fp64 across the full image. Metal lacks fp64 tensors.
    projection_device = torch.device("cpu") if state.device.type == "mps" else state.device
    direction = F.normalize(cond.to(projection_device).double(), dim=(1, 2, 3, 4))
    diff64 = diff.to(projection_device).double()
    parallel = (diff64 * direction).sum(dim=(1, 2, 3, 4), keepdim=True) * direction
    orthogonal = (diff64 - parallel).float().to(state.device)
    guided = cond + guidance * (orthogonal + config.apg_eta * parallel.float().to(state.device))
    clean = rounded - t * guided
    return state + (t_next - t) * ((state - clean) / t), momentum


def _pixel_noise(shape: tuple[int, ...], seed: int, device: torch.device) -> torch.Tensor:
    """Draw one image's initial noise with Linum's 32-bit seed convention."""
    rng_device = torch.device("cpu") if device.type == "mps" else device
    generator = torch.Generator(device=rng_device).manual_seed(seed % (1 << 32))
    return torch.randn(shape, generator=generator, dtype=torch.float32, device=rng_device).to(device)


def _initial_pixel_state(batch: ForwardBatch, config: PJiTPipelineConfig, device: torch.device) -> torch.Tensor:
    """Prepare the FP32 pixel state at t=1, drawing noise for each image if needed."""
    if not isinstance(batch.height, int) or not isinstance(batch.width, int):
        raise ValueError("P-JiT requires a height and width.")
    num_images = batch.num_videos_per_prompt
    shape = (num_images, 3, 1, batch.height, batch.width)
    if batch.latents is not None:
        # A supplied x(t=1) already includes noise_scale.
        if not isinstance(batch.latents, torch.Tensor) or batch.latents.shape != shape:
            raise ValueError(f"P-JiT initial latents must be a floating-point tensor of shape {shape}.")
        if not batch.latents.is_floating_point():
            raise ValueError("P-JiT initial latents must be floating-point pixel values.")
        return batch.latents.to(device=device, dtype=torch.float32)

    if batch.seeds is None:
        if batch.seed is None:
            raise ValueError("P-JiT requires a seed to draw initial noise.")
        batch.seeds = [batch.seed + index for index in range(num_images)]
    if len(batch.seeds) != num_images:
        raise ValueError("P-JiT requires one seed per image.")
    return config.noise_scale * torch.stack([_pixel_noise(shape[1:], seed, device) for seed in batch.seeds])


def _pixels(state: torch.Tensor) -> torch.Tensor:
    return ((state.clamp(-1, 1) + 1) / 2 * 255).round().to(torch.uint8)


class PJiTDenoisingStage(PipelineStage):
    performance_component_metric = "dit_time_s"

    def __init__(self, transformer) -> None:
        self.transformer = transformer

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("prompt_embeds", batch.prompt_embeds, V.list_not_empty)
        result.add_check("negative_prompt_embeds", batch.negative_prompt_embeds, V.list_not_empty)
        return result

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        shape = (batch.num_videos_per_prompt, 3, 1, batch.height, batch.width)

        def rgb_pixels(value: torch.Tensor | None) -> bool:
            return isinstance(value, torch.Tensor) and value.shape == shape and value.dtype == torch.uint8

        return VerificationResult().add_check("output", batch.output, rgb_pixels)

    @torch.inference_mode()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        config = cast(PJiTPipelineConfig, fastvideo_args.pipeline_config)
        device = get_local_torch_device()
        arch = config.dit_config.arch_config
        caption = _one_caption_embedding(batch.prompt_embeds, arch)
        negative_caption = _one_caption_embedding(batch.negative_prompt_embeds or [], arch)
        num_images = batch.num_videos_per_prompt
        text, lengths = _pad_captions((caption, negative_caption), arch.text_len, num_images, device)
        state = _initial_pixel_state(batch, config, device)
        momentum = torch.zeros_like(state)
        times = torch.linspace(1., 0., batch.num_inference_steps + 1, device=device, dtype=torch.float32)
        model_times = (times[:-1] * 1000).long()
        trajectory = []
        decoded = []
        offload = fastvideo_args.dit_cpu_offload and not is_lazy_module(self.transformer)
        try:
            if offload:
                pinned_offload.load(self.transformer, device, pin=fastvideo_args.pin_cpu_memory)
            for i in range(batch.num_inference_steps):
                if getattr(self, "interrupt", False):
                    raise InterruptedError("P-JiT generation interrupted")
                rounded = state.bfloat16().float()
                # Both predictions share a forward, conditional first, even at guidance scale one.
                with (
                        set_forward_context(current_timestep=i, attn_metadata=None, forward_batch=batch),
                        torch.autocast(device_type=device.type, dtype=torch.bfloat16),
                ):
                    cond, uncond = self.transformer(x_t=torch.cat((rounded, rounded)),
                                                    t=model_times[i].expand(2 * num_images),
                                                    text=text,
                                                    text_lens=lengths).chunk(2)
                state, momentum = _apg_step(state, rounded, cond, uncond, times[i], times[i + 1], momentum,
                                            batch.guidance_scale, config)
                if batch.return_trajectory_latents:
                    trajectory.append(state.cpu())
                if batch.return_trajectory_decoded:
                    decoded.append(_pixels(state).cpu().float().div_(255))
        finally:
            if offload:
                pinned_offload.unload(self.transformer)
        if trajectory:
            batch.trajectory_latents = torch.stack(trajectory, dim=1)
            batch.trajectory_timesteps = model_times.cpu()
        if decoded:
            batch.trajectory_decoded = decoded
        batch.output = _pixels(state)
        return batch
