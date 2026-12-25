# SPDX-License-Identifier: Apache-2.0
"""HYWorld bi_rollout denoising: chunk-based generation with camera-aware context frame selection."""

import torch

from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.forward_context import set_forward_context
from fastvideo.logger import init_logger
from fastvideo.models.loader.component_loader import TransformerLoader
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.denoising import DenoisingStage
from fastvideo.pipelines.stages.validators import StageValidators as V
from fastvideo.pipelines.stages.validators import VerificationResult
from fastvideo.utils import dict_to_3d_list
from fastvideo.models.dits.hyworld.retrieval_context import (generate_points_in_sphere, select_aligned_memory_frames)
from fastvideo.models.dits.hyworld.pose import pose_to_input, compute_latent_num

logger = init_logger(__name__)


def _batch_field(batch: ForwardBatch, name: str, default=None):
    return getattr(batch, name, None) or batch.extra.get(name, default)


class HYWorldDenoisingStage(DenoisingStage):
    """
    Denoising stage for HYWorld-style chunk-based video generation.

    Every chunk after the first is denoised together with earlier frames, chosen by camera view alignment, which sit at
    their own fixed timestep. ``batch`` (or ``batch.extra``) must carry a ``pose`` string or all of ``viewmats``
    (B, T, 4, 4), ``Ks`` (B, T, 3, 3) and ``action`` (B, T).
    """

    def __init__(self, transformer, scheduler, pipeline=None, transformer_2=None, vae=None) -> None:
        super().__init__(transformer, scheduler, pipeline, transformer_2, vae)

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        pipeline = self.pipeline() if self.pipeline else None
        if not fastvideo_args.model_loaded["transformer"]:
            self.transformer = TransformerLoader().load(fastvideo_args.model_paths["transformer"], fastvideo_args)
            if pipeline:
                pipeline.add_module("transformer", self.transformer)
            fastvideo_args.model_loaded["transformer"] = True

        viewmats = _batch_field(batch, "viewmats")
        Ks = _batch_field(batch, "Ks")
        action = _batch_field(batch, "action")
        chunk_latent_frames = _batch_field(batch, "chunk_latent_frames", 16)  # 16 for bidirectional model
        stabilization_level = 15
        points_local = _batch_field(batch, "points_local")

        # If viewmats/Ks/action not provided, convert from pose string
        if viewmats is None or Ks is None or action is None:
            pose = _batch_field(batch, "pose")
            if pose is None:
                raise ValueError("Either pose string or (viewmats, Ks, action) must be provided. "
                                 "Provide pose in batch.pose or batch.extra['pose'], or "
                                 "viewmats/Ks/action in batch.extra.")

            num_frames = batch.num_frames[0] if isinstance(batch.num_frames, list) else batch.num_frames
            latent_num = compute_latent_num(num_frames)
            viewmats, Ks, action = (x.unsqueeze(0) for x in pose_to_input(pose, latent_num))
            logger.info("Converted pose '%s' to viewmats, Ks, and action for %d latent frames", pose, latent_num)

        extra_step_kwargs = self.prepare_extra_func_kwargs(self.scheduler.step, {
            "generator": batch.generator,
            "eta": batch.eta,
        })

        target_dtype = torch.bfloat16
        autocast_enabled = not fastvideo_args.disable_autocast

        timesteps = batch.timesteps
        if timesteps is None:
            raise ValueError("Timesteps must be provided")
        num_inference_steps = batch.num_inference_steps
        num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order

        image_embeds = batch.image_embeds
        if len(image_embeds) > 0:
            assert not torch.isnan(image_embeds[0]).any(), "image_embeds contains nan"
            image_embeds = [image_embed.to(target_dtype) for image_embed in image_embeds]

        image_kwargs = self.prepare_extra_func_kwargs(
            self.transformer.forward,
            {
                "encoder_hidden_states_image": image_embeds,
                "mask_strategy": dict_to_3d_list(None, t_max=50, l_max=60, h_max=24),
            },
        )

        latents = batch.latents
        prompt_embeds = batch.prompt_embeds
        assert not torch.isnan(prompt_embeds[0]).any(), "prompt_embeds contains nan"
        if batch.do_classifier_free_guidance:
            neg_prompt_embeds = batch.negative_prompt_embeds
            assert neg_prompt_embeds is not None
            assert not torch.isnan(neg_prompt_embeds[0]).any(), "neg_prompt_embeds contains nan"
        assert latents.shape[0] == 1, "only support batch size 1"
        device = get_local_torch_device()

        if points_local is None:
            points_local = generate_points_in_sphere(50000, 8.0)
        points_local = points_local.to(device)

        # Prepared by HYWorldImageEncodingStage: [1, 33, T, H, W] with first frame encoded, rest zeros
        cond_latents = batch.image_latent

        trajectory_timesteps: list[torch.Tensor] = []
        trajectory_latents: list[torch.Tensor] = []

        for chunk_i in range(latents.shape[2] // chunk_latent_frames):
            start_idx = chunk_i * chunk_latent_frames
            end_idx = start_idx + chunk_latent_frames
            context_ids: list[int] = []
            if chunk_i > 0:
                # Select context frames based on camera alignment, 4 frames of this chunk at a time
                selected: set[int] = set()
                for chunk_start_idx in range(start_idx, end_idx, 4):
                    selected.update(
                        select_aligned_memory_frames(
                            viewmats[0].cpu().detach().numpy(),
                            chunk_start_idx,
                            memory_frames=20,
                            temporal_context_size=12,
                            pred_latent_size=4,
                            points_local=points_local,
                            device=device,
                        ))
                context_ids = sorted(selected.difference(range(start_idx, end_idx)))
                context_latents = latents[:, :, context_ids]

            # The first chunk has no context frames, so these are just the chunk's own frames there.
            viewmats_input, Ks_input, action_input = (torch.cat([x[:, context_ids], x[:, start_idx:end_idx]],
                                                                dim=1).to(device) for x in (viewmats, Ks, action))
            action_input = action_input.reshape(-1)

            self.scheduler.set_timesteps(num_inference_steps, device=device)

            with self.progress_bar(total=num_inference_steps) as progress_bar:
                for i, t in enumerate(timesteps):
                    if getattr(self, "interrupt", False):
                        break

                    timestep_input = torch.full((chunk_latent_frames, ), t.item(), device=device, dtype=timesteps.dtype)
                    latent_model_input = latents[:, :, start_idx:end_idx]
                    if chunk_i > 0:
                        # Context frames use a different timestep than current frames
                        t_ctx = torch.full((len(context_ids), ),
                                           stabilization_level - 1,
                                           device=device,
                                           dtype=timesteps.dtype)
                        timestep_input = torch.cat([t_ctx, timestep_input], dim=0)
                        latent_model_input = torch.cat([context_latents, latent_model_input], dim=2)

                    cond_latents_input = cond_latents[:, :, :latent_model_input.shape[2]]
                    latents_concat = torch.concat([latent_model_input, cond_latents_input], dim=1)
                    latents_concat = self.scheduler.scale_model_input(latents_concat, t)

                    with torch.autocast(device_type="cuda", dtype=target_dtype, enabled=autocast_enabled):
                        transformer_kwargs = {
                            **image_kwargs,
                            "timestep": timestep_input,
                            "timestep_txt": t.unsqueeze(0),
                            "viewmats": viewmats_input.to(target_dtype),
                            "Ks": Ks_input.to(target_dtype),
                            "action": action_input.to(target_dtype),
                        }

                        batch.is_cfg_negative = False
                        with set_forward_context(current_timestep=i, attn_metadata=None, forward_batch=batch):
                            noise_pred = self.transformer(latents_concat,
                                                          prompt_embeds,
                                                          encoder_attention_mask=batch.prompt_attention_mask,
                                                          **transformer_kwargs)

                        if batch.do_classifier_free_guidance:
                            batch.is_cfg_negative = True
                            with set_forward_context(current_timestep=i, attn_metadata=None, forward_batch=batch):
                                noise_pred_uncond = self.transformer(
                                    latents_concat,
                                    neg_prompt_embeds,
                                    encoder_attention_mask=batch.negative_attention_mask,
                                    **transformer_kwargs)

                            noise_pred_text = noise_pred
                            noise_pred = noise_pred_uncond + batch.guidance_scale * (noise_pred_text -
                                                                                     noise_pred_uncond)
                            if batch.guidance_rescale > 0.0:
                                noise_pred = self.rescale_noise_cfg(noise_pred,
                                                                    noise_pred_text,
                                                                    guidance_rescale=batch.guidance_rescale)

                    latent_model_input = self.scheduler.step(noise_pred,
                                                             t,
                                                             latent_model_input,
                                                             **extra_step_kwargs,
                                                             return_dict=False)[0]

                    # Update only the current chunk's latents
                    latents[:, :, start_idx:end_idx] = latent_model_input[:, :, -chunk_latent_frames:]

                    if batch.return_trajectory_latents:
                        trajectory_timesteps.append(t)
                        trajectory_latents.append(latents.clone())

                    if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and
                                                   (i + 1) % self.scheduler.order == 0 and progress_bar is not None):
                        progress_bar.update()

        if trajectory_latents:
            batch.trajectory_timesteps = torch.stack(trajectory_timesteps, dim=0).cpu()
            batch.trajectory_latents = torch.stack(trajectory_latents, dim=1).cpu()

        batch.latents = latents
        return batch

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("timesteps", batch.timesteps, [V.is_tensor, V.min_dims(1)])
        result.add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])
        result.add_check("prompt_embeds", batch.prompt_embeds, V.list_not_empty)

        pose, *camera_inputs = [_batch_field(batch, name) for name in ("pose", "viewmats", "Ks", "action")]
        if pose is None and any(value is None for value in camera_inputs):
            result.add_failure(
                "pose_or_camera_inputs",
                "Either pose string OR (viewmats, Ks, action) must be provided. "
                "Provide pose in batch.pose or batch.extra['pose'], or "
                "viewmats/Ks/action in batch.extra.",
            )

        result.add_check("num_inference_steps", batch.num_inference_steps, V.positive_int)
        result.add_check("guidance_scale", batch.guidance_scale, V.positive_float)
        if batch.do_classifier_free_guidance:
            result.add_check("negative_prompt_embeds", batch.negative_prompt_embeds, V.list_not_empty)
        return result

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])
        return result
