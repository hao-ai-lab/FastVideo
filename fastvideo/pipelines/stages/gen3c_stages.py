# SPDX-License-Identifier: Apache-2.0
from typing import Any

import torch
from diffusers.utils.torch_utils import randn_tensor

from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.forward_context import set_forward_context
from fastvideo.logger import init_logger
from fastvideo.models.loader.component_loader import TransformerLoader
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.base import PipelineStage
from fastvideo.pipelines.stages.denoising import DenoisingStage
from fastvideo.pipelines.stages.latent_preparation import LatentPreparationStage

logger = init_logger(__name__)


def _module_dtype(module: Any) -> torch.dtype:
    return next((module.module if hasattr(module, 'module') else module).parameters()).dtype


class Gen3CCFGPolicyStage(PipelineStage):
    """
    Explicitly control when GEN3C runs a conditional/unconditional pair (CFG).

    Policies:
    - legacy: enable CFG only when guidance_scale > 1.0 (current FastVideo behavior)
    - official_uncond_at_unity: also run CFG at guidance_scale == 1.0
    """

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        pipeline_config = fastvideo_args.pipeline_config
        policy = getattr(pipeline_config, "cfg_behavior", "legacy")

        if policy == "legacy":
            batch.do_classifier_free_guidance = batch.guidance_scale > 1.0
            return batch

        if policy == "official_uncond_at_unity":
            batch.do_classifier_free_guidance = batch.guidance_scale >= 1.0
            has_negative_embeds = batch.negative_prompt_embeds is not None and len(batch.negative_prompt_embeds) > 0
            if batch.do_classifier_free_guidance and batch.negative_prompt is None and not has_negative_embeds:
                batch.negative_prompt = getattr(pipeline_config, "default_negative_prompt", "")
            return batch

        raise ValueError(f"Unsupported GEN3C cfg_behavior: {policy}")


class Gen3CConditioningStage(PipelineStage):
    """
    3D cache conditioning stage for GEN3C.

    Predicts the input image's depth via MoGe, builds a 3D point cloud cache from it, and renders the cache at each
    camera pose of the requested trajectory. The rendered warps are stored on the batch for the latent prep stage.
    """

    def __init__(self, vae=None) -> None:
        super().__init__()
        self._moge_model: Any | None = None
        self._vae = vae

    def _get_moge_model(self, device: torch.device, model_name: str) -> Any:
        """Lazy-load MoGe model on first use and ensure it is on target device."""
        if self._moge_model is None:
            from fastvideo.pipelines.basic.gen3c.depth_estimation import load_moge_model
            self._moge_model = load_moge_model(model_name, device)
        else:
            first_param = next(self._moge_model.parameters(), None)
            if first_param is not None and first_param.device != device:
                self._moge_model = self._moge_model.to(device)
        return self._moge_model

    def _offload_moge(self) -> None:
        """Move MoGe to CPU to free GPU memory before denoising."""
        if self._moge_model is not None and torch.cuda.is_available():
            self._moge_model = self._moge_model.cpu()
            torch.cuda.empty_cache()
            logger.info("MoGe model offloaded to CPU")

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        config = fastvideo_args.pipeline_config
        device = get_local_torch_device()
        batch_extra = getattr(batch, "extra", {}) or {}

        image_path = getattr(batch, 'image_path', None) or batch_extra.get("image_path")
        if image_path is None:
            logger.info("No image_path provided - skipping 3D cache conditioning "
                        "(will use zero conditioning)")
            return batch

        logger.info("Running 3D cache conditioning with image: %s", image_path)

        def requested(name: str, default: Any) -> Any:
            return (getattr(batch, name, None) or batch_extra.get(name) or getattr(config, f'default_{name}', default))

        height = getattr(batch, 'height', None) or getattr(config, 'video_resolution', (720, 1280))[0]
        width = getattr(batch, 'width', None) or getattr(config, 'video_resolution', (720, 1280))[1]
        num_frames = getattr(batch, 'num_frames', None) or getattr(config, 'num_frames', 121)
        trajectory_type = requested('trajectory_type', 'left')
        movement_distance = requested('movement_distance', 0.3)
        camera_rotation = requested('camera_rotation', 'center_facing')
        frame_buffer_max = getattr(config, 'frame_buffer_max', 2)

        from fastvideo.pipelines.basic.gen3c.cache_3d import Cache3DBuffer
        from fastvideo.pipelines.basic.gen3c.camera_utils import generate_camera_trajectory
        from fastvideo.pipelines.basic.gen3c.depth_estimation import predict_depth_from_path

        moge_model = self._get_moge_model(device, getattr(config, 'moge_model_name', 'Ruicheng/moge-vitl'))
        image_b1chw, depth_b11hw, _, w2c_b144, intrinsics_b133 = predict_depth_from_path(
            image_path, height, width, device, moge_model)
        logger.info("Depth prediction complete. Depth range: [%.3f, %.3f]",
                    depth_b11hw.min().item(),
                    depth_b11hw.max().item())

        seed = getattr(batch, 'seed', None)
        cache = Cache3DBuffer(
            frame_buffer_max=frame_buffer_max,
            generator=torch.Generator(device=device).manual_seed(42 if seed is None else seed),
            noise_aug_strength=getattr(config, 'noise_aug_strength', 0.0),
            input_image=image_b1chw[:, 0].clone(),
            input_depth=depth_b11hw[:, 0],
            input_w2c=w2c_b144[:, 0],
            input_intrinsics=intrinsics_b133[:, 0],
            filter_points_threshold=getattr(config, 'filter_points_threshold', 0.05),
        )
        logger.info("3D cache initialized with %d frame buffer(s)", frame_buffer_max)

        generated_w2cs, generated_intrinsics = generate_camera_trajectory(
            trajectory_type=trajectory_type,
            initial_w2c=w2c_b144[0, 0],
            initial_intrinsics=intrinsics_b133[0, 0],
            num_frames=num_frames,
            movement_distance=movement_distance,
            camera_rotation=camera_rotation,
            center_depth=1.0,
            device=device.type if isinstance(device, torch.device) else device,
        )
        logger.info("Camera trajectory generated: type=%s, frames=%d, distance=%.3f", trajectory_type, num_frames,
                    movement_distance)

        warp_images, warp_masks = cache.render_cache(generated_w2cs[:, :num_frames],
                                                     generated_intrinsics[:, :num_frames])
        logger.info("Cache rendered. Warped images shape: %s, non-zero mask ratio: %.3f", list(warp_images.shape),
                    (warp_masks > 0).float().mean().item())

        batch.rendered_warp_images = warp_images.to(device)
        batch.rendered_warp_masks = warp_masks.to(device)
        batch.input_image_conditioning = image_b1chw[:, 0].unsqueeze(2).contiguous().to(device)
        batch.cache_3d = cache

        if getattr(config, "offload_moge_after_depth", True):
            self._offload_moge()

        return batch


class Gen3CLatentPreparationStage(LatentPreparationStage):
    """
    Latent preparation stage for GEN3C.

    VAE-encodes the warped frames rendered by Gen3CConditioningStage into real conditioning, or falls back to zeros.
    """

    def __init__(self, scheduler, transformer, vae) -> None:
        super().__init__(scheduler, transformer)
        self.vae = vae

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        config = fastvideo_args.pipeline_config
        device = get_local_torch_device()

        if isinstance(batch.prompt, list):
            batch_size = len(batch.prompt)
        elif batch.prompt is not None:
            batch_size = 1
        else:
            batch_size = batch.prompt_embeds[0].shape[0]
        batch_size *= batch.num_videos_per_prompt

        num_channels_latents = getattr(self.transformer, 'num_channels_latents', 16)

        fallback_num_frames = getattr(config, 'num_frames', 121)
        if not isinstance(fallback_num_frames, int):
            fallback_num_frames = 121
        num_frames = getattr(batch, 'num_frames', None)
        if isinstance(num_frames, list):
            num_frames = int(num_frames[0]) if len(num_frames) > 0 else fallback_num_frames
        elif not isinstance(num_frames, int):
            num_frames = fallback_num_frames

        vae_arch = config.vae_config.arch_config
        if hasattr(self.vae, "get_latent_num_frames"):
            latent_frames = int(self.vae.get_latent_num_frames(num_frames))
        else:
            latent_frames = int((num_frames - 1) // getattr(vae_arch, "temporal_compression_ratio", 4) + 1)
        height = getattr(batch, 'height', 720)
        width = getattr(batch, 'width', 1280)
        spatial_ratio = getattr(vae_arch, "spatial_compression_ratio", 8)
        latent_height = height // spatial_ratio
        latent_width = width // spatial_ratio

        generator = getattr(batch, "generator", None)
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(f"Expected {batch_size} generators, got {len(generator)}.")

        def zeros(channels: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            return torch.zeros(batch_size,
                               channels,
                               latent_frames,
                               latent_height,
                               latent_width,
                               device=device,
                               dtype=dtype)

        latents = randn_tensor((batch_size, num_channels_latents, latent_frames, latent_height, latent_width),
                               generator=generator,
                               device=device,
                               dtype=torch.float32)
        if hasattr(self.scheduler, 'init_noise_sigma'):
            latents = latents * self.scheduler.init_noise_sigma

        batch.latents = latents
        batch.batch_size = batch_size
        batch.height = height
        batch.width = width
        batch.latent_height = latent_height
        batch.latent_width = latent_width
        batch.latent_frames = latent_frames
        batch.raw_latent_shape = latents.shape

        frame_buffer_max = getattr(config, 'frame_buffer_max', 2)
        warp_images = getattr(batch, 'rendered_warp_images', None)
        warp_masks = getattr(batch, 'rendered_warp_masks', None)

        if warp_images is not None and warp_masks is not None:
            logger.info("Encoding rendered warped frames through VAE (%d buffers)...", warp_images.shape[2])

            self.vae = self.vae.to(device)
            vae_dtype = _module_dtype(self.vae)

            pose = self.encode_warped_frames(warp_images, warp_masks, self.vae, frame_buffer_max, vae_dtype)
            batch.condition_video_pose = pose.to(device)
            logger.info("condition_video_pose encoded. Shape: %s, non-zero: %.4f",
                        list(batch.condition_video_pose.shape), (batch.condition_video_pose != 0).float().mean().item())

            source_image = getattr(batch, "input_image_conditioning", None)
            if source_image is None:
                source_image = warp_images[:, 0, 0].unsqueeze(2)
            first_latent = self._retrieve_latents(self.vae.encode(source_image.to(device=device, dtype=vae_dtype)))
            conditioning_latents = zeros(num_channels_latents, first_latent.dtype)
            conditioning_latents[:, :, :first_latent.shape[2], :, :] = first_latent
            batch.conditioning_latents = conditioning_latents

            if fastvideo_args.vae_cpu_offload:
                self.vae.to("cpu")

            batch.condition_video_input_mask = zeros(1)
            batch.condition_video_input_mask[:, :, 0, :, :] = 1.0
        else:
            logger.info("No rendered warps available - using zero conditioning")
            # 32 channels per buffer: 16 for the warped image, 16 for its mask
            batch.condition_video_pose = zeros(frame_buffer_max * 32)
            batch.condition_video_input_mask = zeros(1)
            batch.conditioning_latents = None

        batch.condition_video_augment_sigma = torch.zeros(batch_size, device=device, dtype=torch.float32)
        batch.cond_indicator = zeros(1)
        batch.cond_indicator[:, :, 0, :, :] = 1.0
        batch.cond_mask = batch.cond_indicator.clone()

        use_cfg = batch.do_classifier_free_guidance
        batch.uncond_indicator = batch.cond_indicator.clone() if use_cfg else None
        batch.uncond_mask = batch.cond_mask.clone() if use_cfg else None
        return batch

    @staticmethod
    def _retrieve_latents(encoder_output: Any) -> torch.Tensor:
        if hasattr(encoder_output, "latent_dist"):
            latent_dist = encoder_output.latent_dist
            if hasattr(latent_dist, "mode"):
                return latent_dist.mode()
            if hasattr(latent_dist, "mean"):
                return latent_dist.mean
            return latent_dist.sample()
        if hasattr(encoder_output, "mode"):
            return encoder_output.mode()
        if hasattr(encoder_output, "latents"):
            return encoder_output.latents
        if hasattr(encoder_output, "sample"):
            return encoder_output.sample()
        if isinstance(encoder_output, torch.Tensor):
            return encoder_output
        raise AttributeError(f"Unsupported VAE encoder output type: {type(encoder_output)}")

    def encode_warped_frames(
        self,
        condition_state: torch.Tensor,
        condition_state_mask: torch.Tensor,
        vae: Any,
        frame_buffer_max: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        Encode rendered 3D cache buffers through VAE.

        Args:
            condition_state: (B, T, N, 3, H, W) rendered RGB images in [-1, 1].
            condition_state_mask: (B, T, N, 1, H, W) rendered masks in [0, 1].
            vae: VAE encoder.
            frame_buffer_max: Maximum number of buffers.
            dtype: Target dtype.

        Returns:
            latent_condition: (B, buffer_channels, T_latent, H_latent, W_latent)
        """
        assert condition_state.dim() == 6

        condition_state_mask = (condition_state_mask * 2 - 1).repeat(1, 1, 1, 3, 1, 1)

        latent_condition: list[torch.Tensor] = []
        num_buffers = condition_state.shape[2]
        for i in range(num_buffers):
            batched_input = torch.cat(
                [state[:, :, i].permute(0, 2, 1, 3, 4).to(dtype) for state in (condition_state, condition_state_mask)])
            batched_latent = self._retrieve_latents(vae.encode(batched_input)).contiguous()
            latent_condition.extend(batched_latent.chunk(2, dim=0))

        # Missing buffers are zeros: one image and one mask latent each.
        for _ in range(frame_buffer_max - num_buffers):
            latent_condition.extend([torch.zeros_like(latent) for latent in latent_condition[-2:]])

        return torch.cat(latent_condition, dim=1)


class Gen3CDenoisingStage(DenoisingStage):
    """
    Denoising stage for GEN3C models.

    This stage extends the base denoising stage with support for:
    - condition_video_input_mask: Binary mask indicating conditioning frames
    - condition_video_pose: VAE-encoded 3D cache buffers
    - condition_video_augment_sigma: Noise augmentation sigma
    """

    def __init__(self, transformer, scheduler, pipeline=None) -> None:
        super().__init__(transformer, scheduler, pipeline)

    def _has_edm_preconditioning(self) -> bool:
        return hasattr(self.scheduler, "precondition_inputs")

    def _precondition_inputs(self, sample: torch.Tensor, sigma: float | torch.Tensor) -> torch.Tensor:
        return self.scheduler.precondition_inputs(sample, sigma) if self._has_edm_preconditioning() else sample

    @staticmethod
    def _reverse_precondition_input(xt: torch.Tensor, sigma: torch.Tensor, sigma_data: float) -> torch.Tensor:
        c_in = 1.0 / torch.sqrt(sigma**2 + sigma_data**2)
        return xt / c_in

    @staticmethod
    def _reverse_precondition_output(latent: torch.Tensor, xt: torch.Tensor, sigma: torch.Tensor,
                                     sigma_data: float) -> torch.Tensor:
        c_skip = sigma_data**2 / (sigma**2 + sigma_data**2)
        c_out = sigma * sigma_data / torch.sqrt(sigma**2 + sigma_data**2)
        return (latent - c_skip * xt) / c_out

    def _augment_noise_with_latent(
        self,
        xt: torch.Tensor,
        sigma: torch.Tensor,
        latent: torch.Tensor,
        indicator: torch.Tensor,
        condition_augment_sigma: float,
        sigma_data: float,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if float(condition_augment_sigma) >= float(sigma.item()):
            indicator = torch.zeros_like(indicator)

        try:
            noise = torch.randn_like(latent, generator=generator)
        except TypeError:
            noise = torch.randn_like(latent)

        augment_sigma = torch.tensor([condition_augment_sigma], device=latent.device, dtype=latent.dtype)
        augment_latent = self._precondition_inputs(latent + noise * augment_sigma, condition_augment_sigma)
        if self._has_edm_preconditioning():
            augment_latent = self._reverse_precondition_input(augment_latent, sigma=sigma, sigma_data=sigma_data)
        return indicator * augment_latent + (1 - indicator) * xt, latent, indicator

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        pipeline = self.pipeline() if self.pipeline else None
        if not fastvideo_args.model_loaded["transformer"]:
            self.transformer = TransformerLoader().load(fastvideo_args.model_paths["transformer"], fastvideo_args)
            if pipeline:
                pipeline.add_module("transformer", self.transformer)
            fastvideo_args.model_loaded["transformer"] = True

        extra_step_kwargs = self.prepare_extra_func_kwargs(self.scheduler.step, {
            "generator": batch.generator,
            "eta": batch.eta
        })

        target_dtype = transformer_dtype = _module_dtype(self.transformer)
        autocast_enabled = (target_dtype != torch.float32) and not fastvideo_args.disable_autocast

        latents = batch.latents
        num_inference_steps = batch.num_inference_steps
        guidance_scale = batch.guidance_scale
        config = fastvideo_args.pipeline_config
        fps = getattr(config, 'fps', 24)
        sigma_data = float(getattr(config, "sigma_data", 0.5))
        condition_augment_sigma = float(getattr(config, "sigma_conditional", 0.001))

        self.scheduler.set_timesteps(num_inference_steps, device=latents.device)
        timesteps = self.scheduler.timesteps

        condition_video_input_mask = getattr(batch, 'condition_video_input_mask', None)
        condition_video_pose = getattr(batch, 'condition_video_pose', None)
        condition_video_augment_sigma = getattr(batch, 'condition_video_augment_sigma', None)
        conditioning_latents = getattr(batch, 'conditioning_latents', None)
        cond_indicator = getattr(batch, "cond_indicator", None)
        unconditioning_latents = conditioning_latents
        uncond_indicator = getattr(batch, "uncond_indicator", None)

        def predict(step: int, prompt_embeds: torch.Tensor, pose: torch.Tensor | None, **inputs) -> torch.Tensor:
            with set_forward_context(current_timestep=step, attn_metadata=None, forward_batch=batch):
                noise_pred = self.transformer(
                    encoder_hidden_states=prompt_embeds.to(target_dtype),
                    fps=fps,
                    condition_video_input_mask=condition_video_input_mask.to(target_dtype)
                    if condition_video_input_mask is not None else None,
                    condition_video_pose=pose.to(target_dtype) if pose is not None else None,
                    condition_video_augment_sigma=condition_video_augment_sigma,
                    **inputs,
                )
            return noise_pred[0] if isinstance(noise_pred, tuple) else noise_pred

        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                if hasattr(self, 'interrupt') and self.interrupt:
                    continue

                self.scheduler._init_step_index(t)
                sigma = self.scheduler.sigmas[self.scheduler.step_index].to(device=latents.device, dtype=latents.dtype)

                model_input = latents
                latent_for_replace = conditioning_latents
                indicator_for_replace = cond_indicator
                if conditioning_latents is not None and cond_indicator is not None:
                    model_input, latent_for_replace, indicator_for_replace = self._augment_noise_with_latent(
                        latents,
                        sigma=sigma,
                        latent=conditioning_latents,
                        indicator=cond_indicator,
                        condition_augment_sigma=condition_augment_sigma,
                        sigma_data=sigma_data,
                        generator=batch.generator,
                    )

                timestep = t.flatten().expand(latents.size(0))
                padding_mask = torch.zeros(batch.batch_size,
                                           1,
                                           batch.height,
                                           batch.width,
                                           device=model_input.device,
                                           dtype=target_dtype)

                with torch.autocast(device_type="cuda", dtype=target_dtype, enabled=autocast_enabled):
                    model_input_scaled = self.scheduler.scale_model_input(model_input, timestep=t).to(target_dtype)
                    inputs = {
                        "hidden_states": model_input_scaled,
                        "timestep": timestep.to(target_dtype),
                        "padding_mask": padding_mask,
                    }
                    noise_pred = predict(i, batch.prompt_embeds[0], condition_video_pose, **inputs)
                    pred = cond_pred = noise_pred.float()
                    if batch.do_classifier_free_guidance and batch.negative_prompt_embeds is not None:
                        uncond_pose = torch.zeros_like(
                            condition_video_pose) if condition_video_pose is not None else None
                        uncond_noise_pred = predict(i, batch.negative_prompt_embeds[0], uncond_pose, **inputs)
                        uncond_pred = uncond_noise_pred.float()
                        # GEN3C guidance starts from the conditional prediction, not the unconditional one.
                        pred = cond_pred + guidance_scale * (cond_pred - uncond_pred)

                model_output = pred
                if latent_for_replace is not None and indicator_for_replace is not None:
                    latent_unscaled = latent_for_replace
                    if self._has_edm_preconditioning():
                        latent_unscaled = self._reverse_precondition_output(latent_for_replace,
                                                                            xt=model_input,
                                                                            sigma=sigma,
                                                                            sigma_data=sigma_data)
                    model_output = indicator_for_replace * latent_unscaled + (1 - indicator_for_replace) * model_output

                latents = self.scheduler.step(model_output, t, model_input, **extra_step_kwargs, return_dict=False)[0]

                if hasattr(self, "callback_on_step_end") and self.callback_on_step_end is not None:
                    # The callback asks for this method's locals by name, so renaming one breaks callers.
                    callback_kwargs = {}
                    for k in self.callback_on_step_end_tensor_inputs:
                        callback_kwargs[k] = locals()[k]
                    callback_outputs = self.callback_on_step_end(self, i, t, callback_kwargs)
                    latents = callback_outputs.pop("latents", latents)

                progress_bar.update()

        batch.latents = latents
        return batch
