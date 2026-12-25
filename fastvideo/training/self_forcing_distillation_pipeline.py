# SPDX-License-Identifier: Apache-2.0
import contextlib
from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
from einops import rearrange

import fastvideo.envs as envs
from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import TrainingArgs
from fastvideo.forward_context import set_forward_context
from fastvideo.logger import init_logger

from fastvideo.models.schedulers.scheduling_self_forcing_flow_match import SelfForcingFlowMatchScheduler
from fastvideo.pipelines import TrainingBatch
from fastvideo.training.distillation_pipeline import DistillationPipeline
from fastvideo.training.training_utils import EMA_FSDP
from fastvideo.utils import is_vsa_available
from fastvideo.profiler import profile_region

logger = init_logger(__name__)

try:
    vsa_available = is_vsa_available()
except Exception:
    vsa_available = False


class SelfForcingDistillationPipeline(DistillationPipeline):
    """
    A self-forcing distillation pipeline that alternates between training
    the generator and critic based on the self-forcing methodology.
    
    This implementation follows the self-forcing approach where:
    1. Generator and critic are trained in alternating steps
    2. Generator loss uses DMD-style loss with the critic as fake score
    3. Critic loss trains the fake score model to distinguish real vs fake
    """

    def initialize_training_pipeline(self, training_args: TrainingArgs):
        """Initialize the self-forcing training pipeline."""
        # Check if FSDP2 auto wrap is enabled - not supported for self-forcing distillation
        if envs.FASTVIDEO_FSDP2_AUTOWRAP.get():
            raise NotImplementedError("FASTVIDEO_FSDP2_AUTOWRAP is not implemented for self-forcing distillation. "
                                      "Please set FASTVIDEO_FSDP2_AUTOWRAP=0 or unset the environment variable.")

        logger.info("Initializing self-forcing distillation pipeline...")

        self.generator_ema: EMA_FSDP | None = None
        self.generator_ema_2: EMA_FSDP | None = None

        super().initialize_training_pipeline(training_args)
        try:
            logger.info("RANK: %s, entered initialize_training_pipeline",
                        self.global_rank,
                        local_main_process_only=False)
        except Exception:
            logger.info("Entered initialize_training_pipeline (rank unknown)")

        self.noise_scheduler = SelfForcingFlowMatchScheduler(num_inference_steps=1000,
                                                             shift=5.0,
                                                             sigma_min=0.0,
                                                             extra_one_step=True,
                                                             training=True)
        self.dfake_gen_update_ratio = getattr(training_args, 'dfake_gen_update_ratio', 5)

        self.num_frame_per_block = getattr(training_args, 'num_frame_per_block', 3)
        self.independent_first_frame = getattr(training_args, 'independent_first_frame', False)
        self.same_step_across_blocks = getattr(training_args, 'same_step_across_blocks', False)
        self.last_step_only = getattr(training_args, 'last_step_only', False)
        self.context_noise = getattr(training_args, 'context_noise', 0)

        self.kv_cache1: list[dict[str, Any]] | None = None
        self.crossattn_cache: list[dict[str, Any]] | None = None

        logger.info("Self-forcing generator update ratio: %s", self.dfake_gen_update_ratio)
        logger.info("RANK: %s, exiting initialize_training_pipeline", self.global_rank, local_main_process_only=False)

    def generate_and_sync_list(self, num_blocks: int, num_denoising_steps: int, device: torch.device) -> list[int]:
        """Generate and synchronize random exit flags across distributed processes."""
        logger.info("RANK: %s, enter generate_and_sync_list blocks=%s steps=%s device=%s",
                    self.global_rank,
                    num_blocks,
                    num_denoising_steps,
                    str(device),
                    local_main_process_only=False)
        rank = dist.get_rank() if dist.is_initialized() else 0

        if rank == 0:
            # Generate random indices
            indices = torch.randint(low=0, high=num_denoising_steps, size=(num_blocks, ), device=device)
            if self.last_step_only:
                indices = torch.ones_like(indices) * (num_denoising_steps - 1)
        else:
            indices = torch.empty(num_blocks, dtype=torch.long, device=device)

        if dist.is_initialized():
            dist.broadcast(indices, src=0)  # Broadcast the random indices to all ranks
        flags = indices.tolist()
        logger.info("RANK: %s, exit generate_and_sync_list flags_len=%s first=%s",
                    self.global_rank,
                    len(flags),
                    flags[0] if len(flags) > 0 else None,
                    local_main_process_only=False)
        return flags

    def generator_loss(self, training_batch: TrainingBatch) -> tuple[torch.Tensor, dict[str, Any]]:
        """
        Compute generator loss using DMD-style approach.
        The generator tries to fool the critic (fake_score_transformer).
        """
        with set_forward_context(current_timestep=training_batch.timesteps,
                                 attn_metadata=training_batch.attn_metadata_vsa):
            generator_pred_video = self._generator_multi_step_simulation_forward(training_batch)

        with set_forward_context(current_timestep=training_batch.timesteps, attn_metadata=training_batch.attn_metadata):
            dmd_loss = self._dmd_forward(generator_pred_video=generator_pred_video, training_batch=training_batch)

        return dmd_loss, {"dmdtrain_gradient_norm": torch.tensor(0.0, device=self.device)}

    def critic_loss(self, training_batch: TrainingBatch) -> tuple[torch.Tensor, dict[str, Any]]:
        """
        Compute critic loss using flow matching between noise and generator output.
        The critic learns to predict the flow from noise to the generator's output.
        """
        updated_batch, flow_matching_loss = self.faker_score_forward(training_batch)
        training_batch.fake_score_latent_vis_dict = updated_batch.fake_score_latent_vis_dict
        return flow_matching_loss, {}

    def _start_simulation(self, batch_size: int, dtype: torch.dtype, num_frames: int) -> None:
        """Create the zeroed streaming caches for a rollout of num_frames latent frames."""
        self.kv_cache1, self.crossattn_cache = self._initialize_simulation_caches(batch_size,
                                                                                  dtype,
                                                                                  self.device,
                                                                                  max_num_frames=num_frames)

    def _finish_simulation(self) -> None:
        assert self.kv_cache1 is not None
        assert self.crossattn_cache is not None
        self._reset_simulation_caches(self.kv_cache1, self.crossattn_cache)

    def _simulation_model_step(self,
                               model: torch.nn.Module,
                               latents: torch.Tensor,
                               timestep: torch.Tensor,
                               training_batch: TrainingBatch,
                               start_frame: int,
                               requires_grad: bool = False) -> torch.Tensor:
        """Run one cached transformer step on a chunk of frames that starts at start_frame."""
        with contextlib.nullcontext() if requires_grad else torch.no_grad():
            input_kwargs = self._build_distill_input_kwargs(latents, timestep, training_batch.conditional_dict,
                                                            training_batch).input_kwargs
            assert input_kwargs is not None
            return model(hidden_states=input_kwargs['hidden_states'],
                         encoder_hidden_states=input_kwargs['encoder_hidden_states'],
                         timestep=input_kwargs['timestep'],
                         encoder_hidden_states_image=input_kwargs.get('encoder_hidden_states_image'),
                         kv_cache=self.kv_cache1,
                         crossattn_cache=self.crossattn_cache,
                         current_start=start_frame * self.frame_seq_length,
                         start_frame=start_frame)

    def _add_fresh_noise(self, latents: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        flat_latents = latents.flatten(0, 1)
        return self.noise_scheduler.add_noise(flat_latents, torch.randn_like(flat_latents),
                                              timestep).unflatten(0, latents.shape[:2])

    def _generator_multi_step_simulation_forward(self,
                                                 training_batch: TrainingBatch,
                                                 return_sim_steps: bool = False) -> torch.Tensor:
        """Forward pass through student transformer matching inference procedure with KV cache management.

        This function is adapted from the reference self-forcing implementation's inference_with_trajectory
        and includes gradient masking logic for dynamic frame generation.
        """
        dtype = training_batch.latents.dtype
        batch_size = training_batch.latents.shape[0]
        initial_latent = getattr(training_batch, 'image_latent', None)
        num_input_frames = initial_latent.shape[1] if initial_latent is not None else 0
        # The first frame is its own block when it is generated rather than given.
        generate_first_frame = self.independent_first_frame and initial_latent is None

        # Dynamic frame generation logic (adapted from _run_generator)
        # During training, the number of generated frames should be uniformly sampled from
        # [21, self.num_training_frames], but still being a multiple of self.num_frame_per_block
        num_training_frames = getattr(self.training_args, 'num_latent_t', 21)
        min_num_frames = 20 if self.independent_first_frame else 21
        max_num_frames = num_training_frames - 1 if self.independent_first_frame else num_training_frames
        assert max_num_frames % self.num_frame_per_block == 0
        assert min_num_frames % self.num_frame_per_block == 0

        # Sample number of blocks and sync across processes
        num_generated_blocks = torch.randint(min_num_frames // self.num_frame_per_block,
                                             max_num_frames // self.num_frame_per_block + 1, (1, ),
                                             device=self.device)
        if dist.is_initialized():
            dist.broadcast(num_generated_blocks, src=0)
        num_generated_frames = num_generated_blocks.item() * self.num_frame_per_block
        if generate_first_frame:
            num_generated_frames += 1
            min_num_frames += 1

        # Create noise with dynamic shape
        num_noise_frames = num_generated_frames - 1 if initial_latent is not None else num_generated_frames
        noise = torch.randn([batch_size, num_noise_frames, *self.video_latent_shape[2:]],
                            device=self.device,
                            dtype=dtype)
        if self.sp_world_size > 1:
            noise = rearrange(noise, "b (n t) c h w -> b n t c h w", n=self.sp_world_size).contiguous()
            noise = noise[:, self.rank_in_sp_group, :, :, :, :]

        batch_size, num_frames, num_channels, height, width = noise.shape
        num_block_frames = num_frames - 1 if generate_first_frame else num_frames
        assert num_block_frames % self.num_frame_per_block == 0
        all_num_frames = [self.num_frame_per_block] * (num_block_frames // self.num_frame_per_block)
        if generate_first_frame:
            all_num_frames = [1] + all_num_frames

        num_output_frames = num_frames + num_input_frames
        output = torch.zeros([batch_size, num_output_frames, num_channels, height, width],
                             device=noise.device,
                             dtype=noise.dtype)

        # Step 1: Initialize KV cache to all zeros
        self._start_simulation(batch_size, dtype, num_generated_frames + num_input_frames)

        # Step 2: Cache context feature
        # clean context is processed with self.transformer_2 (low-noise expert)
        context_model = self.transformer_2 if self.transformer_2 is not None else self.transformer
        current_start_frame = 0
        if initial_latent is not None:
            output[:, :1] = initial_latent
            timestep = torch.zeros([batch_size, 1], device=noise.device, dtype=torch.int64)
            self._simulation_model_step(context_model, initial_latent, timestep, training_batch, current_start_frame)
            current_start_frame += 1

        # Step 3: Temporal denoising loop
        exit_flags = self.generate_and_sync_list(len(all_num_frames),
                                                 len(self.denoising_step_list),
                                                 device=noise.device)
        start_gradient_frame_index = max(0, num_output_frames - 21)

        for block_index, current_num_frames in enumerate(all_num_frames):
            noise_start = current_start_frame - num_input_frames
            noisy_input = noise[:, noise_start:noise_start + current_num_frames]
            exit_index = exit_flags[0 if self.same_step_across_blocks else block_index]

            # Step 3.1: Spatial denoising loop
            for index, current_timestep in enumerate(self.denoising_step_list):
                exit_flag = index == exit_index
                timestep = torch.ones([batch_size, current_num_frames], device=noise.device,
                                      dtype=torch.int64) * current_timestep

                if self.boundary_timestep is not None and current_timestep < self.boundary_timestep and self.transformer_2 is not None:
                    current_model = self.transformer_2
                else:
                    current_model = self.transformer

                # Only the final prediction of the last 21 frames carries gradients
                requires_grad = exit_flag and current_start_frame >= start_gradient_frame_index
                pred_flow = self._simulation_model_step(current_model,
                                                        noisy_input,
                                                        timestep,
                                                        training_batch,
                                                        current_start_frame,
                                                        requires_grad=requires_grad).permute(0, 2, 1, 3, 4)
                denoised_pred = self._pred_noise_to_video(pred_flow, noisy_input, timestep)
                if exit_flag:
                    break
                next_timestep = self.denoising_step_list[index + 1] * torch.ones(
                    [batch_size * current_num_frames], device=noise.device, dtype=torch.long)
                noisy_input = self._add_fresh_noise(denoised_pred, next_timestep)

            # Step 3.2: record the model's output
            output[:, current_start_frame:current_start_frame + current_num_frames] = denoised_pred

            # Step 3.3: rerun with timestep zero to update the cache
            context_timestep = torch.ones_like(timestep) * self.context_noise
            denoised_pred = self._add_fresh_noise(denoised_pred, context_timestep)
            self._simulation_model_step(context_model, denoised_pred, context_timestep, training_batch,
                                        current_start_frame)

            # Step 3.4: update the start and end frame indices
            current_start_frame += current_num_frames

        # Handle last 21 frames logic
        pred_image_or_video = output[:, num_input_frames:]

        # Slice last 21 frames if we generated more
        if pred_image_or_video.shape[1] > 21:
            with torch.no_grad():
                # Decode the prefix to pixels and re-encode its last frame to get the image latent
                pixels = self.vae.decode(
                    self._unscale_vae_latents(pred_image_or_video[:, :-20, ...].permute(0, 2, 1, 3, 4)))
                frame = pixels[:, :, -1:, :, :].to(dtype)  # Last frame [B, C, 1, H, W]
                image_latent = self.vae.encode(frame).to(dtype).permute(0, 2, 1, 3, 4)  # [B, F, C, H, W]

            pred_image_or_video_last_21 = torch.cat([image_latent, pred_image_or_video[:, -20:, ...]], dim=1)
        else:
            pred_image_or_video_last_21 = pred_image_or_video

        # Store visualization data
        training_batch.dmd_latent_vis_dict["generator_timestep"] = torch.as_tensor(
            self.denoising_step_list[exit_flags[0]], dtype=torch.float32, device=self.device).detach().clone()

        final_output = pred_image_or_video
        # Set up gradient mask if we generated more than minimum frames
        if num_generated_frames != min_num_frames:
            # Currently, we do not use gradient for the first chunk, since it contains image latents
            gradient_mask = torch.ones_like(pred_image_or_video_last_21, dtype=torch.bool)
            gradient_mask[:, :1 if self.independent_first_frame else self.num_frame_per_block] = False
            final_output = torch.where(gradient_mask, pred_image_or_video_last_21, pred_image_or_video_last_21.detach())

            # Store gradient mask information for debugging
            training_batch.dmd_latent_vis_dict["gradient_mask"] = gradient_mask.float()
            for key, value in (("num_generated_frames", num_generated_frames), ("min_num_frames", min_num_frames)):
                training_batch.dmd_latent_vis_dict[key] = torch.tensor(value, dtype=torch.float32, device=self.device)

        self._finish_simulation()

        return final_output

    @staticmethod
    def _zero_kv_cache(num_blocks: int, shape: list[Any], dtype: torch.dtype,
                       device: torch.device) -> list[dict[str, Any]]:
        """One zeroed self-attention cache of the given K/V shape per transformer block."""
        return [{
            "k": torch.zeros(shape, dtype=dtype, device=device),
            "v": torch.zeros(shape, dtype=dtype, device=device),
            "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
            "local_end_index": torch.tensor([0], dtype=torch.long, device=device),
        } for _ in range(num_blocks)]

    @staticmethod
    def _zero_crossattn_cache(num_blocks: int, shape: list[Any], dtype: torch.dtype,
                              device: torch.device) -> list[dict[str, Any]]:
        return [{
            "k": torch.zeros(shape, dtype=dtype, device=device),
            "v": torch.zeros(shape, dtype=dtype, device=device),
            "is_init": False,
        } for _ in range(num_blocks)]

    def _initialize_simulation_caches(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
        *,
        max_num_frames: int | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Initialize KV cache and cross-attention cache for multi-step simulation."""
        num_transformer_blocks = len(self.transformer.blocks)
        _, num_frames, _, height, width = self.video_latent_shape_sp
        _, p_h, p_w = self.transformer.patch_size
        self.frame_seq_length = (height // p_h) * (width // p_w)

        # Get model configuration parameters - handle FSDP wrapping
        head_shape = [
            getattr(self.transformer, 'num_attention_heads', None),
            getattr(self.transformer, 'attention_head_dim', None)
        ]
        text_len = getattr(self.transformer, 'text_len', None)
        kv_cache_size = max(max_num_frames or num_frames, num_frames) * self.frame_seq_length

        return (self._zero_kv_cache(num_transformer_blocks, [batch_size, kv_cache_size, *head_shape], dtype, device),
                self._zero_crossattn_cache(num_transformer_blocks, [batch_size, text_len, *head_shape], dtype, device))

    def _reset_simulation_caches(self, kv_cache: list[dict[str, Any]], crossattn_cache: list[dict[str, Any]]) -> None:
        """Reset KV cache and cross-attention cache to clean state."""
        if kv_cache is not None:
            for cache_dict in kv_cache:
                for key in ("global_end_index", "local_end_index"):
                    if isinstance(cache_dict[key], torch.Tensor):
                        cache_dict[key].fill_(0)
                    else:
                        cache_dict[key] = 0
                cache_dict["k"].zero_()
                cache_dict["v"].zero_()

        if crossattn_cache is not None:
            for cache_dict in crossattn_cache:
                cache_dict["is_init"] = False
                cache_dict["k"].zero_()
                cache_dict["v"].zero_()

    def _get_next_batch(self, training_batch: TrainingBatch) -> TrainingBatch:
        batch = self._next_loader_batch()
        device = get_local_torch_device()
        latents = torch.randn(self._latent_shape(batch['text_embedding'].shape[0]))
        training_batch.latents = latents.to(device, dtype=torch.bfloat16)
        training_batch.encoder_hidden_states = batch['text_embedding'].to(device, dtype=torch.bfloat16)
        training_batch.encoder_attention_mask = batch['text_attention_mask'].to(device, dtype=torch.bfloat16)
        training_batch.infos = batch['info_list']
        return training_batch

    def _accumulate_loss(self, batches: list[TrainingBatch], loss_fn: Callable[[TrainingBatch], tuple[torch.Tensor,
                                                                                                      dict[str, Any]]],
                         vis_dict_name: str, training_batch: TrainingBatch) -> tuple[float, TrainingBatch]:
        """Backward loss_fn over detached copies of batches; return the mean loss and the last copy."""
        total_loss = 0.0
        for batch in batches:
            batch_copy = self._clone_training_batch(batch)
            loss, _ = loss_fn(batch_copy)
            with set_forward_context(current_timestep=batch_copy.timesteps, attn_metadata=batch_copy.attn_metadata):
                (loss / len(batches)).backward()
            total_loss += loss.detach().item()
            # Store visualization data
            getattr(training_batch, vis_dict_name).update(getattr(batch_copy, vis_dict_name))
        return total_loss / len(batches), batch_copy

    def train_one_step(self, training_batch: TrainingBatch) -> TrainingBatch:
        """
        Self-forcing training step that alternates between generator and critic training.
        """
        gradient_accumulation_steps = getattr(self.training_args, 'gradient_accumulation_steps', 1)
        batches = self._collect_batches(training_batch, gradient_accumulation_steps)

        training_batch.dmd_latent_vis_dict = {}
        training_batch.fake_score_latent_vis_dict = {}

        if self.current_trainstep % self.dfake_gen_update_ratio == 0:
            logger.debug("Training generator at step %s", self.current_trainstep)
            self.optimizer.zero_grad()
            if self.transformer_2 is not None:
                self.optimizer_2.zero_grad()
            generator_loss, batch_gen = self._accumulate_loss(batches, self.generator_loss, "dmd_latent_vis_dict",
                                                              training_batch)

            # Only clip gradients, step the optimizer and update the EMA for the model that is currently training
            if self.train_transformer_2 and self.transformer_2 is not None:
                self._clip_model_grad_norm_(batch_gen, self.transformer_2)
                self.optimizer_2.step()
                self.lr_scheduler_2.step()
                if self.generator_ema is not None and self.generator_ema_2 is not None:
                    self.generator_ema_2.update(self.transformer_2)
            else:
                self._clip_model_grad_norm_(batch_gen, self.transformer)
                self.optimizer.step()
                self.lr_scheduler.step()
                if self.generator_ema is not None:
                    self.generator_ema.update(self.transformer)

            training_batch.generator_loss = self._average_loss(generator_loss)
        else:
            training_batch.generator_loss = 0.0

        logger.debug("Training critic at step %s", self.current_trainstep)
        self.fake_score_optimizer.zero_grad()
        critic_loss, batch_critic = self._accumulate_loss(batches, self.critic_loss, "fake_score_latent_vis_dict",
                                                          training_batch)
        self._step_fake_score(batch_critic)
        training_batch.fake_score_loss = self._average_loss(critic_loss)

        training_batch.total_loss = training_batch.generator_loss + training_batch.fake_score_loss
        return training_batch

    def _log_training_info(self) -> None:
        """Log self-forcing specific training information."""
        super()._log_training_info()
        logger.info("Self-forcing specific settings:")
        logger.info("  Generator update ratio: %s", self.dfake_gen_update_ratio)

    def _unscale_vae_latents(self, latents: torch.Tensor) -> torch.Tensor:
        # Self-forcing requires a VAE scaling factor: fail here instead of decoding unscaled latents like the parent.
        scaling_factor = self.vae.scaling_factor
        if isinstance(scaling_factor, torch.Tensor):
            scaling_factor = scaling_factor.to(latents.device, latents.dtype)
        latents = latents / scaling_factor

        shift_factor = getattr(self.vae, "shift_factor", None)
        if isinstance(shift_factor, torch.Tensor):
            shift_factor = shift_factor.to(latents.device, latents.dtype)
        if shift_factor is not None:
            latents = latents + shift_factor
        return latents

    def visualize_intermediate_latents(self, training_batch: TrainingBatch, training_args: TrainingArgs, step: int):
        """Add visualization data to tracker logging and save frames to disk."""
        dmd_vis_dict = training_batch.dmd_latent_vis_dict
        fake_score_vis_dict = training_batch.fake_score_latent_vis_dict
        logger.info("DMD latent keys: %s", list(dmd_vis_dict.keys()))
        logger.info("Fake score latent keys: %s", list(fake_score_vis_dict.keys()))

        tracker_loss_dict: dict[str, Any] = {}
        for vis_dict, label, prefix, latent_keys in (
            (dmd_vis_dict, "DMD", "dmd", ('generator_pred_video', 'real_score_pred_video', 'faker_score_pred_video')),
            (fake_score_vis_dict, "critic", "critic", ('generator_pred_video', )),
        ):
            for latent_key in latent_keys:
                if latent_key not in vis_dict:
                    continue
                logger.info("Processing %s latent: %s", label, latent_key)
                latents = vis_dict[latent_key]
                if not isinstance(latents, torch.Tensor):
                    logger.warning("Expected tensor for %s, got %s", latent_key, type(latents))
                    continue
                video_artifact = self._latents_to_video_artifact(latents.detach().permute(0, 2, 1, 3, 4))
                if video_artifact is not None:
                    tracker_loss_dict[f"{prefix}_{latent_key}"] = video_artifact

        # Log metadata
        for vis_dict, key in ((dmd_vis_dict, "generator_timestep"), (dmd_vis_dict, "dmd_timestep"),
                              (fake_score_vis_dict, "fake_score_timestep")):
            if key in vis_dict:
                tracker_loss_dict[key] = vis_dict[key].item()

        logger.info("Final tracker_loss_dict keys: %s", list(tracker_loss_dict.keys()))

        if self.global_rank == 0 and tracker_loss_dict:
            self.tracker.log_artifacts(tracker_loss_dict, step)

    @profile_region("profiler_region_training_train")
    def train(self) -> None:
        """Main training loop with self-forcing specific logging."""
        self._seed_training(generator_seed_offset=0)
        self._run_training_loop(generator_update_interval=self.dfake_gen_update_ratio,
                                periodic_gc=False,
                                visualize_on_rank0_only=True)
