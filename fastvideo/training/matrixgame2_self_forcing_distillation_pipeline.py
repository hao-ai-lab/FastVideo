# SPDX-License-Identifier: Apache-2.0
import contextlib
from collections.abc import Iterable
from copy import deepcopy
from typing import Any, cast

import torch
from einops import rearrange

from fastvideo.dataset.dataloader.schema import (pyarrow_schema_matrixgame2)
from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs, TrainingArgs
from fastvideo.forward_context import set_forward_context
from fastvideo.logger import init_logger
from fastvideo.models.schedulers.scheduling_self_forcing_flow_match import (SelfForcingFlowMatchScheduler)
from fastvideo.pipelines import ComposedPipelineBase
from fastvideo.pipelines.basic.matrixgame2.matrixgame2_causal_dmd_pipeline import (MatrixGame2CausalDMDPipeline)
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch, TrainingBatch
from fastvideo.training.matrixgame2_training_pipeline import MatrixGame2TrainingPipeline, first_frame_mask
from fastvideo.training.self_forcing_distillation_pipeline import (SelfForcingDistillationPipeline)
from fastvideo.utils import is_vsa_available

vsa_available = is_vsa_available()

logger = init_logger(__name__)


class MatrixGame2SelfForcingDistillationPipeline(SelfForcingDistillationPipeline):
    """
    A self-forcing distillation pipeline for Matrix-Game 2.0 that uses the self-forcing methodology
    with DMD for video generation.

    The inherited rollout is adapted from the reference self-forcing implementation's inference_with_trajectory.
    """
    _required_config_modules = ["scheduler", "transformer", "vae", "image_encoder", "image_processor"]

    _prepare_validation_batch = MatrixGame2TrainingPipeline._prepare_validation_batch

    def set_schemas(self):
        self.train_dataset_schema = pyarrow_schema_matrixgame2

    def load_modules(
        self,
        fastvideo_args: FastVideoArgs,
        loaded_modules: dict[str, torch.nn.Module] | None = None,
    ) -> dict[str, Any]:
        modules = ComposedPipelineBase.load_modules(self, fastvideo_args, loaded_modules)
        training_args = cast(TrainingArgs, fastvideo_args)
        old_override = training_args.override_transformer_cls_name
        training_args.override_transformer_cls_name = "MatrixGame2WanModel"
        try:
            for prefix in ("real_score", "fake_score"):
                name = f"{prefix}_transformer"
                model_path = getattr(training_args, f"{prefix}_model_path")
                if loaded_modules is not None and name in loaded_modules:
                    transformer = loaded_modules[name]
                elif model_path:
                    logger.info("Loading %s transformer from: %s", prefix.replace("_", " "), model_path)
                    transformer = self.load_module_from_path(model_path, "transformer", training_args)
                else:
                    raise ValueError(f"{prefix}_model_path is required for DMD distillation pipeline")
                setattr(self, name, transformer)
                modules[name] = transformer
        finally:
            training_args.override_transformer_cls_name = old_override

        self.real_score_transformer_2 = None
        self.fake_score_transformer_2 = None
        return modules

    def _build_matrixgame_cond_concat(
        self,
        image_latents: torch.Tensor,
    ) -> torch.Tensor:
        if image_latents.ndim != 5:
            raise ValueError("first_frame_latent must have shape [B, C, T, H, W], got "
                             f"{tuple(image_latents.shape)}")
        if image_latents.shape[1] != 16:
            raise ValueError("Matrix-Game 2.0 cond conversion expects a 16-channel "
                             f"first_frame_latent, got {image_latents.shape[1]} channels.")

        mask = first_frame_mask(image_latents, image_latents.shape[2],
                                self.training_args.pipeline_config.vae_config.arch_config.temporal_compression_ratio)
        return torch.cat([mask, image_latents], dim=1)

    def _initialize_simulation_caches(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any] | None], list[dict[str, Any] | None]]:
        """Initialize KV cache and cross-attention cache for multi-step simulation."""
        num_transformer_blocks = len(self.transformer.blocks)
        _, _, _, height, width = self.video_latent_shape_sp
        _, p_h, p_w = self.transformer.patch_size
        frame_seq_length = (height // p_h) * (width // p_w)
        self.frame_seq_length = frame_seq_length

        # Get model configuration parameters - handle FSDP wrapping
        head_shape = [
            getattr(self.transformer, 'num_attention_heads', None),
            getattr(self.transformer, 'attention_head_dim', None)
        ]

        # 1 CLS token + 256 patch tokens = 257
        text_len = 257

        action_config = getattr(self.transformer, 'action_config', {}) or {}
        local_attn_size = getattr(self.transformer, "local_attn_size", action_config.get('local_attn_size', 6))
        if local_attn_size <= 0:
            raise ValueError("Matrix-Game 2.0 self-forcing requires transformer.local_attn_size > 0")

        kv_cache = self._zero_kv_cache(num_transformer_blocks,
                                       [batch_size, local_attn_size * frame_seq_length, *head_shape], dtype, device)
        crossattn_cache = self._zero_crossattn_cache(num_transformer_blocks, [batch_size, text_len, *head_shape], dtype,
                                                     device)

        # Action module KV caches: mouse attends per spatial token, keyboard per sample
        action_blocks = action_config.get('blocks', [])
        action_heads_num = action_config.get('heads_num', 16)

        def action_cache(hidden_dim: int, cache_batch_size: int) -> list[dict[str, Any] | None]:
            shape = [cache_batch_size, local_attn_size, action_heads_num, hidden_dim // action_heads_num]
            return [
                self._zero_kv_cache(1, shape, dtype, device)[0] if block_idx in action_blocks else None
                for block_idx in range(num_transformer_blocks)
            ]

        kv_cache_mouse = action_cache(action_config.get('mouse_hidden_dim', 1024), batch_size * frame_seq_length)
        kv_cache_keyboard = action_cache(action_config.get('keyboard_hidden_dim', 1024), batch_size)

        return kv_cache, crossattn_cache, kv_cache_mouse, kv_cache_keyboard

    def _reset_simulation_caches(  # type: ignore[override]
            self, kv_cache: list[dict[str, Any]], crossattn_cache: list[dict[str, Any]],
            kv_cache_mouse: list[dict[str, Any] | None] | None,
            kv_cache_keyboard: list[dict[str, Any] | None] | None) -> None:
        """Reset KV cache, cross-attention cache, and action caches to clean state."""
        super()._reset_simulation_caches(kv_cache, crossattn_cache)
        for action_caches in (kv_cache_mouse, kv_cache_keyboard):
            super()._reset_simulation_caches([cache for cache in action_caches or [] if cache is not None], [])

    @staticmethod
    def _snapshot_streaming_kv_cache(
        kv_cache: Iterable[dict[str, Any] | None] | None, ) -> list[dict[str, Any] | None] | None:
        # Per-block index clone for checkpoint-safe recompute.
        if kv_cache is None:
            return None
        snapshot: list[dict[str, Any] | None] = []
        for block_cache in kv_cache:
            if block_cache is None:
                snapshot.append(None)
                continue
            copied = dict(block_cache)
            for key in ("global_end_index", "local_end_index"):
                tensor = block_cache.get(key)
                if isinstance(tensor, torch.Tensor):
                    copied[key] = tensor.detach().clone()
            snapshot.append(copied)
        return snapshot

    def _start_simulation(self, batch_size: int, dtype: torch.dtype, num_frames: int) -> None:
        # The self-attention cache is a rolling window of local_attn_size frames, whatever num_frames is.
        (self.kv_cache1, self.crossattn_cache, self.kv_cache_mouse,
         self.kv_cache_keyboard) = self._initialize_simulation_caches(batch_size, dtype, self.device)

    def _finish_simulation(self) -> None:
        assert self.kv_cache1 is not None
        assert self.crossattn_cache is not None
        self._reset_simulation_caches(self.kv_cache1, self.crossattn_cache, self.kv_cache_mouse, self.kv_cache_keyboard)

    def _simulation_model_step(self,
                               model: torch.nn.Module,
                               latents: torch.Tensor,
                               timestep: torch.Tensor,
                               training_batch: TrainingBatch,
                               start_frame: int,
                               requires_grad: bool = False) -> torch.Tensor:
        num_frames = latents.shape[1]
        kv_caches: dict[str, Any] = {
            "kv_cache": self.kv_cache1,
            "kv_cache_mouse": self.kv_cache_mouse,
            "kv_cache_keyboard": self.kv_cache_keyboard,
        }
        if requires_grad:
            # Snapshot streaming caches for checkpoint-safe recompute.
            kv_caches = {name: self._snapshot_streaming_kv_cache(cache) for name, cache in kv_caches.items()}
        with contextlib.nullcontext() if requires_grad else torch.no_grad():
            input_kwargs = self._build_distill_input_kwargs(latents,
                                                            timestep,
                                                            training_batch.conditional_dict,
                                                            training_batch,
                                                            frame_start=start_frame,
                                                            frame_end=start_frame + num_frames,
                                                            num_frame_per_block=num_frames).input_kwargs
            return model(**input_kwargs,
                         **kv_caches,
                         crossattn_cache=self.crossattn_cache,
                         current_start=start_frame * self.frame_seq_length,
                         start_frame=start_frame)

    def initialize_validation_pipeline(self, training_args: TrainingArgs):
        logger.info("Initializing validation pipeline...")
        args_copy = deepcopy(training_args)
        args_copy.inference_mode = True
        # Use the same flow-matching scheduler as training for consistent validation.
        validation_scheduler = SelfForcingFlowMatchScheduler(shift=args_copy.pipeline_config.flow_shift,
                                                             sigma_min=0.0,
                                                             extra_one_step=True)
        validation_scheduler.set_timesteps(num_inference_steps=1000, training=True)
        # Warm start validation with current transformer
        self.validation_pipeline = MatrixGame2CausalDMDPipeline.from_pretrained(
            training_args.model_path,
            args=args_copy,  # type: ignore
            inference_mode=True,
            loaded_modules={
                "transformer": self.get_module("transformer"),
                "vae": self.get_module("vae"),
                "scheduler": validation_scheduler,
            },
            tp_size=training_args.tp_size,
            sp_size=training_args.sp_size,
            num_gpus=training_args.num_gpus,
            pin_cpu_memory=training_args.pin_cpu_memory,
            dit_cpu_offload=True)

        if not hasattr(self.validation_pipeline, "prompt_encoding_stage"):
            # validation expects a prompt stage
            def _prompt_encoding_stage(batch: ForwardBatch, _args: TrainingArgs) -> ForwardBatch:
                batch.prompt_embeds = batch.prompt_embeds or [None]
                batch.prompt_attention_mask = batch.prompt_attention_mask or [None]
                return batch

            self.validation_pipeline.prompt_encoding_stage = _prompt_encoding_stage  # type: ignore[attr-defined]

    def _get_next_batch(self, training_batch: TrainingBatch) -> TrainingBatch:
        batch = self._next_loader_batch()
        device = get_local_torch_device()
        latents = torch.randn(self._latent_shape(batch['clip_feature'].shape[0]))
        training_batch.latents = latents.to(device, dtype=torch.bfloat16)
        training_batch.encoder_hidden_states = None
        training_batch.encoder_attention_mask = None
        training_batch.image_embeds = batch['clip_feature'].to(device, dtype=torch.bfloat16)
        training_batch.image_latents = batch['first_frame_latent'].to(device, dtype=torch.bfloat16)
        # Action conditioning
        for key in ('keyboard_cond', 'mouse_cond'):
            cond = batch.get(key)
            has_cond = cond is not None and cond.numel() > 0
            setattr(training_batch, key, cond.to(device, dtype=torch.bfloat16) if has_cond else None)
        training_batch.infos = batch['info_list']
        return training_batch

    def _prepare_dit_inputs(self, training_batch: TrainingBatch) -> TrainingBatch:
        """Override to properly handle I2V concatenation - call parent first, then concatenate image conditioning."""
        # First, call parent method to prepare noise, timesteps, etc. for video latents
        training_batch = super()._prepare_dit_inputs(training_batch)

        assert isinstance(training_batch.image_latents, torch.Tensor)
        image_latents = training_batch.image_latents.to(get_local_torch_device(), dtype=torch.bfloat16)

        # cond_concat = [mask(4), image_latent(16)] with 20 channels.
        expected_cond_channels = 20
        if image_latents.shape[1] == 16:
            image_latents = self._build_matrixgame_cond_concat(image_latents)
        elif image_latents.shape[1] != expected_cond_channels:
            raise ValueError("Unexpected first_frame_latent channels, "
                             "Expected {expected_cond_channels} (cond_concat), got {image_latents.shape[1]}.")

        if self.sp_world_size > 1:
            total_frames = image_latents.shape[2]
            # Split cond latents to local SP shard only when tensor is still global.
            if total_frames == self.training_args.num_latent_t:
                if total_frames % self.sp_world_size != 0:
                    raise ValueError("image_latents temporal dim is not divisible by SP world size: "
                                     f"frames={total_frames}, sp_world_size={self.sp_world_size}")
                image_latents = rearrange(image_latents, "b c (n t) h w -> b c n t h w",
                                          n=self.sp_world_size).contiguous()
                image_latents = image_latents[:, :, self.rank_in_sp_group, :, :, :]

        training_batch.image_latents = image_latents

        return training_batch

    def _build_distill_input_kwargs(self,
                                    noise_input: torch.Tensor,
                                    timestep: torch.Tensor,
                                    text_dict: dict[str, torch.Tensor] | None,
                                    training_batch: TrainingBatch,
                                    frame_start: int | None = None,
                                    frame_end: int | None = None,
                                    num_frame_per_block: int | None = None) -> TrainingBatch:
        # Image Embeds for conditioning
        image_embeds = training_batch.image_embeds
        assert image_embeds is not None
        assert torch.isnan(image_embeds).sum() == 0

        image_latents = training_batch.image_latents
        if frame_start is not None and frame_end is not None:
            image_latents = image_latents[:, :, frame_start:frame_end, :, :]

        keyboard_cond = training_batch.keyboard_cond
        mouse_cond = training_batch.mouse_cond
        if frame_end is not None:
            vae_temporal_compression_ratio = 4
            action_frame_end = (frame_end - 1) * vae_temporal_compression_ratio + 1
            keyboard_cond = keyboard_cond[:, :action_frame_end, :] if keyboard_cond is not None else None
            mouse_cond = mouse_cond[:, :action_frame_end, :] if mouse_cond is not None else None

        noisy_model_input = torch.cat([noise_input, image_latents.permute(0, 2, 1, 3, 4)], dim=2)

        training_batch.input_kwargs = {
            "hidden_states": noisy_model_input.permute(0, 2, 1, 3, 4),  # bs, c, t, h, w
            "encoder_hidden_states": None,
            "timestep": timestep,
            "encoder_hidden_states_image": [image_embeds.to(get_local_torch_device(), dtype=torch.bfloat16)],
            "keyboard_cond": keyboard_cond,
            "mouse_cond": mouse_cond,
            "num_frame_per_block": num_frame_per_block if num_frame_per_block is not None else self.num_frame_per_block,
        }
        training_batch.noise_latents = noise_input

        return training_batch

    def _renoise_for_scores(self, video: torch.Tensor,
                            training_batch: TrainingBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Noise a generated video at a random score timestep and build the score models' input_kwargs."""
        timestep = self._sample_score_timestep()
        noise = torch.randn(self.video_latent_shape, device=self.device, dtype=video.dtype)
        noisy_video = self.noise_scheduler.add_noise(video.flatten(0, 1), noise.flatten(0, 1),
                                                     timestep).unflatten(0, video.shape[:2])
        # Non-causal score models expect 1D timestep (batch_size,), not 2D (batch_size, num_frames).
        self._build_distill_input_kwargs(noisy_video, timestep.expand(noisy_video.shape[0]), None, training_batch)
        return noisy_video, noise, timestep

    def _dmd_forward(self, generator_pred_video: torch.Tensor, training_batch: TrainingBatch) -> torch.Tensor:
        """Compute DMD (Diffusion Model Distillation) loss for Matrix-Game 2.0."""
        with torch.no_grad():
            noisy_latent, _, timestep = self._renoise_for_scores(generator_pred_video, training_batch)

            def predict_video(transformer: torch.nn.Module) -> torch.Tensor:
                pred_noise = transformer(**training_batch.input_kwargs).permute(0, 2, 1, 3, 4)
                return self._pred_noise_to_video(pred_noise, noisy_latent, timestep)

            faker_score_pred_video = predict_video(self._get_fake_score_transformer(timestep))
            # No CFG for Matrix-Game 2.0 - use the real score prediction directly
            real_score_pred_video = predict_video(self._get_real_score_transformer(timestep))

        return self._dmd_loss(generator_pred_video, real_score_pred_video, faker_score_pred_video, timestep,
                              training_batch)

    def faker_score_forward(self, training_batch: TrainingBatch) -> tuple[TrainingBatch, torch.Tensor]:
        """Forward pass for critic training with Matrix-Game 2.0 action conditioning."""
        with torch.no_grad(), set_forward_context(current_timestep=training_batch.timesteps,
                                                  attn_metadata=training_batch.attn_metadata_vsa):
            generator_pred_video = self._run_generator(training_batch)

        _, fake_score_noise, fake_score_timestep = self._renoise_for_scores(generator_pred_video, training_batch)

        with set_forward_context(current_timestep=training_batch.timesteps, attn_metadata=training_batch.attn_metadata):
            fake_score_transformer = self._get_fake_score_transformer(fake_score_timestep)
            fake_score_pred_noise = fake_score_transformer(**training_batch.input_kwargs).permute(0, 2, 1, 3, 4)

        return self._fake_score_loss(fake_score_pred_noise, fake_score_noise, generator_pred_video, fake_score_timestep,
                                     training_batch)


if __name__ == "__main__":
    logger.warning("\n"
                   "================================================================================\n"
                   "[DEPRECATED]: Direct execution of this pipeline is deprecated!\n"
                   "Please use `fastvideo/training/runner.py` instead.\n"
                   "================================================================================")
    from fastvideo.training.runner import main
    from fastvideo.utils import build_parser

    parser = build_parser("MatrixGame2SelfForcingDistillationPipeline",
                          "fastvideo.training.matrixgame2_self_forcing_distillation_pipeline")
    args = parser.parse_args()
    args.dit_cpu_offload = False
    main(args)
