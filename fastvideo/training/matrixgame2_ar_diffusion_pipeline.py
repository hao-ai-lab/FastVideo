# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from typing import cast

import torch
import torch.nn.functional as F

from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs, TrainingArgs
from fastvideo.forward_context import set_forward_context
from fastvideo.logger import init_logger
from fastvideo.models.schedulers.scheduling_self_forcing_flow_match import SelfForcingFlowMatchScheduler
from fastvideo.pipelines.basic.matrixgame2.matrixgame2_causal_dmd_pipeline import MatrixGame2CausalDMDPipeline
from fastvideo.pipelines.pipeline_batch_info import TrainingBatch
from fastvideo.training.matrixgame2_training_pipeline import MatrixGame2TrainingPipeline, first_frame_mask
from fastvideo.training.training_utils import clip_grad_norm_while_handling_failing_dtensor_cases

logger = init_logger(__name__)


def _make_scheduler(shift: float, training: bool) -> SelfForcingFlowMatchScheduler:
    scheduler = SelfForcingFlowMatchScheduler(shift=shift, sigma_min=0.0, extra_one_step=True)
    scheduler.set_timesteps(num_inference_steps=1000, training=training)
    return scheduler


class MatrixGame2ARDiffusionPipeline(MatrixGame2TrainingPipeline):

    _required_config_modules = ["scheduler", "transformer", "vae"]

    def initialize_pipeline(self, fastvideo_args: FastVideoArgs):
        self.modules["scheduler"] = _make_scheduler(fastvideo_args.pipeline_config.flow_shift, training=True)

    def _log_training_info(self) -> None:
        # TrainingPipeline.train() replaces noise_scheduler just before this call.
        self.noise_scheduler = self.modules["scheduler"]
        super()._log_training_info()

    def _get_temporal_compression_ratio(self) -> int:
        assert self.training_args is not None
        return int(self.training_args.pipeline_config.vae_config.arch_config.temporal_compression_ratio)

    def _resolve_num_frame_per_block(self, training_args: TrainingArgs) -> int:
        from_transformer = getattr(self.transformer, "num_frame_per_block", None)
        from_args = getattr(training_args, "num_frame_per_block", None)

        if from_transformer is not None and from_args is not None and from_transformer != from_args:
            raise ValueError("num_frame_per_block mismatch between loaded transformer and training args: "
                             f"transformer={from_transformer}, training_args={from_args}")

        if from_transformer is not None:
            return int(from_transformer)
        return int(from_args) if from_args is not None else 3

    def initialize_training_pipeline(self, training_args: TrainingArgs):
        super().initialize_training_pipeline(training_args)

        self.vae = self.get_module("vae")
        self.vae.requires_grad_(False)

        self.num_frame_per_block = self._resolve_num_frame_per_block(training_args)

        logger.info(
            "Matrix-Game 2.0 AR diffusion pipeline initialized with "
            "num_frame_per_block=%d, diffusion_forcing_shift=%.1f", self.num_frame_per_block,
            training_args.pipeline_config.flow_shift)

    def initialize_validation_pipeline(self, training_args: TrainingArgs):
        logger.info("Initializing Matrix-Game 2.0 AR validation pipeline...")
        args_copy = deepcopy(training_args)
        args_copy.inference_mode = True

        num_val_steps = int(training_args.validation_sampling_steps.split(",")[0])
        dmd_denoising_steps = list(range(1000, 0, -(1000 // num_val_steps)))
        for pipeline_config in (args_copy.pipeline_config, training_args.pipeline_config):
            pipeline_config.dmd_denoising_steps = dmd_denoising_steps
            pipeline_config.warp_denoising_step = True

        logger.info("Validation: %d-step Matrix-Game 2.0 causal denoising, dmd_denoising_steps has %d entries",
                    num_val_steps, len(dmd_denoising_steps))

        loaded_modules = {
            "transformer": self.get_module("transformer"),
            "vae": self.get_module("vae"),
            "scheduler": _make_scheduler(args_copy.pipeline_config.flow_shift, training=False),
        }
        for name in ("image_encoder", "image_processor"):
            module = self.get_module(name)
            if module is not None:
                loaded_modules[name] = module

        self.validation_pipeline = MatrixGame2CausalDMDPipeline.from_pretrained(
            training_args.model_path,
            args=args_copy,
            inference_mode=True,
            loaded_modules=loaded_modules,
            tp_size=training_args.tp_size,
            sp_size=training_args.sp_size,
            num_gpus=training_args.num_gpus,
            pin_cpu_memory=training_args.pin_cpu_memory,
            dit_cpu_offload=True,
        )

    def _get_timestep(self, batch_size: int, num_frame: int, num_frame_per_block: int) -> torch.Tensor:
        """Sample one schedule index per chunk and broadcast to frames.

        Returns the shifted timestep, shape [B, num_frame].
        """
        device = get_local_torch_device()
        chunk_size = int(num_frame_per_block)
        if chunk_size <= 0:
            raise ValueError(f"num_frame_per_block must be > 0, got {chunk_size}")
        num_chunks = (num_frame + chunk_size - 1) // chunk_size
        chunk_indices = torch.randint(0,
                                      len(self.noise_scheduler.timesteps), (batch_size, num_chunks),
                                      device=device,
                                      dtype=torch.long)
        indices = chunk_indices.repeat_interleave(chunk_size, dim=1)[:, :num_frame]
        return self.noise_scheduler.timesteps.to(device)[indices]

    def _get_next_batch(self, training_batch: TrainingBatch) -> TrainingBatch:
        training_batch = super()._get_next_batch(training_batch)

        expected_num_frames = (self.training_args.num_latent_t - 1) * self._get_temporal_compression_ratio() + 1
        for key in ("keyboard_cond", "mouse_cond"):
            cond = getattr(training_batch, key)
            if cond is not None:
                assert cond.shape[1] >= expected_num_frames, (
                    f"{key} has {cond.shape[1]} frames but need at least {expected_num_frames}")
                setattr(training_batch, key, cond[:, :expected_num_frames])

        return training_batch

    def _prepare_dit_inputs(self, training_batch: TrainingBatch) -> TrainingBatch:
        """Prepare diffusion-forcing inputs and Matrix-Game 2.0 I2V concat."""
        assert self.training_args is not None
        latents = training_batch.latents
        assert latents is not None
        batch_size, _, num_latent_t = latents.shape[:3]
        latents_btchw = latents.permute(0, 2, 1, 3, 4)

        timesteps = self._get_timestep(batch_size=batch_size,
                                       num_frame=num_latent_t,
                                       num_frame_per_block=self.num_frame_per_block)
        noise = torch.randn(latents_btchw.shape,
                            generator=getattr(self, "noise_gen_cuda", None),
                            device=latents_btchw.device,
                            dtype=latents_btchw.dtype)
        if self.training_args.sp_size > 1 and self.sp_group is not None and hasattr(self.sp_group, "broadcast"):
            self.sp_group.broadcast(timesteps, src=0)
            self.sp_group.broadcast(noise, src=0)

        flat_inputs = (latents_btchw.flatten(0, 1), noise.flatten(0, 1), timesteps.flatten(0, 1))
        noisy_latents = self.noise_scheduler.add_noise(*flat_inputs).unflatten(0, (batch_size, num_latent_t))
        training_target = self.noise_scheduler.training_target(*flat_inputs).unflatten(0, (batch_size, num_latent_t))

        assert isinstance(training_batch.image_latents, torch.Tensor)
        image_latents = training_batch.image_latents.to(get_local_torch_device(), dtype=torch.bfloat16)
        mask = first_frame_mask(image_latents, num_latent_t, self._get_temporal_compression_ratio())

        training_batch.noisy_model_input = torch.cat([noisy_latents.permute(0, 2, 1, 3, 4), mask, image_latents], dim=1)
        training_batch.timesteps = timesteps
        training_batch.noise = noise.permute(0, 2, 1, 3, 4)
        training_batch.raw_latent_shape = latents.shape
        training_batch._ar_training_target = training_target

        return training_batch

    def _build_input_kwargs(self, training_batch: TrainingBatch) -> TrainingBatch:
        image_embeds = training_batch.image_embeds
        assert isinstance(image_embeds, torch.Tensor)
        assert torch.isnan(image_embeds).sum() == 0

        timesteps = training_batch.timesteps
        assert isinstance(timesteps, torch.Tensor)
        assert timesteps.ndim == 2, (f"Expected per-frame timesteps [B, T], got shape {timesteps.shape}")

        training_batch.input_kwargs = {
            "hidden_states": training_batch.noisy_model_input,
            "encoder_hidden_states": None,
            "timestep": timesteps.to(get_local_torch_device()),
            "encoder_hidden_states_image": image_embeds.to(get_local_torch_device(), dtype=torch.bfloat16),
            "mouse_cond": training_batch.mouse_cond,
            "keyboard_cond": training_batch.keyboard_cond,
            "num_frame_per_block": self.num_frame_per_block,
            "return_dict": False,
        }
        return training_batch

    def _transformer_forward_and_compute_loss(self, training_batch: TrainingBatch) -> TrainingBatch:
        """Run transformer forward pass and compute diffusion-forcing loss."""
        timesteps = training_batch.timesteps
        with set_forward_context(current_timestep=timesteps, attn_metadata=None, forward_batch=None):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model_pred = self.transformer(**training_batch.input_kwargs)
            model_pred_btchw = model_pred.permute(0, 2, 1, 3, 4)

            training_target = training_batch._ar_training_target.to(model_pred_btchw.device,
                                                                    dtype=model_pred_btchw.dtype)
            per_frame_loss = F.mse_loss(model_pred_btchw.float(), training_target.float(),
                                        reduction="none").mean(dim=(2, 3, 4))
            weight = self.noise_scheduler.training_weight(timesteps.flatten(0, 1)).to(per_frame_loss.dtype).reshape(
                per_frame_loss.shape)
            loss = (per_frame_loss * weight).mean() / self.training_args.gradient_accumulation_steps
            loss.backward()

        training_batch.total_loss += loss.detach().item()

        return training_batch

    def train_one_step(self, training_batch: TrainingBatch) -> TrainingBatch:
        self.transformer.train()
        self.optimizer.zero_grad()
        training_batch.total_loss = 0.0
        args = cast(TrainingArgs, self.training_args)

        for _ in range(args.gradient_accumulation_steps):
            training_batch = self._get_next_batch(training_batch)
            training_batch = self._normalize_dit_input(training_batch)
            training_batch = self._prepare_dit_inputs(training_batch)
            training_batch = self._build_input_kwargs(training_batch)
            training_batch = self._transformer_forward_and_compute_loss(training_batch)

        grad_norm = clip_grad_norm_while_handling_failing_dtensor_cases(
            [p for p in self.transformer.parameters() if p.requires_grad],
            args.max_grad_norm if args.max_grad_norm is not None else 0.0)

        self.optimizer.step()
        self.lr_scheduler.step()

        try:
            if isinstance(grad_norm, torch.Tensor):
                grad_norm = grad_norm.detach().float().item()
            # grad_norm is None when clipping was skipped
            training_batch.grad_norm = 0.0 if grad_norm is None else float(grad_norm)
        except Exception:
            training_batch.grad_norm = 0.0
        assert training_batch.latents is not None
        training_batch.raw_latent_shape = training_batch.latents.shape
        return training_batch


if __name__ == "__main__":
    logger.warning("\n"
                   "================================================================================\n"
                   "[DEPRECATED]: Direct execution of this pipeline is deprecated!\n"
                   "Please use `fastvideo/training/runner.py` instead.\n"
                   "================================================================================")
    from fastvideo.training.runner import main
    from fastvideo.utils import build_parser

    parser = build_parser("MatrixGame2ARDiffusionPipeline", "fastvideo.training.matrixgame2_ar_diffusion_pipeline")
    args = parser.parse_args()
    args.dit_cpu_offload = False
    main(args)
