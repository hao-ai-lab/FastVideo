# SPDX-License-Identifier: Apache-2.0
import contextlib
import copy
import gc
import json
import os
import time
from abc import abstractmethod
from collections import deque
from collections.abc import Iterator
from typing import Any, cast

import imageio
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from einops import rearrange
from torch.utils.data import DataLoader
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm.auto import tqdm

import fastvideo.envs as envs
from fastvideo.api.sampling_param import SamplingParam
from fastvideo.dataset.validation_dataset import ValidationDataset
from fastvideo.distributed import (cleanup_dist_env_and_memory, get_local_torch_device, get_sp_group, get_world_group)
from fastvideo.fastvideo_args import FastVideoArgs, TrainingArgs
from fastvideo.forward_context import set_forward_context
from fastvideo.logger import init_logger
from fastvideo.models.schedulers.scheduling_flow_match_euler_discrete import (FlowMatchEulerDiscreteScheduler)
from fastvideo.models.utils import pred_noise_to_pred_video
from fastvideo.pipelines import (ComposedPipelineBase, ForwardBatch, TrainingBatch)
from fastvideo.training.activation_checkpoint import (apply_activation_checkpointing)
from fastvideo.training.training_pipeline import TrainingPipeline
from fastvideo.training.training_utils import (EMA_FSDP, clip_grad_norm_while_handling_failing_dtensor_cases,
                                               get_scheduler, load_distillation_checkpoint,
                                               save_distillation_checkpoint, shift_timestep)
from fastvideo.utils import (is_vsa_available, maybe_download_model, pixels_to_uint8, set_random_seed,
                             verify_model_config_and_directory)

try:
    vsa_available = is_vsa_available()
except Exception:
    vsa_available = False

logger = init_logger(__name__)


class DistillationPipeline(TrainingPipeline):
    """A distillation pipeline for training a 3 step model."""
    _required_config_modules = ["scheduler", "transformer", "vae"]
    # used by lora training
    trainable_transformer_names: list[str] = ["transformer", "fake_score_transformer"]
    validation_pipeline: ComposedPipelineBase
    train_dataloader: StatefulDataLoader
    train_loader_iter: Iterator[dict[str, Any]]
    current_epoch: int = 0
    init_steps: int
    current_trainstep: int
    video_latent_shape: tuple[int, ...]
    video_latent_shape_sp: tuple[int, ...]
    train_fake_score_transformer_2: bool = False

    @staticmethod
    def _clone_batch_value(value: Any) -> Any:
        """Clone values in a TrainingBatch without tensor deepcopy."""
        if isinstance(value, torch.Tensor):
            # Avoid torch tensor deepcopy limitations on non-leaf tensors.
            return value.detach().clone()
        if isinstance(value, dict):
            return {k: DistillationPipeline._clone_batch_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [DistillationPipeline._clone_batch_value(v) for v in value]
        if isinstance(value, tuple):
            return tuple(DistillationPipeline._clone_batch_value(v) for v in value)
        return copy.deepcopy(value)

    def _clone_training_batch(self, batch: TrainingBatch) -> TrainingBatch:
        cloned_batch = TrainingBatch()
        for key, value in batch.__dict__.items():
            setattr(cloned_batch, key, self._clone_batch_value(value))
        return cloned_batch

    def _next_loader_batch(self) -> dict[str, Any]:
        """Return the next dataloader batch, starting a new epoch when the loader is exhausted."""
        batch = next(self.train_loader_iter, None)  # type: ignore
        if batch is None:
            self.current_epoch += 1
            self.train_loader_iter = iter(self.train_dataloader)
            batch = next(self.train_loader_iter)
        return batch

    def create_pipeline_stages(self, fastvideo_args: FastVideoArgs):
        raise RuntimeError("create_pipeline_stages should not be called for training pipeline")

    def load_modules(self, fastvideo_args: FastVideoArgs, loaded_modules: dict[str, torch.nn.Module] | None = None):
        modules = super().load_modules(fastvideo_args, loaded_modules)
        training_args = cast(TrainingArgs, fastvideo_args)

        # TODO(will): can use deepcopy instead if the model is the same
        for prefix in ("real_score", "fake_score"):
            model_path = getattr(training_args, f"{prefix}_model_path")
            if not model_path:
                raise ValueError(f"{prefix}_model_path is required for DMD distillation pipeline")
            label = prefix.replace("_", " ")
            logger.info("Loading %s transformer from: %s", label, model_path)
            training_args.override_transformer_cls_name = "WanTransformer3DModel"
            transformer = self.load_module_from_path(model_path, "transformer", training_args)
            setattr(self, f"{prefix}_transformer", transformer)
            modules[f"{prefix}_transformer"] = transformer
            try:
                transformer_2 = self.load_module_from_path(model_path, "transformer_2", training_args)
                logger.info("Loaded %s transformer_2 for MoE support", label)
                modules[f"{prefix}_transformer_2"] = transformer_2
            except Exception:
                logger.info("%s transformer_2 not found, using single transformer", label)
                transformer_2 = None
            setattr(self, f"{prefix}_transformer_2", transformer_2)

        return modules

    def _create_fake_score_optimizer(self, transformer: torch.nn.Module, training_args: TrainingArgs):
        # Use separate learning rate for fake_score_transformer if specified
        lr = training_args.fake_score_learning_rate
        if lr == 0.0:
            lr = training_args.learning_rate
        optimizer = torch.optim.AdamW(
            [p for p in transformer.parameters() if p.requires_grad],
            lr=lr,
            betas=tuple(float(x.strip()) for x in training_args.fake_score_betas.split(",")),
            weight_decay=training_args.weight_decay,
            eps=1e-8,
        )
        lr_scheduler = get_scheduler(
            training_args.fake_score_lr_scheduler,
            optimizer=optimizer,
            num_warmup_steps=training_args.lr_warmup_steps,
            num_training_steps=training_args.max_train_steps,
            num_cycles=training_args.lr_num_cycles,
            power=training_args.lr_power,
            min_lr_ratio=training_args.min_lr_ratio,
            last_epoch=self.init_steps - 1,
        )
        return optimizer, lr_scheduler

    def initialize_training_pipeline(self, training_args: TrainingArgs):
        """Initialize the distillation training pipeline with multiple models."""
        logger.info("Initializing distillation pipeline...")

        super().initialize_training_pipeline(training_args)

        self.vae = self.get_module("vae")
        self.vae.requires_grad_(False)

        self.timestep_shift = self.training_args.pipeline_config.flow_shift
        self.noise_scheduler = FlowMatchEulerDiscreteScheduler(shift=self.timestep_shift)

        if self.training_args.boundary_ratio is not None:
            self.boundary_timestep = self.training_args.boundary_ratio * self.noise_scheduler.num_train_timesteps
        else:
            self.boundary_timestep = None

        # make sure the real score transformers are not trainable
        for transformer in (self.real_score_transformer, self.real_score_transformer_2):
            if transformer is not None:
                transformer.requires_grad_(False)
                transformer.eval()

        if training_args.enable_gradient_checkpointing_type is not None:
            for name in ("fake_score_transformer", "fake_score_transformer_2", "real_score_transformer",
                         "real_score_transformer_2"):
                if getattr(self, name) is not None:
                    setattr(
                        self, name,
                        apply_activation_checkpointing(
                            getattr(self, name), checkpointing_type=training_args.enable_gradient_checkpointing_type))

        self.fake_score_optimizer, self.fake_score_lr_scheduler = self._create_fake_score_optimizer(
            self.fake_score_transformer, training_args)
        if self.fake_score_transformer_2 is not None:
            self.fake_score_optimizer_2, self.fake_score_lr_scheduler_2 = self._create_fake_score_optimizer(
                self.fake_score_transformer_2, training_args)

        logger.info("Distillation optimizers initialized: generator and fake_score")

        self.generator_update_interval = self.training_args.generator_update_interval
        logger.info("Distillation pipeline initialized with generator_update_interval=%s",
                    self.generator_update_interval)

        self.denoising_step_list = torch.tensor(self.training_args.pipeline_config.dmd_denoising_steps,
                                                dtype=torch.long,
                                                device=get_local_torch_device())

        if training_args.warp_denoising_step:  # Warp the denoising step according to the scheduler time shift
            timesteps = torch.cat((self.noise_scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32))).cuda()
            self.denoising_step_list = timesteps[1000 - self.denoising_step_list]
            logger.info("Warping denoising_step_list")

        self.denoising_step_list = self.denoising_step_list.to(get_local_torch_device())
        logger.info("Distillation generator model to %s denoising steps: %s", len(self.denoising_step_list),
                    self.denoising_step_list)
        self.num_train_timestep = self.noise_scheduler.num_train_timesteps

        self.min_timestep = int(self.training_args.min_timestep_ratio * self.num_train_timestep)
        self.max_timestep = int(self.training_args.max_timestep_ratio * self.num_train_timestep)

        self.real_score_guidance_scale = self.training_args.real_score_guidance_scale

        self.generator_ema: EMA_FSDP | None = None
        self.generator_ema_2: EMA_FSDP | None = None
        ema_enabled = (self.training_args.ema_decay is not None) and (self.training_args.ema_decay > 0.0)
        if ema_enabled and (self.training_args.ema_start_step <= 0):
            # Only eager-construct from the cold init weights when averaging starts at step 0.
            self._build_generator_emas(context="eager init, ema_start_step<=0")
        elif ema_enabled:
            # Defer construction to the lazy block in the train loop, which builds the EMA AT
            # ema_start_step from the already-trained weights. Eager-constructing here would anchor
            # the shadow to the cold init and leave it base-contaminated (blurry) on short runs.
            logger.info("Generator EMA deferred: built lazily at ema_start_step=%s from trained weights",
                        self.training_args.ema_start_step)
        else:
            logger.info("Generator EMA disabled (ema_decay <= 0.0)")

    def load_module_from_path(self, model_path: str, module_type: str, training_args: "TrainingArgs"):
        """Load a module from a specific path using the same loading logic as the pipeline."""
        logger.info("Loading %s from custom path: %s", module_type, model_path)
        # Set flag to prevent custom weight loading for teacher/critic models
        training_args._loading_teacher_critic_model = True

        try:
            from fastvideo.models.loader.component_loader import (PipelineComponentLoader)

            # Download the model if it's a Hugging Face model ID
            local_model_path = maybe_download_model(model_path)
            logger.info("Model downloaded/found at: %s", local_model_path)
            config = verify_model_config_and_directory(local_model_path)

            if module_type not in config:
                extra_module: str = getattr(self, '_extra_config_module_map', {}).get(module_type, "")
                if extra_module not in config:
                    raise ValueError(f"Module {module_type} not found in config at {local_model_path}")
                module_type = extra_module
                logger.info("Using %s for %s", extra_module, module_type)

            module_info = config[module_type]
            if module_info is None:
                raise ValueError(f"Module {module_type} has null value in config at {local_model_path}")

            transformers_or_diffusers, _ = module_info
            component_path = os.path.join(local_model_path, module_type)
            module = PipelineComponentLoader.load_module(
                module_name=module_type,
                component_model_path=component_path,
                transformers_or_diffusers=transformers_or_diffusers,
                fastvideo_args=training_args,
            )

            logger.info("Successfully loaded %s from %s", module_type, component_path)
            return module
        finally:
            # Always clean up the flag
            if hasattr(training_args, '_loading_teacher_critic_model'):
                delattr(training_args, '_loading_teacher_critic_model')

    @abstractmethod
    def initialize_validation_pipeline(self, training_args: TrainingArgs):
        """Initialize validation pipeline - must be implemented by subclasses."""
        raise NotImplementedError("Distillation pipelines must implement this method")

    def apply_ema_to_model(self, model):
        """Apply EMA weights to the model for validation or inference."""
        if model is self.transformer and self.generator_ema is not None:
            with self.generator_ema.apply_to_model(model):
                return model
        elif model is self.transformer_2 and self.generator_ema_2 is not None:
            with self.generator_ema_2.apply_to_model(model):
                return model
        return model

    def is_ema_ready(self, current_step: int | None = None):
        """Check if EMA is ready for use (after ema_start_step)."""
        if current_step is None:
            current_step = getattr(self, 'current_trainstep', 0)
        return (self.generator_ema is not None and current_step >= self.training_args.ema_start_step)

    def save_ema_weights(self, output_dir: str, step: int):
        """Save EMA weights separately for inference purposes."""
        if self.generator_ema is None and self.generator_ema_2 is None:
            logger.warning("Cannot save EMA weights: No EMA initialized")
            return

        if not self.is_ema_ready():
            logger.warning("Cannot save EMA weights: EMA not ready yet (step < ema_start_step)")
            return

        try:
            from safetensors.torch import save_file

            from fastvideo.training.training_utils import (custom_to_hf_state_dict, gather_state_dict_on_cpu_rank0)

            for ema, transformer, prefix, label in (
                (self.generator_ema, self.transformer, "ema_checkpoint", "EMA"),
                (self.generator_ema_2, self.transformer_2, "ema_2_checkpoint", "EMA_2"),
            ):
                if ema is None or transformer is None:
                    continue
                ema_save_dir = os.path.join(output_dir, f"{prefix}-{step}")
                os.makedirs(ema_save_dir, exist_ok=True)

                # Swap EMA weights into the live FSDP module in place (no deepcopy) and gather the
                # full state dict within the context; weights are restored on exit.
                with ema.apply_to_model(transformer):
                    cpu_state = gather_state_dict_on_cpu_rank0(transformer, device=None)

                if self.global_rank == 0:
                    # save as diffusers format
                    weight_path = os.path.join(ema_save_dir, "diffusion_pytorch_model.safetensors")
                    save_file(custom_to_hf_state_dict(cpu_state, transformer.reverse_param_names_mapping), weight_path)

                    config_dict = {k: v for k, v in transformer.hf_config.items() if k != "dtype"}
                    with open(os.path.join(ema_save_dir, "config.json"), "w") as f:
                        json.dump(config_dict, f, indent=4)

                    logger.info("%s weights saved to %s", label, weight_path)

        except Exception as e:
            logger.error("Failed to save EMA weights: %s", str(e))

    def get_ema_stats(self) -> dict[str, Any]:
        """Get EMA statistics for monitoring."""
        ema_enabled = self.generator_ema is not None
        ema_2_enabled = self.generator_ema_2 is not None
        return {
            "ema_enabled": ema_enabled,
            "ema_2_enabled": ema_2_enabled,
            "ema_decay": self.training_args.ema_decay if ema_enabled or ema_2_enabled else None,
            "ema_start_step": self.training_args.ema_start_step,
            "ema_ready": ema_enabled and self.is_ema_ready(),
            "ema_2_ready": ema_2_enabled and self.is_ema_ready(),
            "ema_step": self.current_trainstep,
        }

    def reset_ema(self):
        """Reset EMA to current model weights."""
        if self.generator_ema is None:
            logger.warning("Cannot reset EMA: EMA not initialized")

        for ema, transformer, label in ((self.generator_ema, self.transformer, "EMA"), (self.generator_ema_2,
                                                                                        self.transformer_2, "EMA_2")):
            if ema is None:
                continue
            logger.info("Resetting %s to current model weights", label)
            ema.update(transformer)
            # Force update to current weights by setting decay to 0 temporarily
            original_decay = ema.decay
            ema.decay = 0.0
            ema.update(transformer)
            ema.decay = original_decay
            logger.info("%s reset completed", label)

    def _get_real_score_transformer(self, timestep: torch.Tensor):
        """Get the low noise expert (transformer_2) below the boundary timestep, else the high noise expert."""
        if (self.real_score_transformer_2 is not None and self.boundary_timestep is not None
                and timestep.item() < self.boundary_timestep):
            return self.real_score_transformer_2
        return self.real_score_transformer

    def _get_fake_score_transformer(self, timestep: torch.Tensor):
        """Same as _get_real_score_transformer; also record which expert is being trained."""
        self.train_fake_score_transformer_2 = (self.fake_score_transformer_2 is not None
                                               and self.boundary_timestep is not None
                                               and timestep.item() < self.boundary_timestep)
        return self.fake_score_transformer_2 if self.train_fake_score_transformer_2 else self.fake_score_transformer

    def _build_distill_input_kwargs(self, noise_input: torch.Tensor, timestep: torch.Tensor,
                                    text_dict: dict[str, torch.Tensor] | None,
                                    training_batch: TrainingBatch) -> TrainingBatch:
        if text_dict is None:
            raise ValueError("text_dict cannot be None for distillation pipeline")

        training_batch.input_kwargs = {
            "hidden_states": noise_input.permute(0, 2, 1, 3, 4),
            "encoder_hidden_states": text_dict["encoder_hidden_states"],
            "encoder_attention_mask": text_dict["encoder_attention_mask"],
            "timestep": timestep,
            "return_dict": False,
        }

        return training_batch

    def _pred_noise_to_video(self, pred_noise: torch.Tensor, noisy_latent: torch.Tensor,
                             timestep: torch.Tensor) -> torch.Tensor:
        """Convert a [B, T, C, H, W] noise prediction into the clean video latent."""
        return pred_noise_to_pred_video(pred_noise=pred_noise.flatten(0, 1),
                                        noise_input_latent=noisy_latent.flatten(0, 1),
                                        timestep=timestep,
                                        scheduler=self.noise_scheduler).unflatten(0, pred_noise.shape[:2])

    def _predict_video(self, transformer: torch.nn.Module, noisy_latent: torch.Tensor, timestep: torch.Tensor,
                       text_dict: dict[str, torch.Tensor] | None, training_batch: TrainingBatch) -> torch.Tensor:
        training_batch = self._build_distill_input_kwargs(noisy_latent, timestep, text_dict, training_batch)
        pred_noise = transformer(**training_batch.input_kwargs).permute(0, 2, 1, 3, 4)
        return self._pred_noise_to_video(pred_noise, noisy_latent, timestep)

    def _sample_score_timestep(self) -> torch.Tensor:
        """Sample the shifted, clamped timestep at which the score models are evaluated."""
        timestep = torch.randint(0, self.num_train_timestep, [1], device=self.device, dtype=torch.long)
        timestep = shift_timestep(timestep, self.timestep_shift, self.num_train_timestep)  # type: ignore
        return timestep.clamp(self.min_timestep, self.max_timestep)

    def _generator_forward(self, training_batch: TrainingBatch) -> torch.Tensor:
        latents = training_batch.latents
        index = torch.randint(0, len(self.denoising_step_list), [1], device=self.device, dtype=torch.long)
        timestep = self.denoising_step_list[index]
        training_batch.dmd_latent_vis_dict["generator_timestep"] = timestep

        noise = torch.randn(self.video_latent_shape, device=self.device, dtype=latents.dtype)
        noisy_latent = self.noise_scheduler.add_noise(latents.flatten(0, 1), noise.flatten(0, 1),
                                                      timestep).unflatten(0, (1, latents.shape[1]))
        return self._predict_video(self.transformer, noisy_latent, timestep, training_batch.conditional_dict,
                                   training_batch)

    def _generator_multi_step_simulation_forward(self, training_batch: TrainingBatch) -> torch.Tensor:
        """Forward pass through student transformer matching inference procedure."""
        dtype = training_batch.latents.dtype
        text_dict = training_batch.conditional_dict

        # Step 1: Randomly sample a target timestep index from denoising_step_list
        target_timestep_idx = torch.randint(0, len(self.denoising_step_list), [1], device=self.device, dtype=torch.long)
        target_timestep = self.denoising_step_list[target_timestep_idx]

        # Step 2: Simulate the multi-step inference process, starting from pure noise like in inference.
        # noisy_inputs[k] is the student input at step k: pure noise for k = 0, otherwise the result of
        # k denoising steps plus noise at the level of step k.
        noisy_latent = torch.randn(self.video_latent_shape, device=self.device, dtype=dtype)
        noisy_inputs = [noisy_latent]
        with torch.no_grad():
            for current_timestep, next_timestep in zip(self.denoising_step_list[:-1],
                                                       self.denoising_step_list[1:],
                                                       strict=True):
                ones = torch.ones(1, device=self.device, dtype=torch.long)
                pred_clean = self._predict_video(self.transformer, noisy_latent, current_timestep * ones, text_dict,
                                                 training_batch)
                noise = torch.randn(self.video_latent_shape, device=self.device, dtype=pred_clean.dtype)
                noisy_latent = self.noise_scheduler.add_noise(pred_clean.flatten(0, 1), noise.flatten(0, 1),
                                                              next_timestep * ones).unflatten(0, pred_clean.shape[:2])
                noisy_inputs.append(noisy_latent)

        # Step 3: Final student prediction at the target timestep (this is what we train on)
        pred_video = self._predict_video(self.transformer, noisy_inputs[int(target_timestep_idx.item())],
                                         target_timestep, text_dict, training_batch)
        training_batch.dmd_latent_vis_dict["generator_timestep"] = target_timestep.float().detach()
        return pred_video

    def _dmd_forward(self, generator_pred_video: torch.Tensor, training_batch: TrainingBatch) -> torch.Tensor:
        """Compute DMD (Diffusion Model Distillation) loss."""
        original_latent = generator_pred_video
        with torch.no_grad():
            timestep = self._sample_score_timestep()
            noise = torch.randn(self.video_latent_shape, device=self.device, dtype=original_latent.dtype)
            noisy_latent = self.noise_scheduler.add_noise(original_latent.flatten(0, 1), noise.flatten(0, 1),
                                                          timestep).detach().unflatten(
                                                              0, (1, original_latent.shape[1]))

            faker_score_pred_video = self._predict_video(self._get_fake_score_transformer(timestep), noisy_latent,
                                                         timestep, training_batch.conditional_dict, training_batch)

            # Use the same teacher for the conditional and unconditional forward
            real_score_transformer = self._get_real_score_transformer(timestep)
            pred_real_video_cond = self._predict_video(real_score_transformer, noisy_latent, timestep,
                                                       training_batch.conditional_dict, training_batch)
            pred_real_video_uncond = self._predict_video(real_score_transformer, noisy_latent, timestep,
                                                         training_batch.unconditional_dict, training_batch)

            # CFG on the real-score teacher. Uses the DMD2 parameterization
            # x_cond + w * (x_cond - x_uncond), which is offset by 1 from the
            # Ho & Salimans form x_uncond + w * (x_cond - x_uncond):
            # w=0 -> cond, w=-1 -> uncond, w_standard = w + 1.
            real_score_pred_video = pred_real_video_cond + (pred_real_video_cond -
                                                            pred_real_video_uncond) * self.real_score_guidance_scale

        return self._dmd_loss(original_latent, real_score_pred_video, faker_score_pred_video, timestep, training_batch)

    @staticmethod
    def _dmd_loss(original_latent: torch.Tensor, real_score_pred_video: torch.Tensor,
                  faker_score_pred_video: torch.Tensor, timestep: torch.Tensor,
                  training_batch: TrainingBatch) -> torch.Tensor:
        """Turn the score difference into a loss and record the latents to visualize."""
        with torch.no_grad():
            grad = (faker_score_pred_video - real_score_pred_video) / torch.abs(original_latent -
                                                                                real_score_pred_video).mean()
            grad = torch.nan_to_num(grad)

        dmd_loss = 0.5 * F.mse_loss(original_latent.float(), (original_latent.float() - grad.float()).detach())

        training_batch.dmd_latent_vis_dict.update({
            "training_batch_dmd_fwd_clean_latent": training_batch.latents,
            "generator_pred_video": original_latent.detach(),
            "real_score_pred_video": real_score_pred_video.detach(),
            "faker_score_pred_video": faker_score_pred_video.detach(),
            "dmd_timestep": timestep.detach(),
        })

        return dmd_loss

    def _run_generator(self, training_batch: TrainingBatch) -> torch.Tensor:
        if self.training_args.simulate_generator_forward:
            return self._generator_multi_step_simulation_forward(training_batch)
        return self._generator_forward(training_batch)

    def faker_score_forward(self, training_batch: TrainingBatch) -> tuple[TrainingBatch, torch.Tensor]:
        with torch.no_grad(), set_forward_context(current_timestep=training_batch.timesteps,
                                                  attn_metadata=training_batch.attn_metadata_vsa):
            generator_pred_video = self._run_generator(training_batch)

        fake_score_timestep = self._sample_score_timestep()
        fake_score_noise = torch.randn(self.video_latent_shape, device=self.device, dtype=generator_pred_video.dtype)
        noisy_generator_pred_video = self.noise_scheduler.add_noise(generator_pred_video.flatten(0, 1),
                                                                    fake_score_noise.flatten(0, 1),
                                                                    fake_score_timestep).unflatten(
                                                                        0, (1, generator_pred_video.shape[1]))

        with set_forward_context(current_timestep=training_batch.timesteps, attn_metadata=training_batch.attn_metadata):
            training_batch = self._build_distill_input_kwargs(noisy_generator_pred_video, fake_score_timestep,
                                                              training_batch.conditional_dict, training_batch)
            fake_score_transformer = self._get_fake_score_transformer(fake_score_timestep)
            fake_score_pred_noise = fake_score_transformer(**training_batch.input_kwargs).permute(0, 2, 1, 3, 4)

        return self._fake_score_loss(fake_score_pred_noise, fake_score_noise, generator_pred_video, fake_score_timestep,
                                     training_batch)

    @staticmethod
    def _fake_score_loss(fake_score_pred_noise: torch.Tensor, fake_score_noise: torch.Tensor,
                         generator_pred_video: torch.Tensor, fake_score_timestep: torch.Tensor,
                         training_batch: TrainingBatch) -> tuple[TrainingBatch, torch.Tensor]:
        """Flow matching loss between noise and generator output; record the latents to visualize."""
        target = fake_score_noise - generator_pred_video
        flow_matching_loss = torch.mean((fake_score_pred_noise - target)**2)

        training_batch.fake_score_latent_vis_dict = {
            "training_batch_fakerscore_fwd_clean_latent": training_batch.latents,
            "generator_pred_video": generator_pred_video,
            "fake_score_timestep": fake_score_timestep,
        }

        return training_batch, flow_matching_loss

    def _clip_model_grad_norm_(self, training_batch: TrainingBatch, transformer) -> TrainingBatch:
        max_grad_norm = self.training_args.max_grad_norm
        training_batch.grad_norm = 0.0
        if max_grad_norm is not None:
            grad_norm = clip_grad_norm_while_handling_failing_dtensor_cases(list(transformer.parameters()),
                                                                            max_grad_norm,
                                                                            foreach=None)
            if grad_norm is not None:
                assert torch.isfinite(grad_norm), (f"grad_norm is not finite: {grad_norm}")
                training_batch.grad_norm = grad_norm.item()
        return training_batch

    def _prepare_dit_inputs(self, training_batch: TrainingBatch) -> TrainingBatch:
        super()._prepare_dit_inputs(training_batch)
        training_batch.conditional_dict = {
            "encoder_hidden_states": training_batch.encoder_hidden_states,
            "encoder_attention_mask": training_batch.encoder_attention_mask,
        }
        if getattr(self, "negative_prompt_embeds", None) is not None:
            training_batch.unconditional_dict = {
                "encoder_hidden_states": self.negative_prompt_embeds,
                "encoder_attention_mask": self.negative_prompt_attention_mask,
            }

        training_batch.dmd_latent_vis_dict = {}
        training_batch.fake_score_latent_vis_dict = {}

        training_batch.raw_latent_shape = training_batch.latents.shape
        training_batch.latents = training_batch.latents.permute(0, 2, 1, 3, 4)
        self.video_latent_shape = training_batch.latents.shape
        self.video_latent_shape_sp = training_batch.latents.shape

        return training_batch

    def _latent_shape(self, batch_size: int) -> tuple[int, ...]:
        """Shape [B, C, T, H, W] of the latents for the configured video size."""
        vae_config = self.training_args.pipeline_config.vae_config.arch_config
        spatial_compression_ratio = vae_config.spatial_compression_ratio
        return (batch_size, vae_config.z_dim, self.training_args.num_latent_t,
                self.training_args.num_height // spatial_compression_ratio,
                self.training_args.num_width // spatial_compression_ratio)

    def _get_next_batch(self, training_batch: TrainingBatch) -> TrainingBatch:
        with self.tracker.timed("timing/get_next_batch"):
            batch = self._next_loader_batch()
            device = get_local_torch_device()
            dtype = torch.bfloat16

            if self.training_args.simulate_generator_forward:
                training_batch.latents = torch.zeros(self._latent_shape(batch['text_embedding'].shape[0]),
                                                     device=device,
                                                     dtype=dtype)
            else:
                if 'vae_latent' not in batch:
                    raise ValueError("vae_latent not found in batch and simulate_generator_forward is False")
                latents = batch['vae_latent'][:, :, :self.training_args.num_latent_t]
                training_batch.latents = latents.to(device, dtype=dtype)

            training_batch.encoder_hidden_states = batch['text_embedding'].to(device, dtype=dtype)
            training_batch.encoder_attention_mask = batch['text_attention_mask'].to(device, dtype=dtype)
            training_batch.infos = batch['info_list']
        return training_batch

    def _collect_batches(self, training_batch: TrainingBatch, num_batches: int) -> list[TrainingBatch]:
        """Collect N batches for gradient accumulation."""
        batches = []
        for _ in range(num_batches):
            batch = self._get_next_batch(training_batch)
            batch = self._normalize_dit_input(batch)
            batch = self._prepare_dit_inputs(batch)
            batch = self._build_attention_metadata(batch)
            batch.attn_metadata_vsa = copy.deepcopy(batch.attn_metadata)
            if batch.attn_metadata is not None:
                batch.attn_metadata.VSA_sparsity = 0.0  # type: ignore
            batches.append(batch)
        return batches

    def _average_loss(self, loss: float) -> float:
        """Average a scalar loss over all ranks."""
        avg_loss = torch.tensor(loss, device=self.device)
        get_world_group().all_reduce(avg_loss, op=torch.distributed.ReduceOp.AVG)
        return avg_loss.item()

    def _step_fake_score(self, training_batch: TrainingBatch) -> None:
        """Clip and step the fake score expert that is currently training."""
        if self.train_fake_score_transformer_2 and self.fake_score_transformer_2 is not None:
            self._clip_model_grad_norm_(training_batch, self.fake_score_transformer_2)
            self.fake_score_optimizer_2.step()
            self.fake_score_lr_scheduler_2.step()
        else:
            self._clip_model_grad_norm_(training_batch, self.fake_score_transformer)
            self.fake_score_optimizer.step()
            self.fake_score_lr_scheduler.step()

    def _zero_fake_score_grad(self) -> None:
        self.fake_score_optimizer.zero_grad(set_to_none=True)
        if self.fake_score_transformer_2 is not None:
            self.fake_score_optimizer_2.zero_grad(set_to_none=True)

    def train_one_step(self, training_batch: TrainingBatch) -> TrainingBatch:
        gradient_accumulation_steps = getattr(self.training_args, 'gradient_accumulation_steps', 1)
        batches = self._collect_batches(training_batch, gradient_accumulation_steps)

        self.optimizer.zero_grad(set_to_none=True)
        dmd_latent_vis_dict = {}
        if (self.current_trainstep % self.generator_update_interval == 0):
            total_dmd_loss = 0.0
            for batch in batches:
                batch_gen = self._clone_training_batch(batch)

                with set_forward_context(current_timestep=batch_gen.timesteps,
                                         attn_metadata=batch_gen.attn_metadata_vsa):
                    generator_pred_video = self._run_generator(batch_gen)

                with set_forward_context(current_timestep=batch_gen.timesteps, attn_metadata=batch_gen.attn_metadata):
                    dmd_loss = self._dmd_forward(generator_pred_video=generator_pred_video, training_batch=batch_gen)

                with set_forward_context(current_timestep=batch_gen.timesteps,
                                         attn_metadata=batch_gen.attn_metadata_vsa):
                    (dmd_loss / gradient_accumulation_steps).backward()
                total_dmd_loss += dmd_loss.detach().item()

            self._clip_model_grad_norm_(batch_gen, self.transformer)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

            if self.generator_ema is not None:
                self.generator_ema.update(self.transformer)
            if self.generator_ema_2 is not None:
                self.generator_ema_2.update(self.transformer_2)

            training_batch.generator_loss = self._average_loss(total_dmd_loss / gradient_accumulation_steps)
            dmd_latent_vis_dict = batch_gen.dmd_latent_vis_dict
        else:
            training_batch.generator_loss = 0.0

        self._zero_fake_score_grad()
        total_fake_score_loss = 0.0
        for batch in batches:
            batch_fake = self._clone_training_batch(batch)
            batch_fake, fake_score_loss = self.faker_score_forward(batch_fake)
            with set_forward_context(current_timestep=batch_fake.timesteps, attn_metadata=batch_fake.attn_metadata):
                (fake_score_loss / gradient_accumulation_steps).backward()
            total_fake_score_loss += fake_score_loss.detach().item()
        self._step_fake_score(batch_fake)
        self.lr_scheduler.step()
        self._zero_fake_score_grad()

        training_batch.fake_score_loss = self._average_loss(total_fake_score_loss / gradient_accumulation_steps)
        training_batch.dmd_latent_vis_dict = dmd_latent_vis_dict
        training_batch.fake_score_latent_vis_dict = batch_fake.fake_score_latent_vis_dict

        training_batch.total_loss = training_batch.generator_loss + training_batch.fake_score_loss
        return training_batch

    def _build_generator_emas(self, context: str = "") -> None:
        # Idempotently construct whichever generator EMA shadows are missing, per-expert and
        # decoupled. Safe to call repeatedly; no-op once both exist or when EMA is disabled.
        decay = self.training_args.ema_decay
        if decay is None or decay <= 0.0:
            return
        suffix = f" [{context}]" if context else ""
        for name, transformer, label in (("generator_ema", self.transformer, "EMA"), ("generator_ema_2",
                                                                                      self.transformer_2, "EMA_2")):
            if transformer is not None and getattr(self, name) is None:
                setattr(self, name, EMA_FSDP(transformer, decay=decay))
                logger.info("Built generator %s (decay=%s)%s", label, decay, suffix)

    def _build_deferred_ema_for_resume(self) -> None:
        # Build a deferred EMA before checkpoint load only when a saved shard exists, so the
        # shadow reloads instead of being skipped and rebuilt fresh. Gating on shard existence
        # matters: building when none exists would reintroduce cold-init contamination.
        decay = self.training_args.ema_decay
        if decay is None or decay <= 0.0:
            return

        ema_shard_dir = os.path.join(self.training_args.resume_from_checkpoint, "ema_local_shard")
        for name, transformer, label in (("generator_ema", self.transformer, "EMA"), ("generator_ema_2",
                                                                                      self.transformer_2, "EMA_2")):
            shard_path = os.path.join(ema_shard_dir, f"{name}_rank{self.global_rank}.pt")
            if transformer is not None and getattr(self, name) is None and os.path.exists(shard_path):
                setattr(self, name, EMA_FSDP(transformer, decay=decay))
                logger.info("Pre-built generator %s for resume from existing shard", label)

    def _moe_checkpoint_kwargs(self) -> dict[str, Any]:
        """Second-expert (MoE) states for save/load_distillation_checkpoint."""
        return {
            "generator_transformer_2": getattr(self, 'transformer_2', None),
            "real_score_transformer_2": getattr(self, 'real_score_transformer_2', None),
            "fake_score_transformer_2": getattr(self, 'fake_score_transformer_2', None),
            "generator_optimizer_2": getattr(self, 'optimizer_2', None),
            "fake_score_optimizer_2": getattr(self, 'fake_score_optimizer_2', None),
            "generator_scheduler_2": getattr(self, 'lr_scheduler_2', None),
            "fake_score_scheduler_2": getattr(self, 'fake_score_lr_scheduler_2', None),
            "generator_ema_2": getattr(self, 'generator_ema_2', None),
        }

    def _save_training_state(self, step: int) -> None:
        save_distillation_checkpoint(self.transformer, self.fake_score_transformer, self.global_rank,
                                     self.training_args.output_dir, step, self.optimizer, self.fake_score_optimizer,
                                     self.train_dataloader, self.lr_scheduler, self.fake_score_lr_scheduler,
                                     self.noise_random_generator, self.generator_ema, **self._moe_checkpoint_kwargs())

    def _resume_from_checkpoint(self) -> None:
        """Resume training from checkpoint with distillation models."""

        logger.info("Loading distillation checkpoint from %s", self.training_args.resume_from_checkpoint)

        self._build_deferred_ema_for_resume()

        resumed_step = load_distillation_checkpoint(
            self.transformer,
            self.fake_score_transformer,
            self.global_rank,
            self.training_args.resume_from_checkpoint,
            self.optimizer,
            self.fake_score_optimizer,
            self.train_dataloader,
            self.lr_scheduler,
            self.fake_score_lr_scheduler,
            self.noise_random_generator,
            self.generator_ema,
            **self._moe_checkpoint_kwargs(),
        )

        if resumed_step > 0:
            self.init_steps = resumed_step
            logger.info("Successfully resumed from step %s", resumed_step)
        else:
            logger.warning("Failed to load checkpoint, starting from step 0")
            self.init_steps = -1

    def _log_training_info(self) -> None:
        """Log distillation-specific training information."""
        # First call parent class method to get basic training info
        super()._log_training_info()

        # Then add distillation-specific information
        logger.info("Distillation-specific settings:")
        logger.info("  Generator update ratio: %s", self.generator_update_interval)
        assert isinstance(self.training_args, TrainingArgs)
        logger.info("  Max gradient norm: %s", self.training_args.max_grad_norm)

        for prefix, label in (("real_score", "Real score"), ("fake_score", "Fake score")):
            transformer = getattr(self, f"{prefix}_transformer")
            transformer_2 = getattr(self, f"{prefix}_transformer_2")
            logger.info("  %s transformer (high noise expert) parameters: %s B", label,
                        sum(p.numel() for p in transformer.parameters()) / 1e9)
            if transformer_2 is not None:
                logger.info("  %s transformer_2 (low noise expert) parameters: %s B", label,
                            sum(p.numel() for p in transformer_2.parameters()) / 1e9)
                logger.info("  %s MoE enabled with boundary_timestep: %s", label, self.boundary_timestep)

        if self.generator_ema is not None:
            logger.info("  Generator EMA enabled with decay: %s", self.training_args.ema_decay)
            logger.info("  Generator EMA start step: %s", self.training_args.ema_start_step)
        else:
            logger.info("  Generator EMA disabled")

        if self.generator_ema is not None:
            logger.info("  Generator EMA enabled with decay: %s", self.training_args.ema_decay)
            logger.info("  Generator EMA start step: %s", self.training_args.ema_start_step)
        else:
            logger.info("  Generator EMA disabled")

    def _run_validation_prompts(self, validation_dataloader: DataLoader, sampling_param: SamplingParam, training_args,
                                num_inference_steps: int) -> tuple[list[Any], list[str], list[Any], list[Any]]:
        """Run every validation prompt; return the videos, captions, audios and audio sample rates.

        A separate method so that the last GPU batch is released before _log_validation empties the cache.
        """
        videos: list[list[np.ndarray]] = []
        captions: list[str] = []
        audios: list[Any] = []
        audio_sample_rates: list[Any] = []
        for validation_batch in validation_dataloader:
            batch = self._prepare_validation_batch(sampling_param, training_args, validation_batch, num_inference_steps)

            batch_negative = ForwardBatch(
                data_type="video",
                prompt=batch.negative_prompt,
                prompt_embeds=[],
                prompt_attention_mask=[],
            )
            result_batch = self.validation_pipeline.prompt_encoding_stage(  # type: ignore
                batch_negative, training_args)
            self.negative_prompt_embeds = result_batch.prompt_embeds[0]
            self.negative_prompt_attention_mask = result_batch.prompt_attention_mask[0]

            logger.info("rank: %s: rank_in_sp_group: %s, batch.prompt: %s",
                        self.global_rank,
                        self.rank_in_sp_group,
                        batch.prompt,
                        local_main_process_only=False)

            assert batch.prompt is not None and isinstance(batch.prompt, str)
            captions.append(batch.prompt)

            output_batch = self.validation_pipeline.forward(batch, training_args)
            samples = output_batch.output.cpu()
            if self.rank_in_sp_group != 0:
                continue

            frames = []
            for x in rearrange(samples, "b c t h w -> t b c h w"):
                x = torchvision.utils.make_grid(x, nrow=6)
                frames.append(pixels_to_uint8(x.permute(1, 2, 0).squeeze(-1)).numpy())
            videos.append(frames)
            audios.append(output_batch.extra.get("audio"))
            audio_sample_rates.append(output_batch.extra.get("audio_sample_rate"))
        return videos, captions, audios, audio_sample_rates

    @torch.no_grad()
    def _log_validation(self, transformer, training_args, global_step) -> None:
        training_args.inference_mode = True
        training_args.dit_cpu_offload = True
        if not training_args.log_validation:
            return
        if self.validation_pipeline is None:
            raise ValueError("Validation pipeline is not set")

        logger.info("Starting validation")
        sampling_param = SamplingParam.from_pretrained(training_args.model_path)
        logger.info("Using validation seed: %s", self.seed)

        # Prepare validation prompts
        logger.info('rank: %s: fastvideo_args.validation_dataset_file: %s',
                    self.global_rank,
                    training_args.validation_dataset_file,
                    local_main_process_only=False)
        validation_dataset = ValidationDataset(training_args.validation_dataset_file)
        validation_dataloader = DataLoader(validation_dataset, batch_size=None, num_workers=0)

        transformer_2 = getattr(self, 'transformer_2', None)
        transformer.eval()
        if transformer_2 is not None:
            transformer_2.eval()

        # Optionally use EMA model for validation if available and ready
        ema_context: contextlib.AbstractContextManager = contextlib.nullcontext()
        ema_2_context: contextlib.AbstractContextManager = contextlib.nullcontext()
        if self.training_args.use_ema and self.is_ema_ready(global_step):
            logger.info("Using EMA model for validation")
            if self.generator_ema is not None:
                ema_context = self.generator_ema.apply_to_model(self.transformer)
            if transformer_2 is not None and self.generator_ema_2 is not None:
                ema_2_context = self.generator_ema_2.apply_to_model(transformer_2)
                logger.info("Using EMA_2 model for transformer_2 validation")

        validation_steps = [int(step) for step in training_args.validation_sampling_steps.split(",")]
        world_group = get_world_group()
        num_sp_groups = world_group.world_size // self.sp_group.world_size
        for num_inference_steps in validation_steps:
            if num_inference_steps <= 0:
                continue
            logger.info("rank: %s: num_inference_steps: %s",
                        self.global_rank,
                        num_inference_steps,
                        local_main_process_only=False)
            with ema_context, ema_2_context:
                results = self._run_validation_prompts(validation_dataloader, sampling_param, training_args,
                                                       num_inference_steps)

            # Only sp_group leaders (rank_in_sp_group == 0) need to send their
            # results to global rank 0
            if self.rank_in_sp_group != 0:
                continue
            if self.global_rank != 0:
                for items in results:
                    world_group.send_object(items, dst=0)
                continue

            # Global rank 0 collects results from all sp_group leaders
            for sp_group_idx in range(1, num_sp_groups):
                src_rank = sp_group_idx * self.sp_world_size  # Global rank of other sp_group leaders
                for items in results:
                    items.extend(world_group.recv_object(src=src_rank))
            videos, captions, audios, audio_sample_rates = results

            video_filenames = []
            for i, (video, audio, audio_sample_rate) in enumerate(zip(videos, audios, audio_sample_rates, strict=True)):
                os.makedirs(training_args.output_dir, exist_ok=True)
                filename = os.path.join(
                    training_args.output_dir,
                    f"validation_step_{global_step}_inference_steps_{num_inference_steps}_video_{i}.mp4")
                imageio.mimsave(filename, video, fps=sampling_param.fps)
                if (audio is not None and audio_sample_rate is not None
                        and not self._mux_audio(filename, audio, audio_sample_rate)):
                    logger.warning("Audio mux failed for validation video %s; saved video without audio.", filename)
                video_filenames.append(filename)

            artifacts = []
            for filename, caption in zip(video_filenames, captions, strict=True):
                video_artifact = self.tracker.video(filename, caption=caption, fps=sampling_param.fps)
                if video_artifact is not None:
                    artifacts.append(video_artifact)
            if artifacts:
                self.tracker.log_artifacts({f"validation_videos_{num_inference_steps}_steps": artifacts}, global_step)

        # Set both transformers back to train mode
        transformer.train()
        if transformer_2 is not None:
            transformer_2.train()
        gc.collect()
        torch.cuda.empty_cache()

    def _unscale_vae_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Undo the VAE scaling and shift factors, for the factors this VAE has."""
        scaling_factor = getattr(self.vae, "scaling_factor", None)
        if isinstance(scaling_factor, torch.Tensor):
            scaling_factor = scaling_factor.to(latents.device, latents.dtype)
        if scaling_factor is not None:
            latents = latents / scaling_factor

        shift_factor = getattr(self.vae, "shift_factor", None)
        if isinstance(shift_factor, torch.Tensor):
            shift_factor = shift_factor.to(latents.device, latents.dtype)
        if shift_factor is not None:
            latents = latents + shift_factor
        return latents

    def _latents_to_video_artifact(self, latents: torch.Tensor) -> Any | None:
        """Decode scaled VAE latents into a tracker video."""
        latents = self._unscale_vae_latents(latents)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            video = self.vae.decode(latents)
        video = (video / 2 + 0.5).clamp(0, 1).cpu().float().permute(0, 2, 1, 3, 4)
        return self.tracker.video((video * 255).numpy().astype(np.uint8), fps=24,
                                  format="mp4")  # change to 16 for Wan2.1

    def visualize_intermediate_latents(self, training_batch: TrainingBatch, training_args: TrainingArgs, step: int):
        """Add visualization data to tracker logging and save frames to disk."""
        dmd_latents_vis_dict = training_batch.dmd_latent_vis_dict
        latents_to_log = {}
        # The generator video is only logged for VAEs with a shift factor.
        if getattr(self.vae, "shift_factor", None) is not None:
            latents_to_log["generator_pred_video"] = training_batch.fake_score_latent_vis_dict["generator_pred_video"]
        if 'generator_pred_video' in dmd_latents_vis_dict:
            for latent_key in ('faker_score_pred_video', 'real_score_pred_video'):
                latents_to_log[latent_key] = dmd_latents_vis_dict[latent_key]

        # Most training paths store latents as [B, C, T, H, W]. Older
        # visualization code permuted to [B, T, C, H, W] for WAN-like VAEs.
        # LTX2 VAE expects [B, C, T, H, W], so keep native layout there.
        keep_layout = hasattr(self.vae, "TIME_SCALE") and hasattr(self.vae, "SPATIAL_SCALE")

        tracker_loss_dict: dict[str, Any] = {}
        for latent_key, latents in latents_to_log.items():
            video_artifact = self._latents_to_video_artifact(latents if keep_layout else latents.permute(0, 2, 1, 3, 4))
            if video_artifact is not None:
                tracker_loss_dict[latent_key] = video_artifact

        if self.global_rank == 0 and tracker_loss_dict:
            self.tracker.log_artifacts(tracker_loss_dict, step)

    def _seed_training(self, generator_seed_offset: int, log_sp_group_seed: bool = False) -> None:
        """Seed the global RNGs and create the noise and validation generators."""
        assert self.training_args.seed is not None, "seed must be set"
        seed = self.training_args.seed

        # Set the same seed within each SP group to ensure reproducibility
        rank_offset = self.global_rank // self.sp_world_size if self.sp_world_size > 1 else self.global_rank
        set_random_seed(seed + rank_offset)
        if log_sp_group_seed and self.sp_world_size > 1:
            logger.info("Rank %s: Using SP group seed %s", self.global_rank, seed + rank_offset)

        generator_seed = self.seed + generator_seed_offset
        self.noise_random_generator = torch.Generator(device="cpu").manual_seed(generator_seed)
        self.noise_gen_cuda = torch.Generator(device="cuda").manual_seed(generator_seed)
        self.validation_random_generator = torch.Generator(device="cpu").manual_seed(generator_seed)
        logger.info("Initialized random seeds with seed: %s", seed + generator_seed_offset)

    def train(self) -> None:
        """Main training loop with distillation-specific logging."""
        self._seed_training(generator_seed_offset=self.global_rank, log_sp_group_seed=True)
        self._run_training_loop(generator_update_interval=self.generator_update_interval,
                                periodic_gc=True,
                                visualize_on_rank0_only=False)

    def _run_training_loop(self, *, generator_update_interval: int, periodic_gc: bool,
                           visualize_on_rank0_only: bool) -> None:
        # Initialize current_trainstep for EMA ready checks
        #TODO: check if needed
        self.current_trainstep = self.init_steps

        # Resume from checkpoint if specified (this will restore random states)
        if self.training_args.resume_from_checkpoint:
            self._resume_from_checkpoint()
            logger.info("Resumed from checkpoint, random states restored")
        else:
            logger.info("Starting training from scratch")

        self.train_loader_iter = iter(self.train_dataloader)

        step_times: deque[float] = deque(maxlen=100)

        self._log_training_info()
        self._log_validation(self.transformer, self.training_args, self.init_steps)

        progress_bar = tqdm(
            range(0, self.training_args.max_train_steps),
            initial=self.init_steps,
            desc="Steps",
            disable=self.local_rank > 0,
        )

        use_vsa = vsa_available and envs.FASTVIDEO_ATTENTION_BACKEND.get() == "VIDEO_SPARSE_ATTN"
        for step in range(self.init_steps + 1, self.training_args.max_train_steps + 1):
            if periodic_gc and step % 5 == 0:
                gc.collect()
                torch.cuda.empty_cache()
            start_time = time.perf_counter()
            current_vsa_sparsity = 0.0
            if use_vsa:
                current_vsa_sparsity = self.training_args.VSA_sparsity
                vsa_decay_rate = self.training_args.VSA_decay_rate
                vsa_decay_interval_steps = self.training_args.VSA_decay_interval_steps
                if vsa_decay_interval_steps > 1:
                    current_decay_times = min(step // vsa_decay_interval_steps, current_vsa_sparsity // vsa_decay_rate)
                    current_vsa_sparsity = current_decay_times * vsa_decay_rate

            training_batch = TrainingBatch()
            self.current_trainstep = step
            training_batch.current_vsa_sparsity = current_vsa_sparsity

            if step >= self.training_args.ema_start_step:
                self._build_generator_emas(context=f"lazy @ step {step}")

            with torch.autocast("cuda", dtype=torch.bfloat16):
                training_batch = self.train_one_step(training_batch)

            step_time = time.perf_counter() - start_time
            step_times.append(step_time)

            progress_bar.set_postfix({
                "total_loss": f"{training_batch.total_loss:.4f}",
                "generator_loss": f"{training_batch.generator_loss:.4f}",
                "fake_score_loss": f"{training_batch.fake_score_loss:.4f}",
                "step_time": f"{step_time:.2f}s",
                "grad_norm": training_batch.grad_norm,
                "ema": "✓" if (self.generator_ema is not None and self.is_ema_ready()) else "✗",
                "ema2": "✓" if (self.generator_ema_2 is not None and self.is_ema_ready()) else "✗",
            })
            progress_bar.update(1)

            validate = self.training_args.log_validation and step % self.training_args.validation_steps == 0
            visualize = validate and self.training_args.log_visualization

            if self.global_rank == 0:
                log_data = {
                    "train_total_loss": training_batch.total_loss,
                    "train_fake_score_loss": training_batch.fake_score_loss,
                    "learning_rate": self.lr_scheduler.get_last_lr()[0],
                    "fake_score_learning_rate": self.fake_score_lr_scheduler.get_last_lr()[0],
                    "step_time": step_time,
                    "avg_step_time": sum(step_times) / len(step_times),
                    "grad_norm": training_batch.grad_norm,
                }
                # Only log generator loss when generator is actually trained
                if (step % generator_update_interval == 0):
                    log_data["train_generator_loss"] = training_batch.generator_loss
                if use_vsa:
                    log_data["VSA_train_sparsity"] = current_vsa_sparsity
                log_data.update(self.get_ema_stats())
                if training_batch.dmd_latent_vis_dict:
                    for key in ("generator_timestep", "dmd_timestep"):
                        log_data[key] = training_batch.dmd_latent_vis_dict[key].item()
                log_data["fake_score_timestep"] = training_batch.fake_score_latent_vis_dict["fake_score_timestep"].item(
                )

                self.tracker.log(log_data, step)

                if visualize and visualize_on_rank0_only:
                    self.visualize_intermediate_latents(training_batch, self.training_args, step)

            # Save training state checkpoint (for resuming training)
            if (self.training_args.training_state_checkpointing_steps > 0
                    and step % self.training_args.training_state_checkpointing_steps == 0):
                print("rank", self.global_rank, "save training state checkpoint at step", step)
                self._save_training_state(step)

                if self.transformer:
                    self.transformer.train()
                self.sp_group.barrier()

            # Save weight-only checkpoint
            if (self.training_args.weight_only_checkpointing_steps > 0
                    and step % self.training_args.weight_only_checkpointing_steps == 0):
                print("rank", self.global_rank, "save weight-only checkpoint at step", step)
                save_distillation_checkpoint(self.transformer,
                                             self.fake_score_transformer,
                                             self.global_rank,
                                             self.training_args.output_dir,
                                             f"{step}_weight_only",
                                             only_save_generator_weight=True,
                                             generator_ema=self.generator_ema,
                                             **self._moe_checkpoint_kwargs())

                if self.training_args.use_ema and self.is_ema_ready():
                    self.save_ema_weights(self.training_args.output_dir, step)

            if validate:
                if visualize and not visualize_on_rank0_only:
                    self.visualize_intermediate_latents(training_batch, self.training_args, step)
                self._log_validation(self.transformer, self.training_args, step)

        self.tracker.finish()

        # Save final training state checkpoint
        print("rank", self.global_rank, "save final training state checkpoint at step",
              self.training_args.max_train_steps)
        self._save_training_state(self.training_args.max_train_steps)

        if self.training_args.use_ema and self.is_ema_ready():
            self.save_ema_weights(self.training_args.output_dir, self.training_args.max_train_steps)

        if envs.FASTVIDEO_TORCH_PROFILER_DIR.get():
            logger.info("Stopping profiler...")
            self.profiler_controller.stop()
            logger.info("Profiler stopped.")

        if get_sp_group():
            cleanup_dist_env_and_memory()
