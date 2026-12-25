# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy

import torch

from fastvideo.dataset.dataloader.schema import (pyarrow_schema_matrixgame2_ode_trajectory)
from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import TrainingArgs
from fastvideo.logger import init_logger
from fastvideo.pipelines.basic.matrixgame2.matrixgame2_causal_dmd_pipeline import (MatrixGame2CausalDMDPipeline)
from fastvideo.pipelines.pipeline_batch_info import TrainingBatch
from fastvideo.training.matrixgame2_training_pipeline import MatrixGame2TrainingPipeline
from fastvideo.training.ode_causal_pipeline import ODEInitTrainingPipeline, make_ode_scheduler

logger = init_logger(__name__)


class MatrixGame2ODEInitTrainingPipeline(ODEInitTrainingPipeline):
    """ODE-init training (see ODEInitTrainingPipeline) with image and action conditioning instead of text."""

    _prepare_validation_batch = MatrixGame2TrainingPipeline._prepare_validation_batch

    def set_schemas(self):
        self.train_dataset_schema = pyarrow_schema_matrixgame2_ode_trajectory

    def initialize_validation_pipeline(self, training_args: TrainingArgs):
        logger.info("Initializing validation pipeline...")
        args_copy = deepcopy(training_args)
        args_copy.inference_mode = True
        # Warm start validation with current transformer
        self.validation_pipeline = MatrixGame2CausalDMDPipeline.from_pretrained(
            training_args.model_path,
            args=args_copy,  # type: ignore
            inference_mode=True,
            loaded_modules={
                "transformer": self.get_module("transformer"),
                "vae": self.get_module("vae"),
                # Use the same flow-matching scheduler as training for consistent validation.
                "scheduler": make_ode_scheduler(args_copy.pipeline_config.flow_shift),
            },
            tp_size=training_args.tp_size,
            sp_size=training_args.sp_size,
            num_gpus=training_args.num_gpus,
            pin_cpu_memory=training_args.pin_cpu_memory,
            dit_cpu_offload=True)

    def _get_next_batch(self, training_batch) -> tuple[TrainingBatch, torch.Tensor, torch.Tensor]:
        batch, trajectory_latents, trajectory_timesteps = self._next_trajectory_batch()
        device = get_local_torch_device()
        training_batch.image_embeds = batch['clip_feature'].to(device, dtype=torch.bfloat16)
        training_batch.image_latents = batch['first_frame_latent'].to(device, dtype=torch.bfloat16)
        for key in ('keyboard_cond', 'mouse_cond'):
            cond = batch.get(key)
            has_cond = cond is not None and cond.numel() > 0
            setattr(training_batch, key, cond.to(device, dtype=torch.bfloat16) if has_cond else None)
        training_batch.infos = batch['info_list']
        return training_batch, trajectory_latents, trajectory_timesteps

    def _step_predict_next_latent(  # type: ignore[override]
            self, traj_latents: torch.Tensor, traj_timesteps: torch.Tensor, image_embeds: torch.Tensor,
            image_latents: torch.Tensor, keyboard_cond: torch.Tensor | None, mouse_cond: torch.Tensor
        | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        device = get_local_torch_device()
        target_latent = traj_latents[:, -1]

        num_frames = traj_latents.shape[2]
        expected_action_frames = 1 + 4 * (num_frames - 1)
        if keyboard_cond is None or mouse_cond is None:
            raise ValueError("keyboard_cond/mouse_cond must both be provided for action-follow training. "
                             f"keyboard_cond={None if keyboard_cond is None else tuple(keyboard_cond.shape)}, "
                             f"mouse_cond={None if mouse_cond is None else tuple(mouse_cond.shape)}")
        for name, cond in (("keyboard_cond", keyboard_cond), ("mouse_cond", mouse_cond)):
            if cond.shape[1] < expected_action_frames:
                raise ValueError(f"{name} length is shorter than required for latent frames. "
                                 f"got={cond.shape[1]}, required>={expected_action_frames}, "
                                 f"num_latent_frames={num_frames}")

        # Lazily cache nearest trajectory index per DMD step based on the (fixed) S timesteps
        if self._cached_closest_idx_per_dmd is None:
            traj_ts = traj_timesteps[0].float().cpu()
            dmd_steps = self.dmd_denoising_steps.float().cpu()
            closest_idx = torch.argmin(torch.abs(traj_ts.unsqueeze(0) - dmd_steps.unsqueeze(1)), dim=1)
            self._cached_closest_idx_per_dmd: torch.Tensor | None = closest_idx.to(torch.long).cpu()
            logger.info("self._cached_closest_idx_per_dmd: %s", self._cached_closest_idx_per_dmd)
            logger.info("corresponding timesteps: %s", traj_ts[self._cached_closest_idx_per_dmd])

        relevant_traj_latents = torch.index_select(traj_latents,
                                                   dim=1,
                                                   index=self._cached_closest_idx_per_dmd.to(traj_latents.device))
        noisy_input, indexes = self._sample_noisy_input(relevant_traj_latents)
        latent_model_input = noisy_input.permute(0, 2, 1, 3, 4)
        if image_latents is not None:
            image_latents = image_latents.to(latent_model_input.device, latent_model_input.dtype)
            latent_model_input = torch.cat([latent_model_input, image_latents], dim=1)
        timestep = self.dmd_denoising_steps[indexes].to(device, dtype=torch.bfloat16)

        input_kwargs = {
            "hidden_states": latent_model_input.to(device, dtype=torch.bfloat16),
            "encoder_hidden_states": None,
            "encoder_hidden_states_image": image_embeds,
            "timestep": timestep,
            "mouse_cond": mouse_cond,
            "keyboard_cond": keyboard_cond,
            "return_dict": False,
        }
        pred_video, latent_vis_dict = self._predict_video(input_kwargs, noisy_input, timestep, target_latent)
        return pred_video, target_latent, timestep, latent_vis_dict

    def _predict_from_batch(
            self, training_batch: TrainingBatch, traj_latents: torch.Tensor,
            traj_timesteps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        # The training loop logs batch size and sequence length from raw_latent_shape.
        batch_size, _, num_frames, num_channels, height, width = traj_latents.shape
        training_batch.raw_latent_shape = (batch_size, num_channels, num_frames, height, width)
        return self._step_predict_next_latent(
            traj_latents,
            traj_timesteps,
            training_batch.image_embeds,  # type: ignore[arg-type]
            training_batch.image_latents,  # type: ignore[arg-type]
            training_batch.keyboard_cond,
            training_batch.mouse_cond)


if __name__ == "__main__":
    logger.warning("\n"
                   "================================================================================\n"
                   "[DEPRECATED]: Direct execution of this pipeline is deprecated!\n"
                   "Please use `fastvideo/training/runner.py` instead.\n"
                   "================================================================================")
    from fastvideo.training.runner import main
    from fastvideo.utils import build_parser

    parser = build_parser("MatrixGame2ODEInitTrainingPipeline", "fastvideo.training.matrixgame2_ode_causal_pipeline")
    args = parser.parse_args()
    args.dit_cpu_offload = False
    main(args)
