# SPDX-License-Identifier: Apache-2.0
"""Cosmos 2.5 training pipeline (text-to-world, full fine-tuning + LoRA).

- Text embeddings are (B, seq, 100352) from Reason1 full-concat (28 layers × 3584 dim).
- Normalisation is handled by Cosmos25WanVAEWrapper (handles_latent_norm=True),
  so _normalize_dit_input is a no-op and stored latents are already normalised.
- Timesteps are sigma values in [0, 1] (flow matching); the model expands (B,) to (B, 1).
"""
from copy import deepcopy

import torch

from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs, TrainingArgs
from fastvideo.logger import init_logger
from fastvideo.models.schedulers.scheduling_flow_unipc_multistep import (FlowUniPCMultistepScheduler)
from fastvideo.pipelines.basic.cosmos.cosmos2_5_pipeline import Cosmos2_5Pipeline
from fastvideo.pipelines.pipeline_batch_info import TrainingBatch
from fastvideo.training.training_pipeline import TrainingPipeline

logger = init_logger(__name__)


class Cosmos25TrainingPipeline(TrainingPipeline):
    """Training pipeline for Cosmos 2.5 (text-to-world): full fine-tuning, or LoRA via LoRAPipeline."""

    _required_config_modules = ["scheduler", "transformer", "vae"]

    def initialize_pipeline(self, fastvideo_args: FastVideoArgs):
        self.modules["scheduler"] = FlowUniPCMultistepScheduler(shift=fastvideo_args.pipeline_config.flow_shift)

    def initialize_validation_pipeline(self, training_args: TrainingArgs):
        """Build a full Cosmos2_5Pipeline that reuses the training transformer."""
        logger.info("Initializing Cosmos 2.5 validation pipeline...")
        args_copy = deepcopy(training_args)
        args_copy.inference_mode = True
        self.validation_pipeline = Cosmos2_5Pipeline.from_pretrained(
            training_args.model_path,
            args=args_copy,
            inference_mode=True,
            loaded_modules={"transformer": self.get_module("transformer")},
            tp_size=training_args.tp_size,
            sp_size=training_args.sp_size,
            num_gpus=training_args.num_gpus,
            pin_cpu_memory=training_args.pin_cpu_memory,
            dit_cpu_offload=True,
        )

    def _normalize_dit_input(self, training_batch: TrainingBatch) -> TrainingBatch:
        """Skip: stored latents are already normalised, a second normalisation would corrupt the inputs."""
        return training_batch

    def _build_input_kwargs(self, training_batch: TrainingBatch) -> TrainingBatch:
        assert training_batch.noisy_model_input is not None
        assert training_batch.encoder_hidden_states is not None
        assert training_batch.sigmas is not None

        noisy = training_batch.noisy_model_input  # (B, 16, T, H, W)
        batch_size, _, num_frames, height, width = noisy.shape
        device = get_local_torch_device()
        dtype = torch.bfloat16

        training_batch.input_kwargs = {
            "hidden_states": noisy,
            "encoder_hidden_states": training_batch.encoder_hidden_states,
            # get_sigmas returns (B, 1, 1, 1, 1); the model takes (B,)
            "timestep": training_batch.sigmas.view(batch_size).to(dtype=dtype, device=device),
            # T2W: no inpainting (zeros) and no spatial padding (ones); each adds 1 channel (total 18)
            "condition_mask": torch.zeros(batch_size, 1, num_frames, height, width, device=device, dtype=dtype),
            "padding_mask": torch.ones(batch_size, 1, height, width, device=device, dtype=dtype),
            # no effect for the 2B checkpoint (rope_enable_fps_modulation=False)
            "fps": 24,
        }
        return training_batch


if __name__ == "__main__":
    logger.warning("\n"
                   "================================================================================\n"
                   "[DEPRECATED]: Direct execution of this pipeline is deprecated!\n"
                   "Please use `fastvideo/training/runner.py` instead.\n"
                   "================================================================================")
    from fastvideo.training.runner import main
    from fastvideo.utils import build_parser

    parser = build_parser("Cosmos25TrainingPipeline", "fastvideo.training.cosmos2_5_training_pipeline")
    args = parser.parse_args()
    args.dit_cpu_offload = False
    main(args)
