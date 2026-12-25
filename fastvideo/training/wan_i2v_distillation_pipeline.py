# SPDX-License-Identifier: Apache-2.0
from typing import Any

import torch

from fastvideo.api.sampling_param import SamplingParam
from fastvideo.dataset.dataloader.schema import pyarrow_schema_i2v
from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs, TrainingArgs
from fastvideo.logger import init_logger
from fastvideo.models.schedulers.scheduling_flow_match_euler_discrete import (FlowMatchEulerDiscreteScheduler)
from fastvideo.pipelines.basic.wan.wan_i2v_dmd_pipeline import (WanImageToVideoDmdPipeline)
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch, TrainingBatch
from fastvideo.training.distillation_pipeline import DistillationPipeline
from fastvideo.training.wan_i2v_training_pipeline import (first_frame_mask, load_i2v_batch,
                                                          prepare_i2v_validation_batch)
from fastvideo.utils import is_vsa_available

try:
    vsa_available = is_vsa_available()
except Exception:
    vsa_available = False

logger = init_logger(__name__)


class WanI2VDistillationPipeline(DistillationPipeline):
    """
    A distillation pipeline for Wan that uses a single transformer model.
    The main transformer serves as the student model, and copies are made for teacher and critic.
    """
    _required_config_modules = ["scheduler", "transformer", "vae"]

    def initialize_pipeline(self, fastvideo_args: FastVideoArgs):
        """Initialize Wan-specific scheduler."""
        self.modules["scheduler"] = FlowMatchEulerDiscreteScheduler(shift=fastvideo_args.pipeline_config.flow_shift)

    def create_training_stages(self, training_args: TrainingArgs):
        """
        May be used in future refactors.
        """
        pass

    def set_schemas(self):
        self.train_dataset_schema = pyarrow_schema_i2v

    def initialize_validation_pipeline(self, training_args: TrainingArgs):
        logger.info("Initializing validation pipeline...")
        self.validation_pipeline = WanImageToVideoDmdPipeline.from_pretrained(
            training_args.model_path,
            args=None,
            inference_mode=True,
            loaded_modules={"transformer": self.get_module("transformer")},
            tp_size=training_args.tp_size,
            sp_size=training_args.sp_size,
            num_gpus=training_args.num_gpus,
            dit_cpu_offload=True)

    def _get_next_batch(self, training_batch: TrainingBatch) -> TrainingBatch:
        return load_i2v_batch(self._next_dataloader_batch(), training_batch, self.training_args.num_latent_t,
                              get_local_torch_device())

    def _prepare_validation_batch(self, sampling_param: SamplingParam, training_args: TrainingArgs,
                                  validation_batch: dict[str, Any], num_inference_steps: int) -> ForwardBatch:
        return prepare_i2v_validation_batch(self.seed, sampling_param, training_args, validation_batch,
                                            num_inference_steps)

    def _prepare_dit_inputs(self, training_batch: TrainingBatch) -> TrainingBatch:
        """Prepare noise, timesteps, etc. for the video latents, then build the image conditioning."""
        training_batch = super()._prepare_dit_inputs(training_batch)

        assert isinstance(training_batch.image_latents, torch.Tensor)
        image_latents = training_batch.image_latents.to(get_local_torch_device(), dtype=torch.bfloat16)
        vae_config = self.training_args.pipeline_config.vae_config.arch_config
        training_batch.image_latents = self._build_image_conditioning(
            image_latents,
            num_latent_t=self.training_args.num_latent_t,
            temporal_compression_ratio=vae_config.temporal_compression_ratio,
        )
        return training_batch

    @staticmethod
    def _build_image_conditioning(
        image_latents: torch.Tensor,
        *,
        num_latent_t: int,
        temporal_compression_ratio: int = 4,
    ) -> torch.Tensor:
        """Build full-length Wan I2V mask and latent conditioning.

        WanTransformer3DModel applies sequence-parallel sharding after patch
        embedding. Pre-sharding only the image conditioning here would make its
        temporal length differ from the full noise input before concatenation.
        """
        _, _, latent_t, _, _ = image_latents.shape
        if latent_t != num_latent_t:
            raise ValueError("Wan I2V image conditioning temporal length must match num_latent_t: "
                             f"got image_latents.shape[2]={latent_t}, num_latent_t={num_latent_t}")
        mask = first_frame_mask(image_latents, num_latent_t, temporal_compression_ratio)
        return torch.cat([mask, image_latents], dim=1)

    def _build_distill_input_kwargs(self, noise_input: torch.Tensor, timestep: torch.Tensor,
                                    text_dict: dict[str, torch.Tensor], training_batch: TrainingBatch) -> TrainingBatch:
        image_embeds = training_batch.image_embeds
        assert torch.isnan(image_embeds).sum() == 0
        image_embeds = image_embeds.to(get_local_torch_device(), dtype=torch.bfloat16)

        image_conditioning = training_batch.image_latents  # bs, c, t, h, w
        noise_latents = noise_input.permute(0, 2, 1, 3, 4)  # bs, c, t, h, w
        if (noise_latents.shape[0] != image_conditioning.shape[0]
                or noise_latents.shape[2] != image_conditioning.shape[2]
                or noise_latents.shape[3:] != image_conditioning.shape[3:]):
            raise ValueError("Wan I2V noise and image conditioning must have matching batch, temporal, and spatial "
                             f"dimensions, got noise={tuple(noise_latents.shape)} and "
                             f"conditioning={tuple(image_conditioning.shape)}")
        # Concatenate in the transformer's (bs, c, t, h, w) layout so the patch
        # embedding receives a contiguous tensor.
        hidden_states = torch.cat([noise_latents, image_conditioning], dim=1)

        training_batch.input_kwargs = {
            "hidden_states": hidden_states,
            "encoder_hidden_states": text_dict["encoder_hidden_states"],
            "encoder_attention_mask": text_dict["encoder_attention_mask"],
            "timestep": timestep,
            "encoder_hidden_states_image": image_embeds,
            "return_dict": False,
        }
        training_batch.noise_latents = noise_input
        return training_batch


if __name__ == "__main__":
    logger.warning("\n"
                   "================================================================================\n"
                   "[DEPRECATED]: Direct execution of this pipeline is deprecated!\n"
                   "Please use `fastvideo/training/runner.py` instead.\n"
                   "================================================================================")
    from fastvideo.training.runner import main
    from fastvideo.utils import build_parser

    parser = build_parser("WanI2VDistillationPipeline", "fastvideo.training.wan_i2v_distillation_pipeline")
    args = parser.parse_args()
    args.dit_cpu_offload = False
    main(args)
