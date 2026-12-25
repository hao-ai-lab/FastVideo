# SPDX-License-Identifier: Apache-2.0
from typing import Any

import torch

from fastvideo.api.sampling_param import SamplingParam
from fastvideo.dataset.dataloader.schema import pyarrow_schema_matrixgame2
from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs, TrainingArgs
from fastvideo.logger import init_logger
from fastvideo.models.schedulers.scheduling_flow_unipc_multistep import (FlowUniPCMultistepScheduler)
from fastvideo.pipelines.basic.matrixgame2.matrixgame2_i2v_pipeline import (MatrixGame2I2VPipeline)
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch, TrainingBatch
from fastvideo.training.training_pipeline import TrainingPipeline
from fastvideo.utils import is_vsa_available, shallow_asdict

try:
    vsa_available = is_vsa_available()
except Exception:
    vsa_available = False

logger = init_logger(__name__)


def first_frame_mask(image_latents: torch.Tensor, num_latent_t: int, temporal_compression_ratio: int) -> torch.Tensor:
    """I2V mask [B, temporal_compression_ratio, num_latent_t, H, W]: one on the first latent frame only."""
    batch_size, _, _, height, width = image_latents.shape
    mask = image_latents.new_zeros(batch_size, temporal_compression_ratio, num_latent_t, height, width)
    mask[:, :, 0] = 1
    return mask


class MatrixGame2TrainingPipeline(TrainingPipeline):
    """A training pipeline for Matrix-Game-2.0."""
    _required_config_modules = ["scheduler", "transformer", "vae"]

    def initialize_pipeline(self, fastvideo_args: FastVideoArgs):
        self.modules["scheduler"] = FlowUniPCMultistepScheduler(shift=fastvideo_args.pipeline_config.flow_shift)

    def create_training_stages(self, training_args: TrainingArgs):
        """May be used in future refactors."""

    def set_schemas(self):
        self.train_dataset_schema = pyarrow_schema_matrixgame2

    def initialize_validation_pipeline(self, training_args: TrainingArgs):
        logger.info("Initializing validation pipeline...")
        self.validation_pipeline = MatrixGame2I2VPipeline.from_pretrained(
            training_args.model_path,
            args=None,
            inference_mode=True,
            loaded_modules={"transformer": self.get_module("transformer")},
            tp_size=training_args.tp_size,
            sp_size=training_args.sp_size,
            num_gpus=training_args.num_gpus,
            dit_cpu_offload=True)

    def _get_next_batch(self, training_batch: TrainingBatch) -> TrainingBatch:
        batch = next(self.train_loader_iter, None)  # type: ignore
        if batch is None:
            self.current_epoch += 1
            logger.info("Starting epoch %s", self.current_epoch)
            self.train_loader_iter = iter(self.train_dataloader)
            batch = next(self.train_loader_iter)

        device = get_local_torch_device()
        num_latent_t = self.training_args.num_latent_t
        training_batch.latents = batch['vae_latent'][:, :, :num_latent_t].to(device, dtype=torch.bfloat16)
        # Matrix-Game 2.0 doesn't use text encoder
        training_batch.encoder_hidden_states = None
        training_batch.encoder_attention_mask = None
        training_batch.preprocessed_image = batch['pil_image'].to(device)
        training_batch.image_embeds = batch['clip_feature'].to(device)
        training_batch.image_latents = batch['first_frame_latent'][:, :, :num_latent_t].to(device)
        training_batch.infos = batch['info_list']

        # Action conditioning
        for key in ('mouse_cond', 'keyboard_cond'):
            has_cond = key in batch and batch[key].numel() > 0
            setattr(training_batch, key, batch[key].to(device, dtype=torch.bfloat16) if has_cond else None)

        return training_batch

    def _prepare_dit_inputs(self, training_batch: TrainingBatch) -> TrainingBatch:
        """Prepare noise and timesteps in the parent, then concatenate the I2V conditioning."""
        training_batch = super()._prepare_dit_inputs(training_batch)

        assert isinstance(training_batch.image_latents, torch.Tensor)
        image_latents = training_batch.image_latents.to(get_local_torch_device(), dtype=torch.bfloat16)
        mask = first_frame_mask(image_latents, self.training_args.num_latent_t,
                                self.training_args.pipeline_config.vae_config.arch_config.temporal_compression_ratio)
        training_batch.noisy_model_input = torch.cat([training_batch.noisy_model_input, mask, image_latents], dim=1)

        return training_batch

    def _build_input_kwargs(self, training_batch: TrainingBatch) -> TrainingBatch:
        image_embeds = training_batch.image_embeds
        assert torch.isnan(image_embeds).sum() == 0

        # NOTE: noisy_model_input already contains concatenated image_latents from _prepare_dit_inputs
        training_batch.input_kwargs = {
            "hidden_states": training_batch.noisy_model_input,
            "encoder_hidden_states": training_batch.encoder_hidden_states,  # None for Matrix-Game 2.0
            "timestep": training_batch.timesteps.to(get_local_torch_device(), dtype=torch.bfloat16),
            "encoder_hidden_states_image": image_embeds.to(get_local_torch_device(), dtype=torch.bfloat16),
            "mouse_cond": training_batch.mouse_cond,
            "keyboard_cond": training_batch.keyboard_cond,
            "return_dict": False,
        }
        return training_batch

    # Also borrowed by the Matrix-Game 2.0 pipelines that do not inherit from this class.
    def _prepare_validation_batch(self, sampling_param: SamplingParam, training_args: TrainingArgs,
                                  validation_batch: dict[str, Any], num_inference_steps: int) -> ForwardBatch:
        sampling_param.prompt = validation_batch['prompt']
        sampling_param.height = training_args.num_height
        sampling_param.width = training_args.num_width
        sampling_param.image_path = validation_batch.get('image_path') or validation_batch.get('video_path')
        sampling_param.num_inference_steps = num_inference_steps
        sampling_param.data_type = "video"
        assert self.seed is not None
        sampling_param.seed = self.seed

        # n_tokens uses the preset num_frames, before it is replaced by the training length below.
        n_tokens = (((sampling_param.num_frames - 1) // 4 + 1) * (sampling_param.height // 8) *
                    (sampling_param.width // 8))
        temporal_compression_factor = training_args.pipeline_config.vae_config.arch_config.temporal_compression_ratio
        sampling_param.num_frames = (training_args.num_latent_t - 1) * temporal_compression_factor + 1
        batch = ForwardBatch(
            **shallow_asdict(sampling_param),
            generator=torch.Generator(device="cpu").manual_seed(self.seed),
            n_tokens=n_tokens,
            eta=0.0,
            VSA_sparsity=training_args.VSA_sparsity,
        )
        if validation_batch.get("image") is not None:
            batch.pil_image = validation_batch["image"]
        for key in ("keyboard_cond", "mouse_cond"):
            if validation_batch.get(key) is not None:
                setattr(batch, key, torch.tensor(validation_batch[key], dtype=torch.bfloat16).unsqueeze(0))

        return batch


if __name__ == "__main__":
    logger.warning("\n"
                   "================================================================================\n"
                   "[DEPRECATED]: Direct execution of this pipeline is deprecated!\n"
                   "Please use `fastvideo/training/runner.py` instead.\n"
                   "================================================================================")
    from fastvideo.training.runner import main
    from fastvideo.utils import build_parser

    parser = build_parser("MatrixGame2TrainingPipeline", "fastvideo.training.matrixgame2_training_pipeline")
    args = parser.parse_args()
    args.dit_cpu_offload = False
    main(args)
