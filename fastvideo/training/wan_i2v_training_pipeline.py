# SPDX-License-Identifier: Apache-2.0
from typing import Any

import torch

from fastvideo.api.sampling_param import SamplingParam
from fastvideo.dataset.dataloader.schema import pyarrow_schema_i2v
from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs, TrainingArgs
from fastvideo.logger import init_logger
from fastvideo.models.schedulers.scheduling_flow_unipc_multistep import (FlowUniPCMultistepScheduler)
from fastvideo.pipelines.basic.wan.wan_i2v_pipeline import (WanImageToVideoPipeline)
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch, TrainingBatch
from fastvideo.training.training_pipeline import TrainingPipeline
from fastvideo.utils import is_vsa_available, shallow_asdict

try:
    vsa_available = is_vsa_available()
except Exception:
    vsa_available = False

logger = init_logger(__name__)


def load_i2v_batch(batch: dict[str, Any], training_batch: TrainingBatch, num_latent_t: int,
                   device: torch.device) -> TrainingBatch:
    """Move a raw I2V dataloader batch into ``training_batch``."""
    latents = batch['vae_latent'][:, :, :num_latent_t]
    encoder_hidden_states = batch['text_embedding']
    encoder_attention_mask = batch['text_attention_mask']
    clip_features = batch['clip_feature']
    image_latents = batch['first_frame_latent'][:, :, :num_latent_t]
    pil_image = batch['pil_image']
    infos = batch['info_list']

    training_batch.latents = latents.to(device, dtype=torch.bfloat16)
    training_batch.encoder_hidden_states = encoder_hidden_states.to(device, dtype=torch.bfloat16)
    training_batch.encoder_attention_mask = encoder_attention_mask.to(device, dtype=torch.bfloat16)
    training_batch.preprocessed_image = pil_image.to(device)
    training_batch.image_embeds = clip_features.to(device)
    training_batch.image_latents = image_latents.to(device)
    training_batch.infos = infos
    return training_batch


def first_frame_mask(image_latents: torch.Tensor, num_latent_t: int, temporal_compression_ratio: int) -> torch.Tensor:
    """Wan I2V conditioning mask: one on the first latent frame and zero elsewhere across the
    temporal-compression channels; the repeat/view/transpose form used by the inference path reduces to this."""
    batch_size, _, _, latent_height, latent_width = image_latents.shape
    mask = torch.zeros(batch_size,
                       temporal_compression_ratio,
                       num_latent_t,
                       latent_height,
                       latent_width,
                       device=image_latents.device,
                       dtype=image_latents.dtype)
    mask[:, :, 0] = 1
    return mask


def prepare_i2v_validation_batch(seed: int | None, sampling_param: SamplingParam, training_args: TrainingArgs,
                                 validation_batch: dict[str, Any], num_inference_steps: int) -> ForwardBatch:
    sampling_param.prompt = validation_batch['prompt']
    sampling_param.height = training_args.num_height
    sampling_param.width = training_args.num_width
    sampling_param.image_path = validation_batch['video_path']
    sampling_param.num_inference_steps = num_inference_steps
    sampling_param.data_type = "video"
    assert seed is not None
    sampling_param.seed = seed

    # n_tokens uses the preset num_frames, before it is replaced by the training length.
    latent_t = (sampling_param.num_frames - 1) // 4 + 1
    n_tokens = latent_t * (sampling_param.height // 8) * (sampling_param.width // 8)
    temporal_compression_factor = training_args.pipeline_config.vae_config.arch_config.temporal_compression_ratio
    sampling_param.num_frames = (training_args.num_latent_t - 1) * temporal_compression_factor + 1
    return ForwardBatch(
        **shallow_asdict(sampling_param),
        generator=torch.Generator(device="cpu").manual_seed(seed),
        n_tokens=n_tokens,
        eta=0.0,
        VSA_sparsity=training_args.VSA_sparsity,
    )


class WanI2VTrainingPipeline(TrainingPipeline):
    """
    A training pipeline for Wan.
    """
    _required_config_modules = ["scheduler", "transformer", "vae"]

    def initialize_pipeline(self, fastvideo_args: FastVideoArgs):
        self.modules["scheduler"] = FlowUniPCMultistepScheduler(shift=fastvideo_args.pipeline_config.flow_shift)

    def create_training_stages(self, training_args: TrainingArgs):
        """
        May be used in future refactors.
        """
        pass

    def set_schemas(self):
        self.train_dataset_schema = pyarrow_schema_i2v

    def initialize_validation_pipeline(self, training_args: TrainingArgs):
        logger.info("Initializing validation pipeline...")
        self.validation_pipeline = WanImageToVideoPipeline.from_pretrained(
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

    def _prepare_dit_inputs(self, training_batch: TrainingBatch) -> TrainingBatch:
        """Prepare noise, timesteps, etc. for the video latents, then concatenate image conditioning."""
        training_batch = super()._prepare_dit_inputs(training_batch)

        assert isinstance(training_batch.image_latents, torch.Tensor)
        image_latents = training_batch.image_latents.to(get_local_torch_device(), dtype=torch.bfloat16)
        mask = first_frame_mask(image_latents, self.training_args.num_latent_t, temporal_compression_ratio=4)
        training_batch.noisy_model_input = torch.cat([training_batch.noisy_model_input, mask, image_latents], dim=1)
        return training_batch

    def _build_input_kwargs(self, training_batch: TrainingBatch) -> TrainingBatch:
        image_embeds = training_batch.image_embeds
        assert torch.isnan(image_embeds).sum() == 0
        # NOTE: noisy_model_input already contains concatenated image_latents from _prepare_dit_inputs
        training_batch = super()._build_input_kwargs(training_batch)
        training_batch.input_kwargs["encoder_hidden_states_image"] = image_embeds.to(get_local_torch_device(),
                                                                                     dtype=torch.bfloat16)
        return training_batch

    def _prepare_validation_batch(self, sampling_param: SamplingParam, training_args: TrainingArgs,
                                  validation_batch: dict[str, Any], num_inference_steps: int) -> ForwardBatch:
        return prepare_i2v_validation_batch(self.seed, sampling_param, training_args, validation_batch,
                                            num_inference_steps)


if __name__ == "__main__":
    logger.warning("\n"
                   "================================================================================\n"
                   "[DEPRECATED]: Direct execution of this pipeline is deprecated!\n"
                   "Please use `fastvideo/training/runner.py` instead.\n"
                   "================================================================================")
    from fastvideo.training.runner import main
    from fastvideo.utils import build_parser

    parser = build_parser("WanI2VTrainingPipeline", "fastvideo.training.wan_i2v_training_pipeline")
    args = parser.parse_args()
    args.dit_cpu_offload = False
    main(args)
