# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import time

import torch

from fastvideo.distributed.parallel_state import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.pipelines.composed_pipeline_base import ComposedPipelineBase
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages import (
    ConditioningStage,
    DecodingStage,
    DenoisingStage,
    Hy15ImageEncodingStage,
    InputValidationStage,
    LatentPreparationStage,
    SRDenoisingStage,
    TextEncodingStage,
    TimestepPreparationStage,
)

logger = init_logger(__name__)

_BASE_MODULES = ["text_encoder", "text_encoder_2", "tokenizer", "tokenizer_2", "vae", "transformer", "scheduler"]


class _Hunyuan15BasePipeline(ComposedPipelineBase):
    def _add_common_stages(self, *, with_image_cond: bool = False) -> None:
        sched = self.get_module("scheduler")
        dit = self.get_module("transformer")
        self.add_stage("input_validation_stage", InputValidationStage())
        self.add_stage(
            "prompt_encoding_stage_primary",
            TextEncodingStage(
                text_encoders=[self.get_module("text_encoder"), self.get_module("text_encoder_2")],
                tokenizers=[self.get_module("tokenizer"), self.get_module("tokenizer_2")],
            ),
        )
        self.add_stage("conditioning_stage", ConditioningStage())
        self.add_stage("timestep_preparation_stage", TimestepPreparationStage(scheduler=sched))
        self.add_stage("latent_preparation_stage", LatentPreparationStage(scheduler=sched, transformer=dit))
        if with_image_cond:
            img_stage = Hy15ImageEncodingStage(
                image_encoder=self.get_module("image_encoder"),
                image_processor=self.get_module("feature_extractor"),
                vae=self.get_module("vae"),
            )
        else:
            img_stage = Hy15ImageEncodingStage(image_encoder=None, image_processor=None)
        self.add_stage("image_encoding_stage", img_stage)
        self.add_stage("denoising_stage", DenoisingStage(transformer=dit, scheduler=sched))

    def _add_sr_pair(self, prefix: str, transformer_key: str, upsampler_key: str) -> None:
        sched = self.get_module("scheduler")
        dit = self.get_module(transformer_key)
        self.add_stage(f"{prefix}_latent_preparation_stage", LatentPreparationStage(scheduler=sched, transformer=dit))
        self.add_stage(
            f"{prefix}_denoising_stage",
            SRDenoisingStage(transformer=dit, scheduler=sched, upsampler=self.get_module(upsampler_key)),
        )

    def _run_base_pass(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        dit = self.get_module("transformer")
        dit.to(get_local_torch_device())
        logger.info("Running pipeline stages: %s", self._stage_name_mapping.keys())
        for stage in (
            self.input_validation_stage,
            self.prompt_encoding_stage_primary,
            self.conditioning_stage,
            self.timestep_preparation_stage,
            self.latent_preparation_stage,
            self.image_encoding_stage,
            self.denoising_stage,
        ):
            batch = stage(batch, fastvideo_args)
        dit.to("cpu")
        return batch

    def _run_sr_pass(
        self,
        batch: ForwardBatch,
        fastvideo_args: FastVideoArgs,
        transformer_key: str,
        latent_stage,
        denoise_stage,
        height: int,
        width: int,
        steps: int | None = None,
    ) -> ForwardBatch:
        dit = self.get_module(transformer_key)
        dit.to(get_local_torch_device())
        batch.lq_latents = batch.latents
        batch.latents = None
        batch.height = height
        batch.width = width
        if steps is not None:
            batch.num_inference_steps_sr = steps
        batch = latent_stage(batch, fastvideo_args)
        batch = self.image_encoding_stage(batch, fastvideo_args)
        batch = denoise_stage(batch, fastvideo_args)
        dit.to("cpu")
        return batch

    def _run_decode(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        t0 = time.time()
        batch = self.decoding_stage(batch, fastvideo_args)
        logger.info("Decoding time: %s seconds", time.time() - t0)
        return batch


class HunyuanVideo15Pipeline(_Hunyuan15BasePipeline):
    _required_config_modules = list(_BASE_MODULES)

    def create_pipeline_stages(self, fastvideo_args: FastVideoArgs) -> None:
        self._add_common_stages(with_image_cond=False)
        self.add_stage("decoding_stage", DecodingStage(vae=self.get_module("vae")))


class HunyuanVideo15ImageToVideoPipeline(_Hunyuan15BasePipeline):
    _required_config_modules = [*_BASE_MODULES, "image_encoder", "feature_extractor"]

    def create_pipeline_stages(self, fastvideo_args: FastVideoArgs) -> None:
        self._add_common_stages(with_image_cond=True)
        self.add_stage("decoding_stage", DecodingStage(vae=self.get_module("vae")))


class HunyuanVideo15SRPipeline(_Hunyuan15BasePipeline):
    _required_config_modules = [*_BASE_MODULES, "transformer_2", "upsampler"]

    def create_pipeline_stages(self, fastvideo_args: FastVideoArgs) -> None:
        self._add_common_stages(with_image_cond=False)
        self._add_sr_pair("sr", "transformer_2", "upsampler")
        self.add_stage("decoding_stage", DecodingStage(vae=self.get_module("vae")))

    @torch.no_grad()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        if not self.post_init_called:
            self.post_init()
        batch = self._run_base_pass(batch, fastvideo_args)
        batch = self._run_sr_pass(
            batch,
            fastvideo_args,
            "transformer_2",
            self.sr_latent_preparation_stage,
            self.sr_denoising_stage,
            batch.height_sr,
            batch.width_sr,
        )
        return self._run_decode(batch, fastvideo_args)


class HunyuanVideo152SRPipeline(_Hunyuan15BasePipeline):
    _required_config_modules = [*_BASE_MODULES, "transformer_2", "transformer_3", "upsampler", "upsampler_2"]

    def create_pipeline_stages(self, fastvideo_args: FastVideoArgs) -> None:
        self._add_common_stages(with_image_cond=False)
        self._add_sr_pair("sr_720p", "transformer_2", "upsampler")
        self._add_sr_pair("sr_1080p", "transformer_3", "upsampler_2")
        self.add_stage("decoding_stage", DecodingStage(vae=self.get_module("vae")))

    @torch.no_grad()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        if not self.post_init_called:
            self.post_init()
        batch = self._run_base_pass(batch, fastvideo_args)
        batch = self._run_sr_pass(
            batch,
            fastvideo_args,
            "transformer_2",
            self.sr_720p_latent_preparation_stage,
            self.sr_720p_denoising_stage,
            720,
            1280,
            steps=6,
        )
        batch = self._run_sr_pass(
            batch,
            fastvideo_args,
            "transformer_3",
            self.sr_1080p_latent_preparation_stage,
            self.sr_1080p_denoising_stage,
            1072,
            1920,
            steps=8,
        )
        return self._run_decode(batch, fastvideo_args)


EntryClass = [
    HunyuanVideo15Pipeline,
    HunyuanVideo15ImageToVideoPipeline,
    HunyuanVideo15SRPipeline,
    HunyuanVideo152SRPipeline,
]
