# SPDX-License-Identifier: Apache-2.0
"""Native text-to-image pipeline for OpenMOSS-Team/MOSS-Image-{SFT,Base}."""

from typing import Any

import torch

from fastvideo.api.sampling_param import SamplingParam
from fastvideo.configs.pipelines.moss_image import MossImagePipelineConfig
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.pipelines.basic.flux_2.flux_2_latent_preparation import Flux2LatentPreparationStage
from fastvideo.pipelines.composed_pipeline_base import ComposedPipelineBase
from fastvideo.pipelines.stages import DecodingStage, TimestepPreparationStage

from .stages import MossImageDenoisingStage, MossImageInputStage, MossImageTextEncodingStage


class MossImagePipeline(ComposedPipelineBase):
    pipeline_config_cls = MossImagePipelineConfig
    sampling_params_cls = SamplingParam
    _required_config_modules = ["tokenizer", "text_encoder", "transformer", "scheduler", "vae"]

    def _load_config(self, model_path: str) -> dict[str, Any]:
        config = super()._load_config(model_path)
        # The Hub manifest names a custom Python module. Use FastVideo's native component loaders.
        for name in ("transformer", "scheduler"):
            library, class_name = config[name]
            if library == "pipeline_moss_image":
                config[name] = ["diffusers", class_name]
        return config

    def create_pipeline_stages(self, fastvideo_args: FastVideoArgs) -> None:
        scheduler = self.get_module("scheduler")
        transformer = self.get_module("transformer")
        self.add_stage("input_validation_stage", MossImageInputStage())
        self.add_stage(
            "prompt_encoding_stage",
            MossImageTextEncodingStage(text_encoders=[self.get_module("text_encoder")],
                                       tokenizers=[self.get_module("tokenizer")]))
        self.add_stage("latent_preparation_stage",
                       Flux2LatentPreparationStage(scheduler, transformer, latent_dtype=torch.float32))
        self.add_stage("timestep_preparation_stage", TimestepPreparationStage(scheduler))
        self.add_stage("denoising_stage", MossImageDenoisingStage(transformer, scheduler, pipeline=self))
        self.add_stage("decoding_stage", DecodingStage(self.get_module("vae"), pipeline=self))


EntryClass = MossImagePipeline
