# SPDX-License-Identifier: Apache-2.0

import torch

from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.pipelines import ComposedPipelineBase, LoRAPipeline
from fastvideo.pipelines.basic.wan.stages.anyflow import AnyFlowDenoisingStage, AnyFlowInputValidationStage
from fastvideo.pipelines.stages import DecodingStage, LatentPreparationStage, TextEncodingStage


class AnyFlowPipeline(LoRAPipeline, ComposedPipelineBase):
    """Bidirectional text-to-video inference for AnyFlow Wan checkpoints."""

    _required_config_modules = ["text_encoder", "tokenizer", "vae", "transformer", "scheduler"]

    def create_pipeline_stages(self, fastvideo_args: FastVideoArgs) -> None:
        transformer = self.get_module("transformer")
        scheduler = self.get_module("scheduler")
        self.add_stage("input_validation_stage", AnyFlowInputValidationStage())
        self.add_stage(
            "prompt_encoding_stage",
            TextEncodingStage(text_encoders=[self.get_module("text_encoder")],
                              tokenizers=[self.get_module("tokenizer")]))
        self.add_stage("latent_preparation_stage",
                       LatentPreparationStage(scheduler=scheduler, transformer=transformer, latent_dtype=torch.float32))
        self.add_stage("denoising_stage", AnyFlowDenoisingStage(transformer, scheduler))
        self.add_stage("decoding_stage", DecodingStage(vae=self.get_module("vae"), pipeline=self))


EntryClass = AnyFlowPipeline
