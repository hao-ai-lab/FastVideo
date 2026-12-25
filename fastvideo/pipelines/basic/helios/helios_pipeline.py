# SPDX-License-Identifier: Apache-2.0
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.pipelines import ComposedPipelineBase, LoRAPipeline
from fastvideo.pipelines.basic.helios.stages import (
    HeliosChunkDecodingStage,
    HeliosInputValidationStage,
    HeliosPyramidDenoisingStage,
)
from fastvideo.pipelines.stages import ConditioningStage, TextEncodingStage


class HeliosPyramidPipeline(LoRAPipeline, ComposedPipelineBase):
    _required_config_modules = ["text_encoder", "tokenizer", "vae", "transformer", "scheduler"]

    def create_pipeline_stages(self, fastvideo_args: FastVideoArgs) -> None:
        del fastvideo_args
        self.add_stage("input_validation_stage", HeliosInputValidationStage())
        self.add_stage(
            "prompt_encoding_stage",
            TextEncodingStage(
                text_encoders=[self.get_module("text_encoder")],
                tokenizers=[self.get_module("tokenizer")],
            ),
        )
        self.add_stage("conditioning_stage", ConditioningStage())
        self.add_stage(
            "pyramid_denoising_stage",
            HeliosPyramidDenoisingStage(
                transformer=self.get_module("transformer"),
                scheduler=self.get_module("scheduler"),
                pipeline=self,
            ),
        )
        self.add_stage(
            "chunk_decoding_stage",
            HeliosChunkDecodingStage(vae=self.get_module("vae"), pipeline=self),
        )


EntryClass = HeliosPyramidPipeline
