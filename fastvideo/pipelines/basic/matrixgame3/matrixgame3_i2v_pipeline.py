# SPDX-License-Identifier: Apache-2.0
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.models.schedulers.scheduling_flow_unipc_multistep import FlowUniPCMultistepScheduler
from fastvideo.pipelines.composed_pipeline_base import ComposedPipelineBase
from fastvideo.pipelines.lora_pipeline import LoRAPipeline
from fastvideo.pipelines.stages import (
    ConditioningStage,
    DecodingStage,
    InputValidationStage,
    LatentPreparationStage,
    MatrixGame3DenoisingStage,
    TextEncodingStage,
)
from fastvideo.pipelines.stages.image_encoding import MatrixGame3ImageVAEEncodingStage

logger = init_logger(__name__)


class MatrixGame3I2VPipeline(LoRAPipeline, ComposedPipelineBase):
    _required_config_modules = ["vae", "transformer", "scheduler", "text_encoder", "tokenizer"]
    _extra_config_module_map = {"vae": "light_vae"}

    def initialize_pipeline(self, fastvideo_args: FastVideoArgs):
        self.modules["scheduler"] = FlowUniPCMultistepScheduler(shift=fastvideo_args.pipeline_config.flow_shift)

    def create_pipeline_stages(self, fastvideo_args: FastVideoArgs):
        del fastvideo_args
        scheduler = self.get_module("scheduler")
        transformer = self.get_module("transformer")
        vae = self.get_module("vae")

        self.add_stage("input_validation_stage", InputValidationStage())
        self.add_stage(
            "prompt_encoding_stage",
            TextEncodingStage(
                text_encoders=[self.get_module("text_encoder")],
                tokenizers=[self.get_module("tokenizer")],
            ),
        )
        self.add_stage("conditioning_stage", ConditioningStage())
        self.add_stage("latent_preparation_stage", LatentPreparationStage(scheduler=scheduler, transformer=transformer))
        self.add_stage("image_latent_preparation_stage", MatrixGame3ImageVAEEncodingStage(vae=vae))
        self.add_stage(
            "denoising_stage",
            MatrixGame3DenoisingStage(transformer=transformer, scheduler=scheduler, pipeline=self, vae=vae),
        )
        self.add_stage("decoding_stage", DecodingStage(vae=vae))
        logger.info("MatrixGame3I2VPipeline initialized with text, action, and camera support")


EntryClass = [MatrixGame3I2VPipeline]
