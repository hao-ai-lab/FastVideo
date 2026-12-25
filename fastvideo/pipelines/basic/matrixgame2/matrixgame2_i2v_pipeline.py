# SPDX-License-Identifier: Apache-2.0
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.models.schedulers.scheduling_flow_unipc_multistep import FlowUniPCMultistepScheduler
from fastvideo.pipelines.composed_pipeline_base import ComposedPipelineBase
from fastvideo.pipelines.lora_pipeline import LoRAPipeline
from fastvideo.pipelines.stages import (
    ConditioningStage,
    DecodingStage,
    DenoisingStage,
    InputValidationStage,
    LatentPreparationStage,
    MatrixGame2ImageEncodingStage,
    TextEncodingStage,
    TimestepPreparationStage,
)
from fastvideo.pipelines.stages.image_encoding import MatrixGame2ImageVAEEncodingStage

logger = init_logger(__name__)


class MatrixGame2I2VPipeline(LoRAPipeline, ComposedPipelineBase):
    _required_config_modules = ["vae", "transformer", "scheduler", "image_encoder", "image_processor"]

    def initialize_pipeline(self, fastvideo_args: FastVideoArgs):
        self.modules["scheduler"] = FlowUniPCMultistepScheduler(shift=fastvideo_args.pipeline_config.flow_shift)

    def create_pipeline_stages(self, fastvideo_args: FastVideoArgs):
        del fastvideo_args
        self.add_stage("input_validation_stage", InputValidationStage())

        text_enc = self.get_module("text_encoder", None)
        tokenizer = self.get_module("tokenizer", None)
        if text_enc is not None and tokenizer is not None:
            self.add_stage("prompt_encoding_stage", TextEncodingStage(text_encoders=[text_enc], tokenizers=[tokenizer]))

        img_enc = self.get_module("image_encoder", None)
        img_proc = self.get_module("image_processor", None)
        if img_enc is not None and img_proc is not None:
            self.add_stage(
                "image_encoding_stage",
                MatrixGame2ImageEncodingStage(image_encoder=img_enc, image_processor=img_proc),
            )

        scheduler = self.get_module("scheduler")
        transformer = self.get_module("transformer")
        vae = self.get_module("vae")

        self.add_stage("conditioning_stage", ConditioningStage())
        self.add_stage("timestep_preparation_stage", TimestepPreparationStage(scheduler=scheduler))
        self.add_stage("latent_preparation_stage", LatentPreparationStage(scheduler=scheduler, transformer=transformer))
        self.add_stage("image_latent_preparation_stage", MatrixGame2ImageVAEEncodingStage(vae=vae))
        self.add_stage(
            "denoising_stage",
            DenoisingStage(
                transformer=transformer,
                transformer_2=self.get_module("transformer_2", None),
                scheduler=scheduler,
            ),
        )
        self.add_stage("decoding_stage", DecodingStage(vae=vae))


# Legacy alias for HF model_index.json files that still declare
# ``"_class_name": "MatrixGamePipeline"``.
class MatrixGamePipeline(MatrixGame2I2VPipeline):
    pass


EntryClass = [MatrixGame2I2VPipeline, MatrixGamePipeline]
