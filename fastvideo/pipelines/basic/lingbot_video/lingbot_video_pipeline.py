# SPDX-License-Identifier: Apache-2.0
from typing import Any

from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.pipelines import ComposedPipelineBase, LoRAPipeline
from fastvideo.pipelines.basic.lingbot_video.stages import (
    LingBotVideoDenoisingStage,
    LingBotVideoInputValidationStage,
    LingBotVideoLatentPreparationStage,
    LingBotVideoRefinerPreparationStage,
)
from fastvideo.pipelines.stages import (
    ConditioningStage,
    DecodingStage,
    TextEncodingStage,
    TimestepPreparationStage,
)


class LingBotVideoPipeline(LoRAPipeline, ComposedPipelineBase):
    is_video_pipeline = True
    _required_config_modules = ["text_encoder", "tokenizer", "vae", "transformer", "scheduler"]

    def load_modules(
        self,
        fastvideo_args: FastVideoArgs,
        loaded_modules: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        model_index = self._load_config(self.model_path)
        required = list(type(self)._required_config_modules)
        if "transformer_2" in model_index and getattr(fastvideo_args, "refine_enabled", None) is not False:
            required.append("transformer_2")
            fastvideo_args.pipeline_config.vae_config.load_encoder = True
        self._required_config_modules = required
        return super().load_modules(fastvideo_args, loaded_modules)

    def initialize_pipeline(self, fastvideo_args: FastVideoArgs) -> None:
        shift = fastvideo_args.pipeline_config.flow_shift
        if shift is None:
            raise ValueError("LingBot-Video requires a flow shift")
        self.get_module("scheduler").set_shift(float(shift))

    def create_pipeline_stages(self, fastvideo_args: FastVideoArgs) -> None:
        del fastvideo_args
        refiner = self.get_module("transformer_2")
        scheduler = self.get_module("scheduler")
        transformer = self.get_module("transformer")
        vae = self.get_module("vae")

        self.add_stage("input_validation_stage", LingBotVideoInputValidationStage(refiner_enabled=refiner is not None))
        self.add_stage(
            "prompt_encoding_stage",
            TextEncodingStage(
                text_encoders=[self.get_module("text_encoder")],
                tokenizers=[self.get_module("tokenizer")],
            ),
        )
        self.add_stage("conditioning_stage", ConditioningStage())
        self.add_stage("timestep_preparation_stage", TimestepPreparationStage(scheduler=scheduler))
        self.add_stage("latent_preparation_stage", LingBotVideoLatentPreparationStage(transformer=transformer))
        self.add_stage("denoising_stage", LingBotVideoDenoisingStage(transformer=transformer, scheduler=scheduler))
        self.add_stage("decoding_stage", DecodingStage(vae=vae, pipeline=self))
        if refiner is not None:
            self.add_stage("refiner_preparation_stage", LingBotVideoRefinerPreparationStage(vae=vae,
                                                                                            scheduler=scheduler))
            self.add_stage("refiner_denoising_stage",
                           LingBotVideoDenoisingStage(transformer=refiner, scheduler=scheduler, refiner=True))
            self.add_stage("refiner_decoding_stage", DecodingStage(vae=vae, pipeline=self))


EntryClass = LingBotVideoPipeline
