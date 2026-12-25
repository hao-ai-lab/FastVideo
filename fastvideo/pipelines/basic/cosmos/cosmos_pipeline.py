# SPDX-License-Identifier: Apache-2.0
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.models.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
from fastvideo.pipelines.composed_pipeline_base import ComposedPipelineBase
from fastvideo.pipelines.stages import (
    ConditioningStage,
    CosmosDenoisingStage,
    CosmosLatentPreparationStage,
    DecodingStage,
    InputValidationStage,
    TextEncodingStage,
    TimestepPreparationStage,
)

logger = init_logger(__name__)


class Cosmos2VideoToWorldPipeline(ComposedPipelineBase):
    _required_config_modules = ["text_encoder", "tokenizer", "vae", "transformer", "scheduler", "safety_checker"]

    def initialize_pipeline(self, fastvideo_args: FastVideoArgs) -> None:
        sched = FlowMatchEulerDiscreteScheduler(
            shift=fastvideo_args.pipeline_config.flow_shift,
            use_karras_sigmas=True,
        )
        for attr, val in (("sigma_max", 80.0), ("sigma_min", 0.002), ("sigma_data", 1.0)):
            setattr(sched.config, attr, val)
            setattr(sched, attr, val)
        sched.config.final_sigmas_type = "sigma_min"
        self.modules["scheduler"] = sched

    def create_pipeline_stages(self, fastvideo_args: FastVideoArgs) -> None:
        sched = self.get_module("scheduler")
        dit = self.get_module("transformer")
        vae = self.get_module("vae")
        for name, stage in (
            ("input_validation_stage", InputValidationStage()),
            (
                "prompt_encoding_stage",
                TextEncodingStage(
                    text_encoders=[self.get_module("text_encoder")],
                    tokenizers=[self.get_module("tokenizer")],
                ),
            ),
            ("conditioning_stage", ConditioningStage()),
            ("timestep_preparation_stage", TimestepPreparationStage(scheduler=sched)),
            ("latent_preparation_stage", CosmosLatentPreparationStage(scheduler=sched, transformer=dit, vae=vae)),
            ("denoising_stage", CosmosDenoisingStage(transformer=dit, scheduler=sched)),
            ("decoding_stage", DecodingStage(vae=vae)),
        ):
            self.add_stage(stage_name=name, stage=stage)


EntryClass = Cosmos2VideoToWorldPipeline
