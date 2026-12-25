# SPDX-License-Identifier: Apache-2.0
from diffusers import EDMEulerScheduler

from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.pipelines.composed_pipeline_base import ComposedPipelineBase
from fastvideo.pipelines.stages import (
    DecodingStage,
    Gen3CCFGPolicyStage,
    Gen3CConditioningStage,
    Gen3CDenoisingStage,
    Gen3CLatentPreparationStage,
    InputValidationStage,
    TextEncodingStage,
    TimestepPreparationStage,
)

logger = init_logger(__name__)


class Gen3CPipeline(ComposedPipelineBase):
    _required_config_modules = ["text_encoder", "tokenizer", "vae", "transformer", "scheduler"]

    def initialize_pipeline(self, fastvideo_args: FastVideoArgs) -> None:
        sched = self.modules.get("scheduler")
        if sched is not None and hasattr(sched, "precondition_inputs"):
            return
        # GEN3C denoising uses EDM preconditioning terms. The converted
        # model_index may point to FlowMatch scheduler configs that don't
        # expose precondition_inputs, so force the official EDM scheduler here.
        logger.warning(
            "Replacing loaded scheduler (%s) with EDMEulerScheduler for GEN3C parity.",
            type(sched).__name__ if sched is not None else "None",
        )
        self.modules["scheduler"] = EDMEulerScheduler(
            sigma_max=80.0,
            sigma_min=0.0002,
            sigma_data=float(getattr(fastvideo_args.pipeline_config, "sigma_data", 0.5)),
        )

    def create_pipeline_stages(self, fastvideo_args: FastVideoArgs) -> None:
        sched = self.get_module("scheduler")
        dit = self.get_module("transformer")
        vae = self.get_module("vae")
        for name, stage in (
            ("cfg_policy_stage", Gen3CCFGPolicyStage()),
            ("input_validation_stage", InputValidationStage()),
            (
                "prompt_encoding_stage",
                TextEncodingStage(
                    text_encoders=[self.get_module("text_encoder")],
                    tokenizers=[self.get_module("tokenizer")],
                ),
            ),
            ("conditioning_stage", Gen3CConditioningStage(vae=vae)),
            ("timestep_preparation_stage", TimestepPreparationStage(scheduler=sched)),
            ("latent_preparation_stage", Gen3CLatentPreparationStage(scheduler=sched, transformer=dit, vae=vae)),
            ("denoising_stage", Gen3CDenoisingStage(transformer=dit, scheduler=sched)),
            ("decoding_stage", DecodingStage(vae=vae)),
        ):
            self.add_stage(stage_name=name, stage=stage)


EntryClass = Gen3CPipeline
