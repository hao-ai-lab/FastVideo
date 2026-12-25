# SPDX-License-Identifier: Apache-2.0
import torch

from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.base import PipelineStage
from fastvideo.pipelines.stages.validators import StageValidators as V
from fastvideo.pipelines.stages.validators import VerificationResult


class ConditioningStage(PipelineStage):
    @torch.no_grad()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        return batch

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        res = VerificationResult()
        if not batch.prompt_embeds:
            batch.do_classifier_free_guidance = False
            return res
        res.add_check("do_classifier_free_guidance", batch.do_classifier_free_guidance, V.bool_value)
        res.add_check("guidance_scale", batch.guidance_scale, V.positive_float)
        res.add_check("prompt_embeds", batch.prompt_embeds, V.list_not_empty)
        res.add_check(
            "negative_prompt_embeds",
            batch.negative_prompt_embeds,
            lambda x: not batch.do_classifier_free_guidance or V.list_not_empty(x),
        )
        return res

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        res = VerificationResult()
        if not batch.prompt_embeds:
            batch.do_classifier_free_guidance = False
            return res
        res.add_check("prompt_embeds", batch.prompt_embeds, V.list_not_empty)
        return res
