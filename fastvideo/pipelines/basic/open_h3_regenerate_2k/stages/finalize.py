# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.pipelines.basic.open_h3_regenerate_2k.draft_video import DRAFT_FRAMES
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.base import PipelineStage
from fastvideo.pipelines.stages.validators import StageValidators as V
from fastvideo.pipelines.stages.validators import VerificationResult


class Regenerate2KFinalizeStage(PipelineStage):
    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        res = VerificationResult()
        res.add_check("output", batch.output, V.with_dims(5))
        return res

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        res = VerificationResult()
        res.add_check("output", batch.output, V.with_dims(5))
        return res

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        batch.output = batch.output[:, :, :DRAFT_FRAMES]
        batch.prompt_embeds = []
        batch.latents = None
        batch.audio_latents = None
        for k in [key for key in batch.extra if key.startswith("minimax_h3_")]:
            del batch.extra[k]
        return batch


__all__ = ["Regenerate2KFinalizeStage"]
