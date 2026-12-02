# SPDX-License-Identifier: Apache-2.0
"""Kandinsky S2V 1.0 speech-to-video pipeline (pi-Flow distilled checkpoints).

An avatar video from a reference frame plus a speech track; the whole figure is
animated, not only the head. The speech is a condition, not an output: the
saved video carries the input track. See ``stages.py`` for the stage chain.
"""
from __future__ import annotations

from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.pipelines.basic.kandinsky_s2v.stages import (
    KandinskyS2VConditioningStage,
    KandinskyS2VDecodingStage,
    KandinskyS2VDenoisingStage,
    KandinskyS2VInputStage,
    KandinskyS2VReferenceStage,
    sp_rank,
    sp_world_size,
)
from fastvideo.pipelines.composed_pipeline_base import ComposedPipelineBase
from fastvideo.pipelines.stages.text_encoding import TextEncodingStage


class KandinskyS2VDistilledPipeline(ComposedPipelineBase):

    _required_config_modules = [
        "scheduler",
        "text_encoder",
        "text_encoder_2",
        "tokenizer",
        "tokenizer_2",
        "transformer",
        "vae",
    ]

    @property
    def required_config_modules(self) -> list[str]:
        # Under sequence parallelism only rank 0 encodes the prompt and the speech and broadcasts the
        # embeddings (KandinskyS2VConditioningStage), so the other ranks skip the 7B Qwen2.5-Omni Thinker.
        # CLIP stays: its loader broadcasts weights across the ranks, so every rank must load it.
        # The distributed environment is up before the modules load.
        if sp_world_size() > 1 and sp_rank() != 0:
            return [name for name in self._required_config_modules if name != "text_encoder"]
        return self._required_config_modules

    def create_pipeline_stages(self, fastvideo_args: FastVideoArgs) -> None:
        self.add_stage(stage_name="input_validation_stage", stage=KandinskyS2VInputStage())

        # CLIP goes through the shared text encoding (offload, tokenizer settings); the
        # Omni Thinker is driven by the conditioning stage, which also needs the speech.
        clip_stage = TextEncodingStage(
            text_encoders=[self.get_module("text_encoder"),
                           self.get_module("text_encoder_2")],
            tokenizers=[self.get_module("tokenizer"), self.get_module("tokenizer_2")],
        )
        self.add_stage(stage_name="conditioning_stage",
                       stage=KandinskyS2VConditioningStage(
                           text_encoder=self.get_module("text_encoder"),
                           tokenizer=self.get_module("tokenizer"),
                           clip_stage=clip_stage,
                       ))

        self.add_stage(stage_name="reference_encoding_stage",
                       stage=KandinskyS2VReferenceStage(vae=self.get_module("vae")))

        self.add_stage(stage_name="denoising_stage",
                       stage=KandinskyS2VDenoisingStage(
                           transformer=self.get_module("transformer"),
                           scheduler=self.get_module("scheduler"),
                       ))

        self.add_stage(stage_name="decoding_stage",
                       stage=KandinskyS2VDecodingStage(vae=self.get_module("vae"), pipeline=self))


EntryClass = KandinskyS2VDistilledPipeline
