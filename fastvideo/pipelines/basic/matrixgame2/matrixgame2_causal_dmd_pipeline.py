# SPDX-License-Identifier: Apache-2.0
import torch

from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.pipelines import ComposedPipelineBase, ForwardBatch, LoRAPipeline
from fastvideo.pipelines.stages import (
    ConditioningStage,
    DecodingStage,
    InputValidationStage,
    LatentPreparationStage,
    MatrixGame2CausalDenoisingStage,
    MatrixGame2ImageEncodingStage,
    TextEncodingStage,
)
from fastvideo.pipelines.stages.image_encoding import MatrixGame2ImageVAEEncodingStage

logger = init_logger(__name__)

_PRE_DENOISE_STAGES = (
    "input_validation_stage",
    "prompt_encoding_stage",
    "image_encoding_stage",
    "conditioning_stage",
    "latent_preparation_stage",
    "image_latent_preparation_stage",
)


class MatrixGame2CausalDMDPipeline(LoRAPipeline, ComposedPipelineBase):
    _required_config_modules = ["vae", "transformer", "scheduler", "image_encoder", "image_processor"]

    def create_pipeline_stages(self, fastvideo_args: FastVideoArgs) -> None:
        del fastvideo_args
        self.add_stage("input_validation_stage", InputValidationStage())

        text_enc, tokenizer = self.get_module("text_encoder", None), self.get_module("tokenizer", None)
        if text_enc is not None and tokenizer is not None:
            self.add_stage("prompt_encoding_stage", TextEncodingStage(text_encoders=[text_enc], tokenizers=[tokenizer]))

        img_enc, img_proc = self.get_module("image_encoder", None), self.get_module("image_processor", None)
        if img_enc is not None and img_proc is not None:
            self.add_stage("image_encoding_stage",
                           MatrixGame2ImageEncodingStage(image_encoder=img_enc, image_processor=img_proc))

        scheduler = self.get_module("scheduler")
        transformer = self.get_module("transformer", None)
        vae = self.get_module("vae")

        self.add_stage("conditioning_stage", ConditioningStage())
        self.add_stage("latent_preparation_stage", LatentPreparationStage(scheduler=scheduler, transformer=transformer))
        self.add_stage("image_latent_preparation_stage", MatrixGame2ImageVAEEncodingStage(vae=vae))
        self.add_stage(
            "denoising_stage",
            MatrixGame2CausalDenoisingStage(
                transformer=self.get_module("transformer"),
                transformer_2=self.get_module("transformer_2", None),
                scheduler=scheduler,
                pipeline=self,
                vae=vae,
            ),
        )
        self.add_stage("decoding_stage", DecodingStage(vae=vae))
        logger.info("MatrixGame2CausalDMDPipeline initialized with action support")

    @torch.no_grad()
    def streaming_reset(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs):
        if not self.post_init_called:
            self.post_init()
        for name in _PRE_DENOISE_STAGES:
            stage = self._stage_name_mapping.get(name)
            if stage is not None:
                batch = stage.forward(batch, fastvideo_args)
        self._stage_name_mapping["denoising_stage"].streaming_reset(batch, fastvideo_args)
        self._vae_cache = None

    def streaming_step(self, keyboard_action, mouse_action) -> ForwardBatch:
        denoiser = self._stage_name_mapping["denoising_stage"]
        ctx = denoiser._streaming_ctx
        assert ctx is not None, "streaming_ctx must be set"
        start_idx = ctx.start_index
        batch = denoiser.streaming_step(keyboard_action, mouse_action)
        end_idx = ctx.start_index
        if end_idx > start_idx:
            decoder = self._stage_name_mapping["decoding_stage"]
            frames, self._vae_cache = decoder.streaming_decode(
                batch.latents[:, :, start_idx:end_idx, :, :],
                ctx.fastvideo_args,
                cache=self._vae_cache,
                is_first_chunk=(start_idx == 0),
            )
            batch.output = frames
        else:
            batch.output = None
        return batch

    def streaming_clear(self) -> None:
        denoiser = self._stage_name_mapping.get("denoising_stage")
        if denoiser is not None and hasattr(denoiser, "streaming_clear"):
            denoiser.streaming_clear()
        self._vae_cache = None


# Legacy alias for HF model_index.json files that still declare
# ``"_class_name": "MatrixGameCausalDMDPipeline"``.
class MatrixGameCausalDMDPipeline(MatrixGame2CausalDMDPipeline):
    pass


EntryClass = [MatrixGame2CausalDMDPipeline, MatrixGameCausalDMDPipeline]
