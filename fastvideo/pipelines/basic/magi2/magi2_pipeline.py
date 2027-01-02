# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 Preview text-to-video pipeline (540p, or 1080p with the refiner).

Stage chain: input validation -> Qwen3.5 prompt encoding -> video + audio
noise -> packed CFG denoising -> [1080p: refiner] -> Wan2.2 or Turbo VAE
video decode -> Stable Audio waveform decode. Image-to-video is not part of
this pipeline yet.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastvideo.configs.models.vaes import OobleckVAEConfig
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.models.vaes.magi2_turbo_vae import Magi2TurboVAE
from fastvideo.models.vaes.sa_audio import SAAudioVAEModel
from fastvideo.pipelines.basic.magi2.refiner import (Magi2DecodingStage, Magi2PreviewReloadStage, Magi2RefinerStage)
from fastvideo.pipelines.basic.magi2.stages import (Magi2DenoisingStage, Magi2InputValidationStage,
                                                    Magi2LatentPreparationStage, Magi2TextEncodingStage)
from fastvideo.pipelines.basic.magi_human.stages.audio_decoding import MagiHumanAudioDecodingStage
from fastvideo.pipelines.composed_pipeline_base import ComposedPipelineBase
from fastvideo.utils import maybe_download_model

logger = init_logger(__name__)


class Magi2Pipeline(ComposedPipelineBase):

    _required_config_modules = ["text_encoder", "tokenizer", "vae", "transformer", "scheduler"]

    def load_modules(self,
                     fastvideo_args: FastVideoArgs,
                     loaded_modules: dict[str, Any] | None = None) -> dict[str, Any]:
        """Load the standard components, then the Stable Audio autoencoder.

        ``audio_vae/`` holds Stable Audio Open's autoencoder in FastVideo
        ``OobleckVAE`` layout (written by the converter). It is wrapped in the
        lazy ``SAAudioVAEModel`` shared with daVinci-MagiHuman instead of the
        generic audio-decoder loader.
        """
        local_path = Path(maybe_download_model(self.model_path))
        with open(local_path / "model_index.json") as f:
            model_index = json.load(f)
        # The 1080p refiner (transformer_2) and the Turbo VAE are opt-in.
        refine = bool(fastvideo_args.refine_enabled)
        if refine and "transformer_2" not in model_index:
            raise ValueError(f"refine_enabled=True, but {self.model_path} has no transformer_2/ (the refiner); "
                             "re-run convert_magi2_to_fastvideo.py on a snapshot with refiner/.")
        required = list(type(self)._required_config_modules)
        if refine:
            required.append("transformer_2")
        self._required_config_modules = required
        modules = super().load_modules(fastvideo_args, loaded_modules)

        if self._uses_turbo_vae(fastvideo_args):
            if loaded_modules and "turbo_vae" in loaded_modules:
                modules["turbo_vae"] = loaded_modules["turbo_vae"]
            else:
                if "turbo_vae" not in model_index:
                    raise ValueError(f"{self.model_path} has no turbo_vae/; re-run convert_magi2_to_fastvideo.py on a "
                                     "snapshot with turbo_vae/.")
                modules["turbo_vae"] = Magi2TurboVAE.from_pretrained(str(local_path / model_index["turbo_vae"]))

        if loaded_modules and "audio_vae" in loaded_modules:
            modules["audio_vae"] = loaded_modules["audio_vae"]
            return modules
        subfolder = model_index.get("audio_vae", "audio_vae")
        audio_config = OobleckVAEConfig()
        audio_config.pretrained_path = str(local_path / subfolder)
        audio_config.pretrained_subfolder = None
        modules["audio_vae"] = SAAudioVAEModel(audio_config)
        return modules

    @staticmethod
    def _uses_turbo_vae(fastvideo_args: FastVideoArgs) -> bool:
        decoder = fastvideo_args.pipeline_config.video_decoder
        return decoder == "turbo" or (decoder == "auto" and bool(fastvideo_args.refine_enabled))

    def create_pipeline_stages(self, fastvideo_args: FastVideoArgs) -> None:
        self.add_stage(stage_name="input_validation_stage", stage=Magi2InputValidationStage())
        self.add_stage(stage_name="prompt_encoding_stage",
                       stage=Magi2TextEncodingStage(text_encoders=[self.get_module("text_encoder")],
                                                    tokenizers=[self.get_module("tokenizer")]))
        self.add_stage(stage_name="latent_preparation_stage", stage=Magi2LatentPreparationStage())
        refiner = self.get_module("transformer_2") if fastvideo_args.refine_enabled else None
        refiner_stage = None
        if refiner is not None:
            offload = fastvideo_args.pipeline_config.refiner_offload_preview
            refiner_stage = Magi2RefinerStage(transformer=refiner,
                                              scheduler=self.get_module("scheduler"),
                                              preview_transformer=self.get_module("transformer") if offload else None,
                                              pin_memory=fastvideo_args.pin_cpu_memory)
            if offload:
                # The previous request's refinement left the preview DiT in host memory.
                self.add_stage(stage_name="preview_reload_stage", stage=Magi2PreviewReloadStage(refiner_stage))
        self.add_stage(stage_name="denoising_stage",
                       stage=Magi2DenoisingStage(transformer=self.get_module("transformer"),
                                                 scheduler=self.get_module("scheduler")))
        if refiner_stage is not None:
            self.add_stage(stage_name="refiner_stage", stage=refiner_stage)
        turbo_vae = self.get_module("turbo_vae") if self._uses_turbo_vae(fastvideo_args) else None
        self.add_stage(stage_name="decoding_stage",
                       stage=Magi2DecodingStage(vae=self.get_module("vae"), turbo_vae=turbo_vae, pipeline=self))
        self.add_stage(stage_name="audio_decoding_stage",
                       stage=MagiHumanAudioDecodingStage(
                           audio_vae=self.get_module("audio_vae"),
                           time_stretching=fastvideo_args.pipeline_config.audio_time_stretch))


EntryClass = Magi2Pipeline
