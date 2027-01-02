# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 Preview text/image-to-video pipeline (540p, preview DiT only).

Stage chain: input validation -> reference-image encoding (image-to-video
only) -> Qwen3.5 prompt encoding -> video + audio noise -> packed CFG
denoising -> Wan2.2 VAE video decode -> Stable Audio waveform decode. The
1080p refiner and the Turbo VAE are not part of this pipeline yet.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastvideo.configs.models.vaes import OobleckVAEConfig
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.models.vaes.sa_audio import SAAudioVAEModel
from fastvideo.pipelines.basic.magi2.stages import (Magi2DenoisingStage, Magi2InputValidationStage,
                                                    Magi2LatentPreparationStage, Magi2ReferenceImageStage,
                                                    Magi2TextEncodingStage)
from fastvideo.pipelines.basic.magi_human.stages.audio_decoding import MagiHumanAudioDecodingStage
from fastvideo.pipelines.composed_pipeline_base import ComposedPipelineBase
from fastvideo.pipelines.stages import DecodingStage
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
        if fastvideo_args.use_fsdp_inference and fastvideo_args.sp_size > 1:
            raise ValueError("MAGI-2 does not support use_fsdp_inference with more than one GPU: sequence parallelism "
                             "already gives each GPU its own slice of the experts. Set use_fsdp_inference=False.")
        modules = super().load_modules(fastvideo_args, loaded_modules)
        if loaded_modules and "audio_vae" in loaded_modules:
            modules["audio_vae"] = loaded_modules["audio_vae"]
            return modules
        local_path = Path(maybe_download_model(self.model_path))
        with open(local_path / "model_index.json") as f:
            subfolder = json.load(f).get("audio_vae", "audio_vae")
        audio_config = OobleckVAEConfig()
        audio_config.pretrained_path = str(local_path / subfolder)
        audio_config.pretrained_subfolder = None
        modules["audio_vae"] = SAAudioVAEModel(audio_config)
        return modules

    def create_pipeline_stages(self, fastvideo_args: FastVideoArgs) -> None:
        self.add_stage(stage_name="input_validation_stage", stage=Magi2InputValidationStage())
        self.add_stage(stage_name="reference_image_stage", stage=Magi2ReferenceImageStage(vae=self.get_module("vae")))
        self.add_stage(stage_name="prompt_encoding_stage",
                       stage=Magi2TextEncodingStage(text_encoders=[self.get_module("text_encoder")],
                                                    tokenizers=[self.get_module("tokenizer")]))
        self.add_stage(stage_name="latent_preparation_stage", stage=Magi2LatentPreparationStage())
        self.add_stage(stage_name="denoising_stage",
                       stage=Magi2DenoisingStage(transformer=self.get_module("transformer"),
                                                 scheduler=self.get_module("scheduler")))
        self.add_stage(stage_name="decoding_stage", stage=DecodingStage(vae=self.get_module("vae"), pipeline=self))
        self.add_stage(stage_name="audio_decoding_stage",
                       stage=MagiHumanAudioDecodingStage(
                           audio_vae=self.get_module("audio_vae"),
                           time_stretching=fastvideo_args.pipeline_config.audio_time_stretch))


EntryClass = Magi2Pipeline
