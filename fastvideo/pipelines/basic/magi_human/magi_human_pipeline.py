# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

import fastvideo.envs as envs
from fastvideo.configs.models.encoders.t5gemma import T5GemmaEncoderConfig
from fastvideo.configs.models.vaes import OobleckVAEConfig
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.models.encoders.t5gemma import T5GemmaEncoderModel
from fastvideo.models.schedulers.scheduling_flow_unipc_multistep import FlowUniPCMultistepScheduler
from fastvideo.models.vaes.sa_audio import SAAudioVAEModel
from fastvideo.pipelines.basic.magi_human.stages import (
    MagiHumanAudioDecodingStage,
    MagiHumanDenoisingStage,
    MagiHumanLatentPreparationStage,
    MagiHumanReferenceImageStage,
    MagiHumanSRDenoisingStage,
    MagiHumanSRLatentPreparationStage,
)
from fastvideo.pipelines.composed_pipeline_base import ComposedPipelineBase
from fastvideo.pipelines.stages import DecodingStage, InputValidationStage, TextEncodingStage
from fastvideo.utils import maybe_download_model, resolve_hf_token

logger = init_logger(__name__)
_T5_ID, _SA_ID, _VAE_ID = "google/t5gemma-9b-9b-ul2", "stabilityai/stable-audio-open-1.0", "Wan-AI/Wan2.2-TI2V-5B-Diffusers"


class MagiHumanPipeline(ComposedPipelineBase):
    _required_config_modules = ["text_encoder", "tokenizer", "vae", "transformer", "scheduler", "audio_vae"]

    def load_modules(self, fastvideo_args: FastVideoArgs, loaded_modules: dict[str, Any] | None = None) -> dict[str, Any]:
        if token := resolve_hf_token():
            envs.setdefault_external("HF_TOKEN", token)
        local = maybe_download_model(self.model_path)
        idx: dict[str, Any] = {}
        try:
            idx = json.loads((Path(local) / "model_index.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            pass

        deferred = []
        for k in ("text_encoder", "tokenizer", "audio_vae", "vae"):
            spec = idx.get(k)
            if k in self.required_config_modules and not (isinstance(spec, (list, tuple)) and spec and spec[0] is not None):
                self.required_config_modules.remove(k)
                deferred.append(k)
        try:
            mods = super().load_modules(fastvideo_args, loaded_modules)
        finally:
            for k in deferred:
                if k not in self.required_config_modules:
                    self.required_config_modules.append(k)

        def _has(k: str) -> bool:
            if mods.get(k) is not None:
                return True
            if loaded_modules and k in loaded_modules:
                mods[k] = loaded_modules[k]
                return True
            return False

        if not _has("text_encoder"):
            c = T5GemmaEncoderConfig()
            c.arch_config.t5gemma_model_path = _T5_ID
            mods["text_encoder"] = T5GemmaEncoderModel(c)
        if not _has("tokenizer"):
            mods["tokenizer"] = AutoTokenizer.from_pretrained(_T5_ID)
        if not _has("audio_vae"):
            ac = OobleckVAEConfig()
            ac.pretrained_path = _SA_ID
            mods["audio_vae"] = SAAudioVAEModel(ac)
        if not _has("vae"):
            mods["vae"] = self._load_video_vae(fastvideo_args)
        return mods

    def _load_video_vae(self, fastvideo_args: FastVideoArgs) -> Any:
        from fastvideo.models.loader.component_loader import VAELoader

        bundled = Path(self.model_path) / "vae"
        if bundled.is_dir() and (bundled / "config.json").is_file():
            return VAELoader().load(str(bundled), fastvideo_args)
        from huggingface_hub import snapshot_download

        snap = snapshot_download(repo_id=_VAE_ID, allow_patterns=["vae/*"])
        vdir = os.path.join(snap, "vae")
        if not os.path.isdir(vdir):
            raise RuntimeError(f"snapshot_download returned {snap} without a vae/ subfolder.")
        return VAELoader().load(vdir, fastvideo_args)

    def initialize_pipeline(self, fastvideo_args: FastVideoArgs) -> None:
        del fastvideo_args
        self.modules["scheduler"] = FlowUniPCMultistepScheduler()

    def create_pipeline_stages(self, fastvideo_args: FastVideoArgs) -> None:
        self._add_base_stages(fastvideo_args)
        self._add_decode_stages()

    def _add_base_stages(self, fastvideo_args: FastVideoArgs) -> None:
        pc, arch = fastvideo_args.pipeline_config, fastvideo_args.pipeline_config.dit_config.arch_config
        self.add_stage("input_validation_stage", InputValidationStage())
        self.add_stage("prompt_encoding_stage", TextEncodingStage([self.get_module("text_encoder")], [self.get_module("tokenizer")]))
        self._add_ref_stage(fastvideo_args)
        self.add_stage("latent_preparation_stage", MagiHumanLatentPreparationStage(
            tuple(pc.vae_stride), pc.z_dim, tuple(arch.patch_size), pc.fps, pc.t5_gemma_target_length, pc.coords_style, pc.text_offset, arch.audio_in_channels,
        ))
        self.add_stage("denoising_stage", MagiHumanDenoisingStage(
            self.get_module("transformer"), self.get_module("scheduler"), tuple(arch.patch_size), arch.video_in_channels,
            arch.audio_in_channels, pc.video_txt_guidance_scale, pc.audio_txt_guidance_scale, pc.cfg_number, pc.coords_style,
            pc.video_guidance_high_t_threshold, pc.video_guidance_low_t_value,
        ))

    def _add_decode_stages(self) -> None:
        self.add_stage("decoding_stage", DecodingStage(vae=self.get_module("vae"), pipeline=self))
        self.add_stage("audio_decoding_stage", MagiHumanAudioDecodingStage(self.get_module("audio_vae")))

    def _add_ref_stage(self, fastvideo_args: FastVideoArgs) -> None:
        del fastvideo_args


class MagiHumanI2VPipeline(MagiHumanPipeline):
    def _add_ref_stage(self, fastvideo_args: FastVideoArgs) -> None:
        self.add_stage("reference_image_stage", MagiHumanReferenceImageStage(self.get_module("vae"), fastvideo_args.pipeline_config.vae_stride[1]))


class MagiHumanSRPipeline(MagiHumanPipeline):
    _required_config_modules = ["text_encoder", "tokenizer", "vae", "transformer", "sr_transformer", "scheduler", "audio_vae"]

    def create_pipeline_stages(self, fastvideo_args: FastVideoArgs) -> None:
        self._add_base_stages(fastvideo_args)
        pc, arch = fastvideo_args.pipeline_config, fastvideo_args.pipeline_config.dit_config.arch_config
        sr = self.get_module("sr_transformer")
        loc = tuple(getattr(pc, "sr_local_attn_layers", ()))
        if loc and hasattr(sr, "configure_local_attention"):
            sr.configure_local_attention(loc, frame_receptive_field=pc.frame_receptive_field)
        self.add_stage("sr_latent_preparation_stage", MagiHumanSRLatentPreparationStage(
            self.get_module("vae"), tuple(pc.vae_stride), tuple(arch.patch_size), pc.noise_value, pc.sr_audio_noise_scale, pc.sr_height, pc.sr_width, pc.vae_stride[1],
        ))
        self.add_stage("sr_denoising_stage", MagiHumanSRDenoisingStage(
            sr, self.get_module("scheduler"), tuple(arch.patch_size), arch.video_in_channels, arch.audio_in_channels,
            pc.sr_num_inference_steps, pc.sr_video_txt_guidance_scale, pc.use_cfg_trick, pc.cfg_trick_start_frame, pc.cfg_trick_value, pc.cfg_number, "v1",
        ))
        self._add_decode_stages()


class MagiHumanSRI2VPipeline(MagiHumanSRPipeline):
    def _add_ref_stage(self, fastvideo_args: FastVideoArgs) -> None:
        self.add_stage("reference_image_stage", MagiHumanReferenceImageStage(self.get_module("vae"), fastvideo_args.pipeline_config.vae_stride[1]))


class MagiHumanSR1080pPipeline(MagiHumanSRPipeline):
    pass


class MagiHumanSR1080pI2VPipeline(MagiHumanSRI2VPipeline):
    pass


EntryClass = [
    MagiHumanPipeline,
    MagiHumanI2VPipeline,
    MagiHumanSRPipeline,
    MagiHumanSRI2VPipeline,
    MagiHumanSR1080pPipeline,
    MagiHumanSR1080pI2VPipeline,
]
