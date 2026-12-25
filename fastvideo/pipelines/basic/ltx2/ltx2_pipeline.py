# SPDX-License-Identifier: Apache-2.0
"""
LTX-2 text-to-video pipeline.
"""

import os
from typing import Any

from transformers import AutoTokenizer

from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.models.loader.component_loader import PipelineComponentLoader
from fastvideo.pipelines.lora_pipeline import LoRAPipeline
from fastvideo.pipelines.stages import (DecodingStage, InputValidationStage, LTX2AudioDecodingStage, LTX2DenoisingStage,
                                        LTX2LatentPreparationStage, LTX2RefineInitStage, LTX2RefineLoRAStage,
                                        LTX2TextEncodingStage, LTX2UpsampleStage, STAGE_2_DISTILLED_SIGMA_VALUES)

logger = init_logger(__name__)


def _resolve_refine_path(model_path: str, value: str | None) -> str | None:
    """Resolve a refine component path, preferring paths inside the local
    model snapshot when the value is relative."""
    if value is None or os.path.isabs(value):
        return value
    candidate = os.path.join(model_path, value)
    return candidate if os.path.exists(candidate) else value


def _resolve_refine_upsampler_path(model_path: str, model_index: dict[str, Any]) -> str | None:
    """Resolve the refine upsampler directory for a local model snapshot.

    model_index.json keys ("fastvideo_refine_upsampler_path", then
    "spatial_upsampler") are the documented override and win when present.
    Otherwise probe the snapshot root: published LTX-2 distilled checkpoints
    bundle the upsampler weights on disk (spelled "spatial_upscaler")
    without declaring them in model_index.json.
    """
    path = _resolve_refine_path(model_path, model_index.get("fastvideo_refine_upsampler_path"))
    if path is None and "spatial_upsampler" in model_index:
        path = _resolve_refine_path(model_path, "spatial_upsampler")
    if path is None:
        for dirname in ("spatial_upscaler", "spatial_upsampler"):
            candidate = os.path.join(model_path, dirname)
            if os.path.isdir(candidate):
                return candidate
    return path


def _apply_model_index_refine_defaults(model_path: str, model_index: dict[str, Any], args: FastVideoArgs) -> None:
    """Apply the optional refine defaults that distilled checkpoints embed in model_index.json
    so the pipeline can self-configure without explicit user kwargs."""

    def apply_path(name: str) -> None:
        if getattr(args, name) is None and getattr(args, f"ltx2_{name}") is None:
            setattr(args, f"ltx2_{name}", _resolve_refine_path(model_path, model_index.get(f"fastvideo_{name}")))

    if model_index.get("fastvideo_refine_enabled") is True and args.refine_enabled is None:
        args.ltx2_refine_enabled = True
    if args.refine_upsampler_path is None and args.ltx2_refine_upsampler_path is None:
        args.ltx2_refine_upsampler_path = _resolve_refine_upsampler_path(model_path, model_index)
    apply_path("refine_transformer_path")
    apply_path("refine_lora_path")

    # Only when the caller set neither refine_num_inference_steps nor its LTX-2-specific form, so a
    # bundled default never overwrites explicit intent (e.g. requesting 2-step refinement).
    steps = model_index.get("fastvideo_refine_num_inference_steps")
    if (steps is not None and args.refine_num_inference_steps is None
            and args.ltx2_refine_num_inference_steps == FastVideoArgs.ltx2_refine_num_inference_steps):
        args.ltx2_refine_num_inference_steps = int(steps)
    guidance_scale = model_index.get("fastvideo_refine_guidance_scale")
    if guidance_scale is not None and args.refine_guidance_scale is None:
        args.ltx2_refine_guidance_scale = float(guidance_scale)
    add_noise = model_index.get("fastvideo_refine_add_noise")
    if add_noise is not None and args.refine_add_noise is None:
        args.ltx2_refine_add_noise = bool(add_noise)
    apply_path("refine_noise_path")
    apply_path("refine_audio_noise_path")


def _refine_sigmas(steps: int) -> list[float]:
    """Stage-2 sigma schedule for the two explicitly tested step counts.

    3 steps is the official distilled schedule; 2 steps is a custom reduced schedule for
    faster experimentation. Other values are intentionally rejected to avoid silent
    quality regressions.
    """
    if steps == 3:
        return STAGE_2_DISTILLED_SIGMA_VALUES
    if steps == 2:
        # Explicitly omits 0.725.
        return [STAGE_2_DISTILLED_SIGMA_VALUES[i] for i in (0, 2, 3)]
    logger.warning(
        "For LTX-2 refinement, "
        "ltx2_refine_num_inference_steps=%s is not a tested "
        "setting. Using denoising steps other than 2 or 3 "
        "may cause quality degradation.",
        steps,
    )
    raise ValueError("LTX-2 refinement supports only 2 or 3 denoising steps.")


class LTX2Pipeline(LoRAPipeline):

    _required_config_modules = ["text_encoder", "tokenizer", "transformer", "vae", "audio_vae", "vocoder"]

    def create_pipeline_stages(self, fastvideo_args: FastVideoArgs):
        refine_enabled = fastvideo_args.ltx2_refine_enabled

        self.add_stage("input_validation_stage", InputValidationStage())
        transformer, vae = self.get_module("transformer"), self.get_module("vae")
        self.add_stage(
            "prompt_encoding_stage",
            LTX2TextEncodingStage(text_encoders=[self.get_module("text_encoder")],
                                  tokenizers=[self.get_module("tokenizer")]),
        )
        if refine_enabled:
            self.add_stage("ltx2_refine_init_stage", LTX2RefineInitStage())
        self.add_stage("latent_preparation_stage", LTX2LatentPreparationStage(transformer=transformer, vae=vae))
        self.add_stage("denoising_stage", LTX2DenoisingStage(transformer=transformer))

        if refine_enabled:
            stage2_sigmas = _refine_sigmas(fastvideo_args.ltx2_refine_num_inference_steps)
            transformer_refine = self.get_module("transformer_refine", transformer)
            self.add_stage(
                "ltx2_upsample_stage",
                LTX2UpsampleStage(
                    upsampler=self.get_module("spatial_upsampler"),
                    vae=vae,
                    transformer=transformer_refine,
                    sigmas=stage2_sigmas,
                    add_noise=fastvideo_args.ltx2_refine_add_noise,
                ),
            )
            if fastvideo_args.ltx2_refine_lora_path:
                self.add_stage("ltx2_refine_lora_stage",
                               LTX2RefineLoRAStage(pipeline=self, lora_path=fastvideo_args.ltx2_refine_lora_path))
            self.add_stage(
                "ltx2_refine_denoising_stage",
                LTX2DenoisingStage(
                    transformer=transformer_refine,
                    sigmas_override=stage2_sigmas,
                    num_inference_steps_override=len(stage2_sigmas) - 1,
                    force_guidance_scale=fastvideo_args.ltx2_refine_guidance_scale,
                    initial_audio_latents_key="ltx2_audio_latents",
                ),
            )

        self.add_stage(
            "audio_decoding_stage",
            LTX2AudioDecodingStage(audio_decoder=self.get_module("audio_vae"), vocoder=self.get_module("vocoder")),
        )
        self.add_stage("decoding_stage", DecodingStage(vae=vae))

    def initialize_pipeline(self, fastvideo_args: FastVideoArgs):
        tokenizer = self.get_module("tokenizer")
        if tokenizer is not None:
            tokenizer.padding_side = "left"
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

    def load_modules(
        self,
        fastvideo_args: FastVideoArgs,
        loaded_modules: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        model_index = self._load_config(self.model_path)
        logger.info("Loading pipeline modules from config: %s", model_index)

        _apply_model_index_refine_defaults(self.model_path, model_index, fastvideo_args)

        model_index.pop("_class_name")
        model_index.pop("_diffusers_version")
        model_index.pop("workload_type", None)

        if len(model_index) <= 1:
            raise ValueError("model_index.json must contain at least one pipeline module")

        def load(module_name: str, path: str, library: str) -> Any:
            return PipelineComponentLoader.load_module(
                module_name=module_name,
                component_model_path=path,
                transformers_or_diffusers=library,
                fastvideo_args=fastvideo_args,
            )

        preloaded = loaded_modules or {}
        required_modules = self.required_config_modules
        modules: dict[str, Any] = {}
        gemma_path = os.path.join(self.model_path, "text_encoder", "gemma")

        for module_name, module_spec in model_index.items():
            if not isinstance(module_spec, list) or len(module_spec) < 1:
                continue
            transformers_or_diffusers = module_spec[0]
            if transformers_or_diffusers is None:
                if module_name in self.required_config_modules:
                    self.required_config_modules.remove(module_name)
                continue
            if module_name not in required_modules:
                continue
            if module_name in preloaded:
                modules[module_name] = preloaded[module_name]
                continue

            component_model_path = os.path.join(self.model_path, module_name)
            if module_name == "tokenizer" and not os.path.isdir(component_model_path):
                if not os.path.isdir(gemma_path):
                    raise ValueError("Tokenizer directory missing and Gemma weights "
                                     "were not found.")
                component_model_path = gemma_path

            modules[module_name] = load(module_name, component_model_path, transformers_or_diffusers)
            logger.info("Loaded module %s from %s", module_name, component_model_path)

        if "tokenizer" in required_modules and "tokenizer" not in modules and os.path.isdir(gemma_path):
            modules["tokenizer"] = AutoTokenizer.from_pretrained(gemma_path, local_files_only=True)

        for module_name in required_modules:
            if module_name not in modules or modules[module_name] is None:
                raise ValueError(f"Required module {module_name} was not loaded properly")

        if fastvideo_args.ltx2_refine_enabled:
            upsampler_path = fastvideo_args.ltx2_refine_upsampler_path
            if upsampler_path is None:
                raise ValueError("ltx2_refine_enabled is True but "
                                 "ltx2_refine_upsampler_path was not provided.")
            if not os.path.isdir(upsampler_path):
                raise ValueError("ltx2_refine_upsampler_path must be a directory "
                                 "containing Diffusers-style upsampler weights; "
                                 f"got {upsampler_path}")
            config_path = os.path.join(upsampler_path, "config.json")
            if not os.path.exists(config_path):
                raise ValueError("ltx2_refine_upsampler_path must contain a Diffusers "
                                 f"config.json; missing {config_path}")
            if "spatial_upsampler" in preloaded:
                modules["spatial_upsampler"] = preloaded["spatial_upsampler"]
            else:
                modules["spatial_upsampler"] = load("spatial_upsampler", upsampler_path, "diffusers")
            logger.info("Loaded module spatial_upsampler from %s", upsampler_path)

            transformer_path = fastvideo_args.ltx2_refine_transformer_path
            if "transformer_refine" in preloaded:
                modules["transformer_refine"] = preloaded["transformer_refine"]
            elif transformer_path:
                modules["transformer_refine"] = load("transformer_refine", transformer_path, "diffusers")
                logger.info("Loaded module transformer_refine from %s", transformer_path)

        return modules


EntryClass = LTX2Pipeline
