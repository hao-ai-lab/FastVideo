# SPDX-License-Identifier: Apache-2.0
"""Inference presets for MAGI-2 Preview."""

from fastvideo.api.presets import InferencePreset, PresetStageSpec

_DENOISE_STAGE = PresetStageSpec(
    name="denoise",
    kind="denoising",
    description="MAGI-2 preview joint video/audio denoising",
    allowed_overrides=frozenset({"num_inference_steps", "guidance_scale"}),
)

# The release's 540p preset: a 512x896 preview latent grid (32 x 32 x 56),
# 10 s of video decoded at 12.5 fps (125 frames) with generated audio,
# 100 flow-UniPC steps, video CFG 5.0 (audio CFG 7.0 lives on the pipeline
# config). 10 s is the only duration the model supports.
MAGI2_PREVIEW_540P = InferencePreset(
    name="magi2_preview_540p",
    version=1,
    model_family="magi2",
    description="MAGI-2 Preview text-to-video with audio, 540p, 10 s",
    workload_type="t2v",
    stage_schemas=(_DENOISE_STAGE, ),
    defaults={
        "height": 512,
        "width": 896,
        "num_frames": 125,
        "fps": 12.5,
        "num_inference_steps": 100,
        "guidance_scale": 5.0,
        "negative_prompt": "",
    },
)

_REFINE_STAGE = PresetStageSpec(
    name="refine",
    kind="super_resolution",
    description="MAGI-2 1080p refiner (video only) and Turbo VAE decode",
)

# The release's 1080p preset: the 540p preview above, then the refiner on a
# 1920x1088 grid at twice the frame rate (63 latent frames, 249 frames at
# 25 fps), 5 flow-UniPC steps (shift 5), video CFG 2.0, decoded with the
# Turbo VAE. The refiner runs when the generator is built with
# ``refine_enabled=True``; its settings are pipeline-config fields
# (``Magi2T2VConfig.refiner_*``) that ``refine_num_inference_steps`` and
# ``refine_guidance_scale`` on the generator override, so ``stage_defaults``
# only documents them.
MAGI2_REFINER_1080P = InferencePreset(
    name="magi2_refiner_1080p",
    version=1,
    model_family="magi2",
    description="MAGI-2 Preview text-to-video with audio, 1080p via the refiner, 10 s",
    workload_type="t2v",
    stage_schemas=(_DENOISE_STAGE, _REFINE_STAGE),
    defaults=dict(MAGI2_PREVIEW_540P.defaults),
    stage_defaults={
        "refine": {
            "height": 1088,
            "width": 1920,
            "num_inference_steps": 5,
            "guidance_scale": 2.0,
        },
    },
)

ALL_PRESETS = (MAGI2_PREVIEW_540P, MAGI2_REFINER_1080P)

__all__ = ["ALL_PRESETS", "MAGI2_PREVIEW_540P", "MAGI2_REFINER_1080P"]
