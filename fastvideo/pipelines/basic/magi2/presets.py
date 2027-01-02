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

ALL_PRESETS = (MAGI2_PREVIEW_540P, )

__all__ = ["ALL_PRESETS", "MAGI2_PREVIEW_540P"]
