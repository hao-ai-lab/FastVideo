# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Any

from fastvideo.api.presets import InferencePreset, PresetStageSpec
from fastvideo.pipelines.basic.ltx2.stage_overrides import refine_stage_override_fields

_LTX2_NEGATIVE_PROMPT = ("blurry, out of focus, overexposed, underexposed, low contrast, "
                         "washed out colors, excessive noise, grainy texture, poor lighting, "
                         "flickering, motion blur, distorted proportions, unnatural skin "
                         "tones, deformed facial features, asymmetrical face, missing facial "
                         "features, extra limbs, disfigured hands, wrong hand count, "
                         "artifacts around text, inconsistent perspective, camera shake, "
                         "incorrect depth of field, background too sharp, background clutter, "
                         "distracting reflections, harsh shadows, inconsistent lighting "
                         "direction, color banding, cartoonish rendering, 3D CGI look, "
                         "unrealistic materials, uncanny valley effect, incorrect ethnicity, "
                         "wrong gender, exaggerated expressions, wrong gaze direction, "
                         "mismatched lip sync, silent or muted audio, distorted voice, "
                         "robotic voice, echo, background noise, off-sync audio, incorrect "
                         "dialogue, added dialogue, repetitive speech, jittery movement, "
                         "awkward pauses, incorrect timing, unnatural transitions, "
                         "inconsistent framing, tilted camera, flat lighting, inconsistent "
                         "tone, cinematic oversaturation, stylized filters, or AI artifacts.")

_DENOISE_STAGE = PresetStageSpec("denoise", "denoising", "Main denoising pass",
                                 frozenset({"num_inference_steps", "guidance_scale"}))
_REFINE_STAGE = PresetStageSpec("refine", "refinement", "Latent-upsample + second-pass refine",
                                refine_stage_override_fields())


def _base_defaults(steps: int, stg_block: int, **extra: Any) -> dict[str, Any]:
    # LTX-2.3 base: 30 steps (vs 40 for LTX-2.0 base) + CFG 3.0 + negative
    # prompt; STG perturbs block 28 (vs 29 for LTX-2.0).
    return {
        "seed": 10,
        "height": 512,
        "width": 768,
        "num_frames": 121,
        "fps": 24,
        "guidance_scale": 3.0,
        "num_inference_steps": steps,
        "negative_prompt": _LTX2_NEGATIVE_PROMPT,
        "ltx2_cfg_scale_video": 3.0,
        "ltx2_cfg_scale_audio": 7.0,
        "ltx2_modality_scale_video": 3.0,
        "ltx2_modality_scale_audio": 3.0,
        "ltx2_rescale_scale": 0.7,
        "ltx2_stg_scale_video": 1.0,
        "ltx2_stg_scale_audio": 1.0,
        "ltx2_stg_blocks_video": [stg_block],
        "ltx2_stg_blocks_audio": [stg_block],
        **extra,
    }


def _distilled_defaults(**extra: Any) -> dict[str, Any]:
    return {
        "seed": 10,
        "height": 1024,
        "width": 1536,
        "num_frames": 121,
        "fps": 24,
        "guidance_scale": 1.0,
        "num_inference_steps": 8,
        "negative_prompt": "",
        **extra,
    }


def _preset(name: str,
            description: str,
            defaults: dict[str, Any],
            refine_defaults: dict[str, Any] | None = None) -> InferencePreset:
    if refine_defaults is None:
        return InferencePreset(name, 1, "ltx2", description, "t2v", (_DENOISE_STAGE, ), defaults)
    return InferencePreset(name, 1, "ltx2", description, "t2v", (_DENOISE_STAGE, _REFINE_STAGE), defaults,
                           {"refine": refine_defaults})


LTX2_BASE = _preset("ltx2_base", "LTX-2 base at 512x768", _base_defaults(40, 29))
LTX2_3_BASE = _preset("ltx2_3_base", "LTX-2.3 base at 512x768", _base_defaults(30, 28))
LTX2_DISTILLED = _preset("ltx2_distilled", "LTX-2 distilled at 1024x1536", _distilled_defaults())
LTX2_TWO_STAGE = _preset(
    "ltx2_two_stage",
    "LTX-2 distilled with 2x spatial refine (stage 1 half-res + stage 2 upsample+denoise)",
    _distilled_defaults(),
    {
        "num_inference_steps": 2,
        "guidance_scale": 1.0
    },
)
LTX2_5_DEV = _preset(
    "ltx2_5_dev",
    "LTX-2.5 dev joint video/audio generation at 512x768",
    _base_defaults(30, 28, ltx2_image_crf=18.0, ltx2_use_ancestral_sampler=False),
)
LTX2_5_DISTILLED = _preset(
    "ltx2_5_distilled",
    "LTX-2.5 distilled joint video/audio generation at 1024x1536",
    _distilled_defaults(ltx2_image_crf=18.0, ltx2_use_ancestral_sampler=True),
)
LTX2_5_DISTILLED_TWO_STAGE = _preset(
    "ltx2_5_distilled_two_stage",
    "LTX-2.5 distilled joint video/audio generation with 2x spatial refinement",
    dict(LTX2_5_DISTILLED.defaults),
    {
        "num_inference_steps": 3,
        "guidance_scale": 1.0,
        "image_crf": 18
    },
)

ALL_PRESETS = (
    LTX2_BASE,
    LTX2_3_BASE,
    LTX2_DISTILLED,
    LTX2_TWO_STAGE,
    LTX2_5_DEV,
    LTX2_5_DISTILLED,
    LTX2_5_DISTILLED_TWO_STAGE,
)

__all__ = [
    "ALL_PRESETS",
    "LTX2_BASE",
    "LTX2_3_BASE",
    "LTX2_DISTILLED",
    "LTX2_TWO_STAGE",
    "LTX2_5_DEV",
    "LTX2_5_DISTILLED",
    "LTX2_5_DISTILLED_TWO_STAGE",
]
