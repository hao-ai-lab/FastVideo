# SPDX-License-Identifier: Apache-2.0
import numpy as np

from fastvideo.api.presets import InferencePreset, PresetStageSpec


def _sigmas(n: int) -> list[float]:
    return np.linspace(1.0, 0.0, n + 1).tolist()[:-1]


_DENOISE_STAGE = PresetStageSpec(
    name="denoise",
    kind="denoising",
    description="Main denoising pass",
    allowed_overrides=frozenset({"num_inference_steps", "guidance_scale"}),
)

_SR_STAGE = PresetStageSpec(
    name="sr",
    kind="super_resolution",
    description="Super-resolution upscaling pass",
    allowed_overrides=frozenset({"num_inference_steps"}),
)


def _hy15_preset(
        name: str,
        desc: str,
        workload: str,
        height: int,
        width: int,
        guidance: float,
        steps: int,
        *,
        stages: tuple[PresetStageSpec, ...] = (_DENOISE_STAGE, ),
        stage_defaults: dict | None = None,
) -> InferencePreset:
    return InferencePreset(
        name=name,
        version=1,
        model_family="hunyuan15",
        description=desc,
        workload_type=workload,
        stage_schemas=stages,
        defaults={
            "height": height,
            "width": width,
            "num_frames": 121,
            "fps": 24,
            "guidance_scale": guidance,
            "num_inference_steps": steps,
            "negative_prompt": "",
            "sigmas": _sigmas(steps),
        },
        stage_defaults=stage_defaults or {},
    )


HUNYUAN15_T2V_480P = _hy15_preset("hunyuan15_t2v_480p", "HunyuanVideo 1.5 T2V at 480p", "t2v", 480, 848, 6.0, 50)
HUNYUAN15_T2V_720P = _hy15_preset("hunyuan15_t2v_720p", "HunyuanVideo 1.5 T2V at 720p", "t2v", 720, 1280, 6.0, 50)
HUNYUAN15_I2V_480P_DISTILLED = _hy15_preset("hunyuan15_i2v_480p_distilled", "HunyuanVideo 1.5 I2V 480p step-distilled",
                                            "i2v", 720, 1280, 1.0, 12)
HUNYUAN15_I2V_720P_DISTILLED = _hy15_preset("hunyuan15_i2v_720p_distilled", "HunyuanVideo 1.5 I2V 720p distilled",
                                            "i2v", 720, 1280, 1.0, 50)
HUNYUAN15_SR_1080P = _hy15_preset(
    "hunyuan15_sr_1080p",
    "HunyuanVideo 1.5 SR to 1080p (two-stage)",
    "t2v",
    480,
    848,
    1.0,
    12,
    stages=(_DENOISE_STAGE, _SR_STAGE),
    stage_defaults={"sr": {
        "height_sr": 1072,
        "width_sr": 1920,
        "num_inference_steps": 8
    }},
)

ALL_PRESETS = (
    HUNYUAN15_T2V_480P,
    HUNYUAN15_T2V_720P,
    HUNYUAN15_I2V_480P_DISTILLED,
    HUNYUAN15_I2V_720P_DISTILLED,
    HUNYUAN15_SR_1080P,
)
