# SPDX-License-Identifier: Apache-2.0
"""Kandinsky S2V 1.0 model family pipeline presets."""

from fastvideo.api.presets import InferencePreset, PresetStageSpec

_DENOISE_STAGE = PresetStageSpec(
    name="denoise",
    kind="denoising",
    description="pi-Flow sampling of each 5 s chunk",
    allowed_overrides=frozenset({"num_inference_steps"}),
)

# The distilled checkpoints sample 16 pi-Flow segments per chunk, with
# classifier-free guidance distilled into the student (guidance_scale 1.0).
# height / width / num_frames are placeholders: the size follows the reference
# frame (the pipeline config's resolution grid) and the length the speech track.
KANDINSKY_S2V_DISTILLED = InferencePreset(
    name="kandinsky_s2v_distilled",
    version=1,
    model_family="kandinsky_s2v",
    description="Kandinsky S2V 1.0 speech-to-video, pi-Flow distilled (Lite-distill, Pro-distill)",
    workload_type="i2v",
    stage_schemas=(_DENOISE_STAGE, ),
    defaults={
        "height": 512,
        "width": 768,
        "num_frames": 125,
        "fps": 25,
        "guidance_scale": 1.0,
        "num_inference_steps": 16,
        "seed": 1024,
    },
)

ALL_PRESETS = (KANDINSKY_S2V_DISTILLED, )
