# SPDX-License-Identifier: Apache-2.0
"""MOSS-Image SFT and Base share the same sampler."""

from fastvideo.api.presets import InferencePreset, PresetStageSpec

# Width, height at the reference UI's 1024² pixel budget, rounded to the 16-pixel latent grid.
CANVASES = {
    "1:1": (1024, 1024),
    "3:4": (880, 1184),
    "4:3": (1184, 880),
    "16:9": (1360, 768),
    "9:16": (768, 1360),
}

MOSS_IMAGE = InferencePreset(
    name="moss_image",
    version=1,
    model_family="moss_image",
    description="MOSS-Image text-to-image with negative-branch skip-layer guidance",
    workload_type="t2i",
    stage_schemas=(PresetStageSpec(name="denoise",
                                   kind="denoising",
                                   description="Flow-matching Euler steps",
                                   allowed_overrides=frozenset({"num_inference_steps", "guidance_scale"})), ),
    defaults={
        "width": 1024,
        "height": 1024,
        "num_frames": 1,
        "fps": 1,
        "seed": 42,
        "num_inference_steps": 50,
        "guidance_scale": 3.0,
        "negative_prompt": "",
        "max_sequence_length": 4096,
    },
)

ALL_PRESETS = (MOSS_IMAGE, )
