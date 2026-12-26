# SPDX-License-Identifier: Apache-2.0
"""SSIM regression test for Kandinsky S2V 1.0 Lite-distill (speech-to-video).

A reference frame plus a 5 s speech track, with a fixed seed, compared against a
device-specific reference video via MS-SSIM. The track makes two 5 s chunks, so
the FramePack memory hand-over between chunks is covered; the video is trimmed to
the track (125 frames at 25 fps).

The output size and length follow the inputs, not the request: the bucket closest
to the frame's aspect (512x768 here) and the track's length. ``height``,
``width`` and ``num_frames`` below only satisfy the generator's argument checks,
so the full-quality tier is the same run.

Generating and uploading the reference video needs a GPU run against the
checkpoint plus the fastvideo/tests/ssim/reference_videos_cli.py upload flow
documented in fastvideo/tests/ssim/AGENTS.md; until then this fails with the
usual missing-reference message (or xfails in bootstrap mode).
"""
import os

import pytest

from fastvideo.logger import init_logger
from fastvideo.pipelines.basic.kandinsky_s2v.presets import KANDINSKY_S2V_DISTILLED
from fastvideo.pipelines.basic.kandinsky_s2v.stages import DEFAULT_PROMPT
from fastvideo.tests.ssim.inference_similarity_utils import (
    resolve_inference_device_reference_folder,
    run_image_to_video_similarity_test,
)

logger = init_logger(__name__)

REQUIRED_GPUS = 1

device_reference_folder = resolve_inference_device_reference_folder(logger)

_PRESET_DEFAULTS = KANDINSKY_S2V_DISTILLED.defaults

KANDINSKY_S2V_PARAMS = {
    "num_gpus": 1,
    "model_path": "kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers",
    "height": _PRESET_DEFAULTS["height"],
    "width": _PRESET_DEFAULTS["width"],
    "num_frames": _PRESET_DEFAULTS["num_frames"],
    "num_inference_steps": _PRESET_DEFAULTS["num_inference_steps"],
    "guidance_scale": _PRESET_DEFAULTS["guidance_scale"],
    "seed": 1024,
    "sp_size": 1,
    "tp_size": 1,
    "fps": _PRESET_DEFAULTS["fps"],
}

KANDINSKY_S2V_MODEL_TO_PARAMS = {
    "Kandinsky-S2V-1.0-Lite-distill-Diffusers": KANDINSKY_S2V_PARAMS,
}
FULL_QUALITY_KANDINSKY_S2V_MODEL_TO_PARAMS = KANDINSKY_S2V_MODEL_TO_PARAMS

# (prompt, reference frame, speech track): the reference prompt, a 1184x880 frame
# and Wan2.2's 5.02 s example speech.
KANDINSKY_S2V_TEST_CASES = [
    (
        DEFAULT_PROMPT.strip(),
        "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/astronaut.jpg",
        "https://raw.githubusercontent.com/Wan-Video/Wan2.2/main/examples/talk.wav",
    ),
]


@pytest.mark.parametrize(("prompt", "image_path", "audio_path"), KANDINSKY_S2V_TEST_CASES)
@pytest.mark.parametrize("attention_backend_name", ["TORCH_SDPA"])
@pytest.mark.parametrize("model_id", list(KANDINSKY_S2V_MODEL_TO_PARAMS.keys()))
def test_kandinsky_s2v_inference_similarity(
    prompt: str,
    image_path: str,
    audio_path: str,
    attention_backend_name: str,
    model_id: str,
) -> None:
    pytest.importorskip("librosa", reason="Kandinsky S2V decodes the speech track with librosa")
    run_image_to_video_similarity_test(
        logger=logger,
        script_dir=os.path.dirname(os.path.abspath(__file__)),
        device_reference_folder=device_reference_folder,
        prompt=prompt,
        image_path=image_path,
        attention_backend_name=attention_backend_name,
        model_id=model_id,
        default_params_map=KANDINSKY_S2V_MODEL_TO_PARAMS,
        full_quality_params_map=FULL_QUALITY_KANDINSKY_S2V_MODEL_TO_PARAMS,
        min_acceptable_ssim=0.95,
        # As in examples/inference/basic/basic_kandinsky_s2v.py: no FSDP inference, and the 7B
        # Qwen2.5-Omni encoder offloaded between encodes so the run fits a 48 GB GPU.
        init_kwargs_override={
            "revision": "ed1a9b2cd3c61e967d590df3897e6c43a7487bf6",
            "use_fsdp_inference": False,
            "text_encoder_cpu_offload": True,
            "pin_cpu_memory": True,
        },
        generation_kwargs_override={"audio_path": audio_path},
    )
