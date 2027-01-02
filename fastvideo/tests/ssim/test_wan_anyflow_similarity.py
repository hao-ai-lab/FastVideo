# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from fastvideo.logger import init_logger
from fastvideo.tests.ssim.inference_similarity_utils import (
    DEVICE_MAPPINGS,
    run_text_to_video_similarity_test,
)
from fastvideo.tests.ssim.reference_utils import get_cuda_device_name, resolve_device_reference_folder

logger = init_logger(__name__)
REQUIRED_GPUS = 1

MODEL_ID = "AnyFlow-Wan2.1-T2V-1.3B-Diffusers"
MODEL_REVISION = "4c2ec05c7fa4dbafbca131ad32430905c7ff2974"
PROMPT = ("An astronaut runs smoothly and appears almost weightless on the lunar surface, "
          "as seen from a low-angle shot that highlights the vast, desolate background of the moon. "
          "The moon's craters and rocky terrain are clearly visible, creating a stark contrast against "
          "the running astronaut who moves with graceful, fluid motions.")

_ANYFLOW_PARAMS = {
    "model_path": f"nvidia/{MODEL_ID}",
    "num_gpus": REQUIRED_GPUS,
    "height": 480,
    "width": 832,
    "num_frames": 81,
    "fps": 16,
    "num_inference_steps": 4,
    "guidance_scale": 1.0,
    "seed": 42,
}
ANYFLOW_MODEL_TO_PARAMS = {"AnyFlow-Wan2.1-T2V-1.3B-Diffusers": _ANYFLOW_PARAMS}


@pytest.mark.parametrize("model_id", list(ANYFLOW_MODEL_TO_PARAMS))
def test_wan_anyflow_similarity(model_id: str) -> None:
    device_name = get_cuda_device_name()
    device_folder = resolve_device_reference_folder(
        DEVICE_MAPPINGS,
        device_name=device_name,
        logger=logger,
    )
    if device_folder is None:
        pytest.skip(f"No AnyFlow SSIM reference layout for {device_name}")
    run_text_to_video_similarity_test(
        logger=logger,
        script_dir=str(Path(__file__).resolve().parent),
        device_reference_folder=device_folder,
        prompt=PROMPT,
        attention_backend_name="TORCH_SDPA",
        model_id=model_id,
        default_params_map=ANYFLOW_MODEL_TO_PARAMS,
        full_quality_params_map=ANYFLOW_MODEL_TO_PARAMS,
        min_acceptable_ssim=0.98,
        init_kwargs_override={
            "revision": MODEL_REVISION,
            "use_fsdp_inference": False,
            "text_encoder_cpu_offload": True,
        },
    )
