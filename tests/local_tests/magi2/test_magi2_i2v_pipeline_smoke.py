# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 image-to-video end to end through ``VideoGenerator`` (random-weight DiT).

Same tiny converted repo as ``test_magi2_pipeline_smoke.py``. One generator
serves a text-to-video and an image-to-video request with the same seed: the
request's ``image_path`` must reach the reference-image stage (real Wan2.2
VAE encoder), add the image block to every packed step under sequence
parallelism and change the result, and a later text-to-video request must be
unaffected by the earlier image.

Uses two GPUs when available (about 13 GB each), ``MAGI2_FASTVIDEO_DIR`` and
the official checkout's ``assets/sample_000.jpeg``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import torch

from tests.local_tests.magi2._common import require_cuda
from tests.local_tests.magi2.test_magi2_i2v_parity import _sample
from tests.local_tests.magi2.test_magi2_real_weights_parity import FASTVIDEO_DIR, _require

_REPO_ROOT = Path(__file__).resolve().parents[3]


def test_tiny_magi2_i2v_conditions_on_image(tmp_path):
    require_cuda()
    _require(FASTVIDEO_DIR)
    image_path = str(_sample("sample_000.jpeg"))

    tiny = tmp_path / "magi2-tiny"
    env = dict(os.environ, PYTHONPATH=f"{_REPO_ROOT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    subprocess.run([sys.executable, "-m", "tests.local_tests.magi2._tiny_repo",
                    str(FASTVIDEO_DIR), str(tiny)],
                   cwd=_REPO_ROOT,
                   env=env,
                   check=True)

    from fastvideo import VideoGenerator

    generator = VideoGenerator.from_pretrained(
        str(tiny),
        num_gpus=min(2, torch.cuda.device_count()),
        use_fsdp_inference=False,
        dit_cpu_offload=False,
        vae_cpu_offload=False,
        text_encoder_cpu_offload=True,
    )

    def run(name: str, image: str | None):
        request = {
            "prompt": "A girl walks through a misty forest toward the sea.",
            "sampling": {
                "seed": 42,
                "num_inference_steps": 2
            },
            "output": {
                "output_path": str(tmp_path / "out"),
                "output_video_name": name,
                "save_video": False,
            },
        }
        if image is not None:
            request["inputs"] = {"image_path": image}
        return generator.generate(request)

    try:
        t2v = run("t2v", None)
        i2v = run("i2v", image_path)
        t2v_again = run("t2v_again", None)
    finally:
        generator.shutdown()

    assert list(i2v.samples.shape) == [1, 3, 125, 512, 896]
    assert torch.isfinite(i2v.samples).all()
    assert i2v.audio_sample_rate == 44100
    assert not torch.equal(i2v.samples, t2v.samples)
    assert torch.equal(t2v_again.samples, t2v.samples)
