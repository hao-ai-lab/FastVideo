# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 end to end through ``VideoGenerator`` with a random-weight DiT and text encoder.

Covers what the component parity tests do not: the registry and loaders on a
converted repo layout, the pipeline stages wired together, joint video/audio
denoising with packed CFG under sequence parallelism, the real Wan2.2 and
Stable Audio decoders, and muxing a 12.5 fps video with its soundtrack.

Uses two GPUs when available (about 13 GB each) and ``MAGI2_FASTVIDEO_DIR``
(converter output) for the VAE, audio VAE, tokenizer and scheduler.

``test_tiny_magi2_1080p_refiner...`` adds a random-weight refiner and the real
Turbo VAE (``refine_enabled=True``): 249 frames at 1088x1920, muxed at 25 fps
with the preview's 10 s soundtrack (about 45 GB on one GPU).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.local_tests.magi2._common import require_cuda
from tests.local_tests.magi2.test_magi2_real_weights_parity import FASTVIDEO_DIR, _require

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _build_tiny(tmp_path: Path, *extra: str) -> Path:
    tiny = tmp_path / "magi2-tiny"
    env = dict(os.environ, PYTHONPATH=f"{_REPO_ROOT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    subprocess.run([sys.executable, "-m", "tests.local_tests.magi2._tiny_repo",
                    str(FASTVIDEO_DIR), str(tiny), *extra],
                   cwd=_REPO_ROOT,
                   env=env,
                   check=True)
    return tiny


def test_tiny_magi2_generates_video_with_audio(tmp_path):
    require_cuda()
    _require(FASTVIDEO_DIR)
    av = pytest.importorskip("av")

    tiny = _build_tiny(tmp_path)

    from fastvideo import VideoGenerator

    generator = VideoGenerator.from_pretrained(
        str(tiny),
        num_gpus=min(2, torch.cuda.device_count()),
        use_fsdp_inference=False,
        dit_cpu_offload=False,
        vae_cpu_offload=False,
        text_encoder_cpu_offload=True,
    )
    try:
        prompt = (_REPO_ROOT / "assets" / "prompts" / "magi2_preview_t2v.json").read_text()
        result = generator.generate({
            "prompt": prompt,
            "sampling": {
                "seed": 42,
                "num_inference_steps": 2
            },
            "output": {
                "output_path": str(tmp_path / "out"),
                "output_video_name": "magi2_tiny",
                "save_video": True,
            },
        })
    finally:
        generator.shutdown()

    assert list(result.samples.shape) == [1, 3, 125, 512, 896]
    assert torch.isfinite(result.samples).all()
    assert result.audio_sample_rate == 44100

    assert result.video_path == str(tmp_path / "out" / "magi2_tiny.mp4")
    with av.open(result.video_path) as container:
        video = container.streams.video[0]
        audio = container.streams.audio[0]
        assert (video.width, video.height, video.frames) == (896, 512, 125)
        assert video.average_rate == 12.5
        assert float(video.duration * video.time_base) == pytest.approx(10.0)
        assert (audio.rate, audio.codec_context.channels) == (44100, 2)
        assert float(audio.duration * audio.time_base) == pytest.approx(10.0, abs=0.05)


def test_tiny_magi2_1080p_refiner_generates_25fps_video_with_audio(tmp_path):
    require_cuda()
    _require(FASTVIDEO_DIR / "transformer_2")
    _require(FASTVIDEO_DIR / "turbo_vae")
    av = pytest.importorskip("av")

    tiny = _build_tiny(tmp_path, "--refiner")

    from fastvideo import VideoGenerator

    generator = VideoGenerator.from_pretrained(
        str(tiny),
        num_gpus=1,
        use_fsdp_inference=False,
        dit_cpu_offload=False,
        vae_cpu_offload=False,
        text_encoder_cpu_offload=True,
        refine_enabled=True,
        refine_num_inference_steps=2,
    )
    try:
        prompt = (_REPO_ROOT / "assets" / "prompts" / "magi2_preview_t2v.json").read_text()
        result = generator.generate({
            "prompt": prompt,
            "sampling": {
                "seed": 42,
                "num_inference_steps": 2
            },
            "output": {
                "output_path": str(tmp_path / "out"),
                "output_video_name": "magi2_tiny_1080p",
                "save_video": True,
            },
        })
    finally:
        generator.shutdown()

    assert list(result.samples.shape) == [1, 3, 249, 1088, 1920]
    assert torch.isfinite(result.samples).all()
    assert result.audio_sample_rate == 44100

    with av.open(result.video_path) as container:
        video = container.streams.video[0]
        audio = container.streams.audio[0]
        assert (video.width, video.height, video.frames) == (1920, 1088, 249)
        assert video.average_rate == 25
        assert float(video.duration * video.time_base) == pytest.approx(9.96)
        assert (audio.rate, audio.codec_context.channels) == (44100, 2)
        assert float(audio.duration * audio.time_base) == pytest.approx(10.0, abs=0.05)
