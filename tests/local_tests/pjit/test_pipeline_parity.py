# SPDX-License-Identifier: Apache-2.0
"""Compare single-image and batched FastVideo generation with Linum's reference.

Set PJIT_RUN_CUDA_PARITY=1 for the Linum CLI with native noise, or PJIT_RUN_MPS_PARITY=1
for the Metal reference helper. Set PJIT_REFERENCE_ROOT to the pinned Linum checkout.
Set PJIT_MODEL_DIR / PJIT_QWEN_MODEL_DIR to local official weights or cache the
pinned Hub snapshots below. Run pytest -s to see output paths and pixel metrics.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from huggingface_hub import snapshot_download
from PIL import Image

from fastvideo.tests.utils import compute_video_ssim_torchvision

ROOT = Path(__file__).resolve().parents[3]
REFERENCE_REVISION = "95403933f3727abe947977c75915a53292e1d841"
PARITY_SCOPE = "pipeline"
IMAGE_SIZE = (864, 1216)


def _weights(env: str, repo: str, revision: str) -> str:
    if local := os.environ.get(env):
        path = Path(local).resolve()
        assert path.is_dir(), f"{env}={path} does not exist"
        return str(path)
    return snapshot_download(repo, revision=revision, local_files_only=True)


@pytest.mark.parametrize("device", [
    pytest.param("cuda", marks=pytest.mark.skipif(os.environ.get("PJIT_RUN_CUDA_PARITY") != "1",
                                                   reason="set PJIT_RUN_CUDA_PARITY=1 on CUDA")),
    pytest.param("mps", marks=pytest.mark.skipif(os.environ.get("PJIT_RUN_MPS_PARITY") != "1",
                                                  reason="set PJIT_RUN_MPS_PARITY=1 on Metal")),
])
@pytest.mark.parametrize("seeds", [
    pytest.param([2], id="single"),
    pytest.param([2, 3], id="batched"),
])
def test_pjit_official_pipeline(tmp_path, device, seeds):
    available = torch.cuda.is_available() if device == "cuda" else torch.backends.mps.is_available()
    assert available, f"Requested PJiT parity requires {device}"
    assert "PJIT_REFERENCE_ROOT" in os.environ, "Set PJIT_REFERENCE_ROOT to Linum's reference checkout"
    upstream = Path(os.environ["PJIT_REFERENCE_ROOT"]).resolve()
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    assert revision == REFERENCE_REVISION, f"Unexpected Linum reference revision {revision}"
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "generate.py", "pjit_21k"], cwd=upstream, check=True)
    weights = _weights("PJIT_MODEL_DIR", "Linum-AI/pjit-21k", "251725ad9a0618f0a4ba3cdf4a488d35312be352")
    qwen = _weights("PJIT_QWEN_MODEL_DIR", "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
    ref_dir = tmp_path / "linum"
    native_png = tmp_path / "fastvideo.png"
    if device == "cuda":
        subprocess.run([
            sys.executable, "generate.py", "--weights", weights, "--qwen_model_path", qwen, "--no_upsample",
            "--aspect_ratio", "tall", "--seeds", ",".join(map(str, seeds)), "--sampling_steps", "50",
            "--guidance_scale", "15", "--native_noise", "--attention_backend", "sdpa", "--out_dir", str(ref_dir),
        ], cwd=upstream, check=True)
    else:
        subprocess.run([
            sys.executable, str(Path(__file__).with_name("run_linum_mps.py")), "--reference", str(upstream),
            "--weights", weights, "--qwen", qwen, "--output-dir", str(ref_dir), "--seeds", *map(str, seeds),
        ], check=True)
    # Use the literal caption saved by Linum, without invoking a prompt upsampler.
    recipe = json.loads((ref_dir / "prompt.json").read_text())
    assert recipe["seeds"] == seeds and recipe["upsampled"] is False
    # Python starts with the example's directory on sys.path. An editable install
    # can otherwise resolve fastvideo from a different worktree.
    native_env = os.environ.copy()
    native_env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), native_env.get("PYTHONPATH"))))
    native_env["FASTVIDEO_ATTENTION_BACKEND"] = "TORCH_SDPA"
    subprocess.run([
        sys.executable, str(ROOT / "examples/inference/basic/basic_pjit_21k.py"), "--model-path", weights,
        "--qwen-model-path", qwen, "--prompt", recipe["caption"],
        "--width", str(IMAGE_SIZE[0]), "--height", str(IMAGE_SIZE[1]),
        "--steps", "50", "--seed", str(seeds[0]), "--num-images", str(len(seeds)), "--output", str(native_png),
    ], cwd=ROOT, env=native_env, check=True)

    assert set(tmp_path.glob("*.png")) == {native_png}
    for seed, output in zip(seeds, _comparison_pngs(native_png, len(seeds)), strict=True):
        _assert_image_parity(ref_dir / f"seed_{seed}.png", output, device, seed)


def _comparison_pngs(native_png: Path, batch_size: int) -> list[Path]:
    if batch_size == 1:
        return [native_png]

    # The parity batch fits in one row with torchvision's default two-pixel padding.
    width, height = IMAGE_SIZE
    padding = 2
    stride = width + padding
    tiles_dir = native_png.parent / "fastvideo_tiles"
    tiles_dir.mkdir()
    tiles = []
    with Image.open(native_png) as grid:
        assert grid.mode == "RGB"
        assert grid.size == (batch_size * stride + padding, height + 2 * padding)
        for index in range(batch_size):
            left = padding + index * stride
            path = tiles_dir / f"tile_{index}.png"
            grid.crop((left, padding, left + width, padding + height)).save(path)
            tiles.append(path)
    return tiles


def _assert_image_parity(ref_png: Path, native_png: Path, device: str, seed: int) -> None:
    with Image.open(ref_png) as ref, Image.open(native_png) as native:
        assert ref.size == native.size == IMAGE_SIZE
        assert ref.mode == native.mode == "RGB"
        delta = np.abs(np.asarray(ref, dtype=np.int16) - np.asarray(native, dtype=np.int16))
    ms_ssim = float(compute_video_ssim_torchvision(str(ref_png), str(native_png))[0])
    report = {
        "seed": seed,
        "reference_png": str(ref_png), "fastvideo_png": str(native_png),
        "device": torch.cuda.get_device_name() if device == "cuda" else "mps", "torch": torch.__version__, "ms_ssim": ms_ssim,
        "max_abs_8bit": int(delta.max()), "mean_abs_8bit": float(delta.mean()),
        "identical_rgb_pixel_fraction": float((delta == 0).all(axis=-1).mean()),
    }
    print(json.dumps(report, indent=2))
    if device == "mps":
        assert not delta.any(), f"Same-device MPS reference and FastVideo RGB pixels differ: {report}"
    else:
        assert ms_ssim >= 0.98, report
