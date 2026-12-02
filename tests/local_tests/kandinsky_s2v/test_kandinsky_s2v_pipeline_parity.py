# SPDX-License-Identifier: Apache-2.0
"""Kandinsky S2V end-to-end pipeline parity against the Diffusers modular pipeline.

Both pipelines run on the same inputs (a synthetic reference
frame and a synthetic 6 s speech track, so two chunks and one FramePack memory
hand-over) and the same seed. Every link is compared on its own, so a failure
names the first one that moved: the Qwen2.5-Omni prompt and speech embeddings,
the CLIP pooled embedding, the reference latent, each chunk's latents, and the
decoded video. On an H100 they are all bit-identical.

Two things are matched or the comparison reports a deviation that is not one:

* the cuDNN SDPA backend is off, as FastVideo turns it off on import (the
  reference process turns it off too, so both sides pick the same kernels);
* the prompt is stripped, as ``VideoGenerator.generate_video`` strips it (the
  Diffusers ``DEFAULT_PROMPT`` ends with a space, which is one more token).

The weights must be a local copy whose directory name carries the registry
markers (``KANDINSKY_S2V_DIFFUSERS_PATH``, see README.md); the reference needs
a Diffusers that provides Kandinsky S2V (``KANDINSKY_S2V_DIFFUSERS_REPO_PATH``).
The reference runs in a subprocess (``diffusers_reference.py``): a Diffusers
checkout must not share a process with the installed Diffusers FastVideo's own
classes were built from.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import PIL.Image
import pytest
import torch

from fastvideo import envs
from tests.local_tests.kandinsky_s2v import diffusers_reference

_DEFAULT_WEIGHTS_DIR = "official_weights/kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers"
SEED = 1024
NUM_INFERENCE_STEPS = 16
SPEECH_SECONDS = 6.0  # two 5 s chunks
TRACK_RATE = 44100  # resampled to 16 kHz by both pipelines


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _write_inputs(tmp_path: Path) -> tuple[Path, Path]:
    """A 1280x704 frame (not a bucket's aspect, so the cover-resize and crop run) and a stereo speech-like track."""
    import soundfile

    image = PIL.Image.merge("RGB", [
        PIL.Image.radial_gradient("L").resize((1280, 704)),
        PIL.Image.linear_gradient("L").resize((1280, 704)),
        PIL.Image.linear_gradient("L").rotate(90).resize((1280, 704)),
    ])
    image_path = tmp_path / "reference.png"
    image.save(image_path)

    t = np.arange(int(SPEECH_SECONDS * TRACK_RATE)) / TRACK_RATE
    # A voiced-like signal: harmonics of a gliding pitch, amplitude-modulated at a syllable rate.
    pitch = 120 + 40 * np.sin(2 * np.pi * 0.5 * t)
    phase = 2 * np.pi * np.cumsum(pitch) / TRACK_RATE
    voice = sum(np.sin(k * phase) / k for k in range(1, 8)) * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)).clip(0)
    track = (0.3 * voice / np.abs(voice).max()).astype(np.float32)
    audio_path = tmp_path / "speech.wav"
    soundfile.write(audio_path, np.stack([track, 0.8 * track], axis=1), TRACK_RATE)
    return image_path, audio_path


def _reference(model_path: str, image_path: Path, audio_path: Path, prompt: str, tmp_path: Path) -> dict | None:
    """The Diffusers links, from a subprocess; None when no Diffusers with Kandinsky S2V is available."""
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(prompt)
    out_path = tmp_path / "reference.pt"
    command = [
        sys.executable,
        diffusers_reference.__file__, model_path,
        str(image_path),
        str(audio_path),
        str(prompt_file),
        str(NUM_INFERENCE_STEPS),
        str(SEED),
        str(out_path),
        os.getenv("KANDINSKY_S2V_DIFFUSERS_REPO_PATH", ""),
    ]
    process = subprocess.run(command, capture_output=True, text=True)
    if process.returncode == diffusers_reference.NO_REFERENCE_EXIT_CODE:
        return None
    if process.returncode != 0:
        raise RuntimeError(f"reference failed with code {process.returncode}\nSTDERR:\n{process.stderr[-4000:]}")
    return torch.load(out_path, weights_only=True)


def _fastvideo(model_path: str, image_path: Path, audio_path: Path, prompt: str, monkeypatch) -> dict:
    from fastvideo.configs.pipelines.kandinsky_s2v import KandinskyS2VDistilledConfig
    from fastvideo.distributed import cleanup_dist_env_and_memory, maybe_init_distributed_environment_and_model_parallel
    from fastvideo.fastvideo_args import FastVideoArgs
    from fastvideo.pipelines import ForwardBatch, build_pipeline
    from fastvideo.pipelines.basic.kandinsky_s2v import stages as S

    with ExitStack() as stack:
        stack.enter_context(envs.FASTVIDEO_ATTENTION_BACKEND.override("TORCH_SDPA"))
        for name, value in (("MASTER_ADDR", "127.0.0.1"), ("MASTER_PORT", str(_free_port())), ("RANK", "0"),
                            ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")):
            stack.enter_context(envs.override_external(name, value))
        stack.callback(cleanup_dist_env_and_memory)
        maybe_init_distributed_environment_and_model_parallel(1, 1)

        args = FastVideoArgs(model_path=model_path,
                             num_gpus=1,
                             pipeline_config=KandinskyS2VDistilledConfig(),
                             dit_cpu_offload=False,
                             dit_layerwise_offload=False,
                             text_encoder_cpu_offload=False,
                             vae_cpu_offload=False,
                             use_fsdp_inference=False)
        pipeline = build_pipeline(args)
        pipeline.post_init()  # creates the stages, which forward would otherwise do lazily

        # The chunk latents live only between the denoising and decoding stages; catch them on the way.
        captured: dict = {}
        denoise = pipeline._stage_name_mapping["denoising_stage"]
        denoise_forward = denoise.forward

        def capture(batch, fastvideo_args):
            batch = denoise_forward(batch, fastvideo_args)
            captured["latent_chunks"] = [c.cpu() for c in batch.extra[S.EXTRA_LATENT_CHUNKS]]
            return batch

        monkeypatch.setattr(denoise, "forward", capture)

        batch = ForwardBatch(data_type="video",
                             prompt=prompt,
                             image_path=str(image_path),
                             audio_path=str(audio_path),
                             seed=SEED,
                             height=512,
                             width=768,
                             num_frames=125,
                             fps=25,
                             num_inference_steps=NUM_INFERENCE_STEPS,
                             guidance_scale=1.0)
        with torch.inference_mode():
            batch = pipeline.forward(batch, args)
        return {
            "prompt_embeds": batch.prompt_embeds[0].cpu(),
            "pooled_prompt_embeds": batch.extra[S.EXTRA_POOLED].cpu(),
            "audio_embeds": batch.extra[S.EXTRA_AUDIO_EMBEDS].cpu(),
            "reference_latents": batch.extra[S.EXTRA_REFERENCE].cpu(),
            "latent_chunks": captured["latent_chunks"],
            "videos": batch.output.float().cpu(),
        }


def test_kandinsky_s2v_pipeline_matches_diffusers(tmp_path, monkeypatch):
    model_path = Path(os.getenv("KANDINSKY_S2V_DIFFUSERS_PATH", _DEFAULT_WEIGHTS_DIR))
    if not (model_path / "modular_model_index.json").is_file():
        pytest.skip(f"Kandinsky S2V weights not found at {model_path}")
    if not torch.cuda.is_available():
        pytest.skip("Kandinsky S2V pipeline parity needs CUDA.")
    from fastvideo.pipelines.basic.kandinsky_s2v.stages import DEFAULT_PROMPT

    prompt = DEFAULT_PROMPT.strip()
    image_path, audio_path = _write_inputs(tmp_path)

    expected = _reference(str(model_path), image_path, audio_path, prompt, tmp_path)
    if expected is None:
        pytest.skip("No Diffusers with Kandinsky S2V: set KANDINSKY_S2V_DIFFUSERS_REPO_PATH. See README.md.")
    actual = _fastvideo(str(model_path), image_path, audio_path, prompt, monkeypatch)

    assert len(expected["latent_chunks"]) == len(actual["latent_chunks"]) == 2
    num_frames = int(SPEECH_SECONDS * 25)
    assert actual["videos"].shape == expected["videos"].shape == (1, 3, num_frames, 512, 768)

    report = []
    for key in ("prompt_embeds", "pooled_prompt_embeds", "audio_embeds", "reference_latents", "latent_chunks",
                "videos"):
        pairs = (list(zip(expected[key], actual[key], strict=True)) if isinstance(expected[key], list) else
                 [(expected[key], actual[key])])
        for i, (ref, ours) in enumerate(pairs):
            assert ours.shape == ref.shape, (key, i, tuple(ours.shape), tuple(ref.shape))
            diff = (ours.float() - ref.float()).abs().max().item()
            report.append(f"{key}[{i}] max|diff| {diff:.3e}")
    print("\n".join(report))
    for key in ("prompt_embeds", "pooled_prompt_embeds", "audio_embeds", "reference_latents"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0, msg=key)
    for i, (ref, ours) in enumerate(zip(expected["latent_chunks"], actual["latent_chunks"], strict=True)):
        torch.testing.assert_close(ours, ref, rtol=0, atol=0, msg=f"latent chunk {i}")
    torch.testing.assert_close(actual["videos"], expected["videos"], rtol=0, atol=0, msg="decoded video")
