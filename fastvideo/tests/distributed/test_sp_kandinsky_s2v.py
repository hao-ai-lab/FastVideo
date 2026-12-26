# SPDX-License-Identifier: Apache-2.0
"""Forward parity of Kandinsky S2V sequence parallelism against one rank.

A tiny random model over a packed ``[memory | ref | visual]`` sequence of 210
tokens (24 per latent frame): on two ranks the split falls mid-frame inside the
noisy tail, so the frame-aligned speech cross-attention sees a partial frame on
both sides; on four ranks the sequence is also tail-padded (210 % 4 != 0).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys

import pytest
import torch
import torch.distributed as dist
from torch.testing import assert_close

from fastvideo.configs.models.dits.kandinsky_s2v import KandinskyS2VArchConfig, KandinskyS2VConfig
from fastvideo.distributed import (
    cleanup_dist_env_and_memory,
    maybe_init_distributed_environment_and_model_parallel,
)
from fastvideo.forward_context import set_forward_context
from fastvideo.models.dits.kandinsky_s2v import KandinskyS2VTransformer3DModel
from fastvideo.pipelines.basic.kandinsky_s2v.stages import audio_rope_pos, memory_rope_pos

SEED = 20261112
DURATION, HEIGHT, WIDTH = 5, 8, 12  # latent frames and size: 24 tokens per frame
NUM_AUDIO_TOKENS = 1 + (DURATION - 1) * 4
NUM_TEXT_TOKENS = 7


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _build_tiny_config() -> KandinskyS2VConfig:
    """Two visual blocks, both with the speech adapter; four heads divide over two and four ranks."""
    arch_config = KandinskyS2VArchConfig(
        in_visual_dim=4,
        out_visual_dim=4,
        in_text_dim=24,
        in_text_dim2=12,
        in_audio_dim=20,
        time_dim=32,
        model_dim=64,
        ff_dim=128,
        num_text_blocks=1,
        num_audio_blocks=1,
        num_visual_blocks=2,
        axes_dims=(4, 6, 6),
        audio_inject_layers=(0, 1),
    )
    return KandinskyS2VConfig(arch_config=arch_config)


def _initialize_model_parameters(model: torch.nn.Module) -> None:
    torch.manual_seed(SEED + 1)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.ndim <= 1:
                if name.endswith("weight") and "norm" in name:
                    parameter.fill_(1.0)
                else:
                    parameter.normal_(0.0, 0.02)
                continue
            torch.nn.init.xavier_uniform_(parameter)


def _build_inputs(arch: KandinskyS2VArchConfig, device: torch.device) -> dict:
    generator = torch.Generator(device="cpu").manual_seed(SEED + 2)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator).to(device)

    # [1x, 2x, 4x], each cropped to whole patches of its scale.
    memory = [
        randn(2, HEIGHT, WIDTH, arch.in_visual_dim),
        randn(4, HEIGHT, WIDTH, arch.in_visual_dim),
        randn(24, HEIGHT, WIDTH // 8 * 8, arch.in_visual_dim),
    ]
    patch = arch.patch_size
    return {
        "hidden_states": randn(1, DURATION, HEIGHT, WIDTH, arch.in_visual_dim),
        "encoder_hidden_states": randn(1, NUM_TEXT_TOKENS, arch.in_text_dim),
        "timestep": torch.tensor([600.0], device=device),
        "audio_hidden_states": randn(1, NUM_AUDIO_TOKENS, arch.in_audio_dim),
        "reference_hidden_states": randn(1, 1, HEIGHT, WIDTH, arch.in_visual_dim),
        "memory_hidden_states": tuple(m.unsqueeze(0) for m in reversed(memory)),
        "pooled_projections": randn(1, arch.in_text_dim2),
        "visual_rope_pos": [
            torch.arange(DURATION, device=device),
            torch.arange(HEIGHT // patch[1], device=device),
            torch.arange(WIDTH // patch[2], device=device),
        ],
        "reference_rope_pos": [
            torch.tensor([arch.index_rope_ref_image], device=device),
            torch.arange(HEIGHT // patch[1], device=device),
            torch.arange(WIDTH // patch[2], device=device),
        ],
        "memory_rope_pos": tuple(reversed(memory_rope_pos(arch, memory, device))),
        "text_rope_pos": torch.arange(NUM_TEXT_TOKENS, device=device),
        "audio_rope_pos": audio_rope_pos(NUM_AUDIO_TOKENS, DURATION, device),
        "scale_factor": (1.0, 2.0, 2.0),
    }


def _run_worker(sp_size: int, output_path: Path) -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    _seed_everything(SEED)

    try:
        maybe_init_distributed_environment_and_model_parallel(1, sp_size)
        config = _build_tiny_config()
        model = KandinskyS2VTransformer3DModel(config=config, hf_config={}).to(device=device, dtype=torch.float32)
        _initialize_model_parameters(model)
        model.eval()

        with torch.inference_mode(), set_forward_context(current_timestep=0, attn_metadata=None):
            output = model(**_build_inputs(config.arch_config, device))
        assert torch.isfinite(output).all()
        if rank == 0:
            torch.save({"output": output.detach().cpu()}, output_path)
        dist.barrier()
    finally:
        cleanup_dist_env_and_memory()


def _run_torchrun(script_path: Path, sp_size: int, output_path: Path) -> None:
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes",
        "1",
        "--nproc_per_node",
        str(sp_size),
        "--master_port",
        os.environ.get("MASTER_PORT") or str(_free_port()),
        str(script_path),
        "--sp-worker",
        "--sp-size",
        str(sp_size),
        "--output",
        str(output_path),
    ]
    # Both runs inherit the same environment, so they pick the same attention backend.
    process = subprocess.run(command, capture_output=True, text=True)
    if process.returncode != 0:
        raise RuntimeError(f"sp={sp_size} worker failed with code {process.returncode}\n"
                           f"STDOUT:\n{process.stdout}\n"
                           f"STDERR:\n{process.stderr}")


@pytest.mark.parametrize("sp_size", [2, 4])
def test_sp_forward_matches_single_rank(tmp_path: Path, sp_size: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("This test requires CUDA.")
    if torch.cuda.device_count() < sp_size:
        pytest.skip(f"This test requires at least {sp_size} CUDA devices.")

    script_path = Path(__file__).resolve()
    single_path = tmp_path / "single_rank_output.pt"
    sp_path = tmp_path / f"sp{sp_size}_output.pt"
    _run_torchrun(script_path, 1, single_path)
    _run_torchrun(script_path, sp_size, sp_path)

    single_output = torch.load(single_path, map_location="cpu", weights_only=True)["output"]
    sp_output = torch.load(sp_path, map_location="cpu", weights_only=True)["output"]
    assert single_output.shape == (1, DURATION, HEIGHT, WIDTH, 4)
    assert_close(sp_output, single_output, atol=1e-5, rtol=1e-5)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sp-worker", action="store_true")
    parser.add_argument("--sp-size", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if not args.sp_worker:
        raise SystemExit("This module is intended to be run by pytest.")
    if args.sp_size is None or args.output is None:
        raise SystemExit("--sp-size and --output are required in worker mode.")
    _run_worker(sp_size=args.sp_size, output_path=Path(args.output))
