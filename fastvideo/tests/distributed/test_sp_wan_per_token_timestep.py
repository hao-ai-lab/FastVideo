# SPDX-License-Identifier: Apache-2.0
"""Sequence-parallel Wan forward with a per-token ``[batch, seq_len]`` timestep.

Wan2.2 TI2V (image-conditioned) and Lucy Edit pass one timestep per token.
With ``sp_size > 1`` the transformer shards the token sequence after patch
embedding, so the per-token modulation has to be sharded the same way. The
test runs a tiny randomly initialised model on CPU (gloo) with SP=1 and SP=2
and checks the SP=2 output matches the single-rank output.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from fastvideo import envs

SEED = 2026
SP_WORLD_SIZE = 2


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _run_worker(output_path: Path, height: int, width: int) -> None:
    from fastvideo import platforms
    from fastvideo.distributed import (cleanup_dist_env_and_memory,
                                       maybe_init_distributed_environment_and_model_parallel)
    from fastvideo.forward_context import set_forward_context
    from fastvideo.models.wan.config import WanVideoArchConfig, WanVideoConfig
    from fastvideo.models.wan.transformer import WanTransformer3DModel
    from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
    from fastvideo.platforms.cpu import CpuPlatform

    # Keep the workers on CPU/gloo even when the host exposes GPUs: pin the
    # platform and the local device resolver (same as test_sp_matrixgame2.py)
    # so distributed init picks gloo and the SP group stays on CPU.
    from fastvideo.distributed import parallel_state
    platforms._current_platform = CpuPlatform()
    parallel_state.get_local_torch_device = lambda: torch.device("cpu")

    sp_size = int(os.environ.get("WORLD_SIZE", "1"))
    try:
        maybe_init_distributed_environment_and_model_parallel(1, sp_size)

        arch_config = WanVideoArchConfig(
            num_attention_heads=4,
            attention_head_dim=8,
            in_channels=4,
            out_channels=4,
            text_dim=16,
            freq_dim=16,
            ffn_dim=64,
            num_layers=2,
            patch_size=(1, 2, 2),
            rope_max_seq_len=64,
        )
        config = WanVideoConfig(arch_config=arch_config)
        hf_config = {
            name: getattr(config, name)
            for name in ("num_attention_heads", "attention_head_dim", "in_channels", "out_channels", "text_dim",
                         "freq_dim", "ffn_dim", "num_layers", "patch_size", "text_len", "rope_max_seq_len")
        }
        torch.manual_seed(SEED)
        model = WanTransformer3DModel(config=config, hf_config=hf_config).to(dtype=torch.float32)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.ndim <= 1:
                    if name.endswith("weight") and "norm" in name:
                        param.fill_(1.0)
                    else:
                        param.normal_(0.0, 0.02)
                    continue
                torch.nn.init.xavier_uniform_(param)
        model.eval()

        generator = torch.Generator().manual_seed(SEED + 1)
        num_frames = 3
        hidden_states = torch.randn(1, 4, num_frames, height, width, generator=generator)
        encoder_hidden_states = torch.randn(1, 8, 16, generator=generator)
        tokens_per_frame = (height // 2) * (width // 2)
        # TI2V layout: the first latent frame is the clean conditioning image
        # (timestep 0); every other token is at the current timestep.
        timestep = torch.full((1, num_frames * tokens_per_frame), 700.0)
        timestep[:, :tokens_per_frame] = 0.0

        with torch.no_grad(), set_forward_context(current_timestep=0,
                                                  attn_metadata=None,
                                                  forward_batch=ForwardBatch(data_type="dummy")):
            output = model(hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states, timestep=timestep)

        if dist.get_rank() == 0:
            torch.save(output.cpu(), output_path)
        dist.barrier()
    finally:
        cleanup_dist_env_and_memory()


def _torchrun(nproc: int, output_path: Path, height: int, width: int) -> None:
    cmd = [
        sys.executable, "-m", "torch.distributed.run", "--nnodes", "1", "--nproc_per_node",
        str(nproc), "--master_port",
        str(_free_port()),
        str(Path(__file__).resolve()), "--worker", "--output",
        str(output_path), "--height",
        str(height), "--width",
        str(width)
    ]
    # Don't hide CUDA: importing fastvideo pulls in fastvideo_kernel, whose Triton
    # autotune setup needs a visible driver. The workers pin CPU/gloo instead.
    with envs.FASTVIDEO_ATTENTION_BACKEND.override("TORCH_SDPA"):
        process = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if process.returncode != 0:
        raise RuntimeError(f"torchrun with {nproc} rank(s) failed with code {process.returncode}\n"
                           f"STDOUT:\n{process.stdout[-4000:]}\nSTDERR:\n{process.stderr[-8000:]}")


# 8x8 latents give 48 tokens (divisible by SP=2); 6x6 gives 27 tokens, which
# exercises the SP padding path.
@pytest.mark.parametrize("height,width", [(8, 8), (6, 6)])
def test_sp_per_token_timestep_matches_single_rank(tmp_path: Path, height: int, width: int) -> None:
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("This test needs torch.distributed with the gloo backend.")
    single_path = tmp_path / "single.pt"
    sp_path = tmp_path / "sp.pt"
    _torchrun(1, single_path, height, width)
    _torchrun(SP_WORLD_SIZE, sp_path, height, width)

    single = torch.load(single_path)
    sp = torch.load(sp_path)
    assert sp.shape == single.shape
    torch.testing.assert_close(sp, single, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    args = parser.parse_args()
    if not args.worker:
        raise SystemExit("This module is intended to be run by pytest.")
    _run_worker(Path(args.output), args.height, args.width)
