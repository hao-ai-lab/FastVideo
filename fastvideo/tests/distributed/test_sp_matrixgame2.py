# SPDX-License-Identifier: Apache-2.0
"""SP=2 must match SP=1 for the non-causal MatrixGame2 transformer.

The model does not shard the token sequence, so every rank holds all of it
and DistributedAttention's all-to-all gathers sp_size copies. RoPE therefore
has to cover the full sequence on every rank. The workers pin the CPU platform
so the check runs on gloo without GPUs, even on a host that exposes them
(issue #2136).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import torch
import torch.distributed as dist

SP_WORLD_SIZE = 2
SEED = 2136
NUM_LATENT_FRAMES = 3
VAE_TIME_COMPRESSION_RATIO = 4
TORCHRUN_TIMEOUT_SECONDS = 600


def _pin_cpu_platform() -> None:
    # Platform selection is lazy; pin it before the model modules resolve it so
    # init_distributed_environment picks gloo and the SP group stays on CPU.
    import fastvideo.platforms as platforms
    from fastvideo.distributed import parallel_state
    from fastvideo.platforms.cpu import CpuPlatform

    platforms._current_platform = CpuPlatform()
    parallel_state.get_local_torch_device = lambda: torch.device("cpu")


def _build_tiny_config():
    from fastvideo.configs.models.dits.matrixgame2 import (
        MatrixGame2WanVideoArchConfig,
        MatrixGame2WanVideoConfig,
    )

    arch_config = MatrixGame2WanVideoArchConfig(
        num_attention_heads=4,
        attention_head_dim=8,
        in_channels=4,
        out_channels=4,
        text_dim=0,
        image_dim=8,
        freq_dim=16,
        ffn_dim=64,
        num_layers=2,
        patch_size=(1, 2, 2),
        action_config={
            "blocks": [0, 1],
            "enable_mouse": True,
            "enable_keyboard": True,
            "heads_num": 2,
            "hidden_size": 8,
            "img_hidden_size": 32,
            "keyboard_dim_in": 4,
            # ActionModule builds its RoPE table for a fixed 64-dim head.
            "keyboard_hidden_dim": 128,
            "mouse_dim_in": 2,
            "mouse_hidden_dim": 128,
            "mouse_qk_dim_list": [8, 28, 28],
            "patch_size": [1, 2, 2],
            "qk_norm": True,
            "qkv_bias": False,
            "rope_dim_list": [8, 28, 28],
            "rope_theta": 256,
            "vae_time_compression_ratio": VAE_TIME_COMPRESSION_RATIO,
            "windows_size": 3,
        },
    )
    return MatrixGame2WanVideoConfig(arch_config=arch_config)


def _initialize_model_parameters(model: torch.nn.Module) -> None:
    # ReplicatedLinear weights are allocated with torch.empty.
    torch.manual_seed(SEED + 1)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim <= 1:
                if name.endswith("weight") and "norm" in name:
                    param.fill_(1.0)
                else:
                    param.normal_(std=0.02)
                continue
            torch.nn.init.xavier_uniform_(param)


def _build_inputs(with_actions: bool) -> dict[str, torch.Tensor | None]:
    generator = torch.Generator().manual_seed(SEED + 2)
    num_action_frames = (NUM_LATENT_FRAMES - 1) * VAE_TIME_COMPRESSION_RATIO + 1
    inputs: dict[str, torch.Tensor | None] = {
        "hidden_states": torch.randn(1, 4, NUM_LATENT_FRAMES, 6, 6, generator=generator),
        "encoder_hidden_states": None,
        "encoder_hidden_states_image": torch.randn(1, 257, 8, generator=generator),
        "timestep": torch.tensor([500], dtype=torch.long),
        "mouse_cond": None,
        "keyboard_cond": None,
    }
    if with_actions:
        inputs["mouse_cond"] = torch.randn(1, num_action_frames, 2, generator=generator)
        inputs["keyboard_cond"] = torch.randn(1, num_action_frames, 4, generator=generator)
    return inputs


def _run_case(with_actions: bool, sp_size: int) -> dict[str, object]:
    from fastvideo.forward_context import set_forward_context
    from fastvideo.models.dits.matrixgame2.model import MatrixGame2WanModel
    from fastvideo.pipelines.pipeline_batch_info import ForwardBatch

    torch.manual_seed(SEED)
    config = _build_tiny_config()
    model = MatrixGame2WanModel(config=config, hf_config={}).to(dtype=torch.float32)
    _initialize_model_parameters(model)
    model.train()
    model.zero_grad(set_to_none=True)

    with set_forward_context(current_timestep=0, attn_metadata=None, forward_batch=ForwardBatch(data_type="dummy")):
        output = model(**_build_inputs(with_actions))
    output.float().square().mean().backward()

    grads = {}
    for name, param in model.named_parameters():
        grad = param.grad if param.grad is not None else torch.zeros_like(param)
        if sp_size > 1:
            dist.all_reduce(grad, op=dist.ReduceOp.AVG)
        grads[name] = grad.detach().clone()
    return {"output": output.detach().clone(), "grads": grads}


def _run_worker(sp_size: int, output_path: Path) -> None:
    _pin_cpu_platform()
    from fastvideo.distributed import (
        cleanup_dist_env_and_memory,
        maybe_init_distributed_environment_and_model_parallel,
    )

    try:
        maybe_init_distributed_environment_and_model_parallel(1, sp_size)
        results = {
            "no_actions": _run_case(with_actions=False, sp_size=sp_size),
            "with_actions": _run_case(with_actions=True, sp_size=sp_size),
        }
        if dist.get_rank() == 0:
            torch.save(results, output_path)
        dist.barrier()
    finally:
        cleanup_dist_env_and_memory()


def _run_torchrun(sp_size: int, output_path: Path) -> None:
    from fastvideo import envs

    # --standalone binds the rendezvous port atomically, avoiding the
    # free-port-probe race a hand-picked --master_port would have.
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node",
        str(sp_size),
        str(Path(__file__).resolve()),
        "--sp-worker",
        "--sp-size",
        str(sp_size),
        "--output",
        str(output_path),
    ]
    # The torchrun workers inherit the override from this process.
    with envs.FASTVIDEO_ATTENTION_BACKEND.override("TORCH_SDPA"):
        process = subprocess.run(cmd, capture_output=True, text=True, timeout=TORCHRUN_TIMEOUT_SECONDS)
    if process.returncode != 0:
        raise RuntimeError(f"sp_size={sp_size} worker failed with code {process.returncode}\n"
                           f"STDOUT:\n{process.stdout}\nSTDERR:\n{process.stderr}")


def test_matrixgame2_sp_matches_single_rank(tmp_path: Path) -> None:
    single_path = tmp_path / "sp1.pt"
    sp_path = tmp_path / f"sp{SP_WORLD_SIZE}.pt"
    _run_torchrun(1, single_path)
    _run_torchrun(SP_WORLD_SIZE, sp_path)
    single = torch.load(single_path)
    sp = torch.load(sp_path)

    failures = []
    for case in ("no_actions", "with_actions"):
        for run_name, run in (("SP=1", single), (f"SP={SP_WORLD_SIZE}", sp)):
            tensors = {"output": run[case]["output"], **{f"grad[{k}]": v for k, v in run[case]["grads"].items()}}
            non_finite = [name for name, tensor in tensors.items() if not torch.isfinite(tensor).all()]
            assert not non_finite, f"{case}: {run_name} has non-finite values in {non_finite}"
        # A zero output or zero gradients would make the comparison vacuous.
        assert single[case]["output"].abs().max() > 0, f"{case}: SP=1 output is all zero"
        assert any(grad.abs().max() > 0 for grad in single[case]["grads"].values()), f"{case}: SP=1 grads are all zero"

        output_diff = (single[case]["output"] - sp[case]["output"]).abs().max().item()
        if output_diff > 1e-5:
            failures.append(f"{case}: output max abs diff {output_diff:.3e}")
        for name, single_grad in single[case]["grads"].items():
            if not torch.allclose(single_grad, sp[case]["grads"][name], rtol=1e-4, atol=1e-6):
                grad_diff = (single_grad - sp[case]["grads"][name]).abs().max().item()
                failures.append(f"{case}: grad[{name}] max abs diff {grad_diff:.3e}")
    assert not failures, (f"SP=2 diverges from SP=1 in {len(failures)} tensors:\n" + "\n".join(failures[:20]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sp-worker", action="store_true")
    parser.add_argument("--sp-size", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.sp_worker:
        raise SystemExit("This module is intended to be run by pytest.")
    _run_worker(args.sp_size, args.output)
