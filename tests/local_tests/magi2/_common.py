# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures for the MAGI-2 parity tests."""

from __future__ import annotations

import os

import pytest
import torch

from fastvideo.configs.models.dits.magi2 import Magi2PreviewArchConfig, Magi2PreviewConfig

# A reduced preview DiT that keeps every structural feature: dense
# multi-modality layers at both ends, MoE layers in between, mHC, sinks,
# and MoE head width 64 (the Triton kernel needs d_head % 64 == 0).
TINY_ARCH = dict(
    num_layers=4,
    hidden_size=768,
    head_dim=128,
    num_query_groups=6,
    text_in_channels=256,
    mm_layers=(0, 3),
    moe_layers=(1, 2),
    moe_num_experts=8,
    moe_top_k=2,
    moe_expert_intermediate_size=128,
    moe_shared_expert_intermediate_size=128,
    moe_modality_specific_expert_intermediate_size=128,
)


def tiny_fastvideo_config() -> Magi2PreviewConfig:
    return Magi2PreviewConfig(arch_config=Magi2PreviewArchConfig(**TINY_ARCH))


def tiny_official_config():
    from tests.local_tests.helpers.magi2_official import official_model_config
    return official_model_config(
        num_layers=TINY_ARCH["num_layers"],
        hidden_size=TINY_ARCH["hidden_size"],
        head_dim=TINY_ARCH["head_dim"],
        num_query_groups=TINY_ARCH["num_query_groups"],
        text_in_channels=TINY_ARCH["text_in_channels"],
        mm_layers=list(TINY_ARCH["mm_layers"]),
        moe_config=dict(
            moe_layers=list(TINY_ARCH["moe_layers"]),
            num_experts=TINY_ARCH["moe_num_experts"],
            top_k=TINY_ARCH["moe_top_k"],
            expert_intermediate_size=TINY_ARCH["moe_expert_intermediate_size"],
            shared_expert_intermediate_size=TINY_ARCH["moe_shared_expert_intermediate_size"],
            modality_specific_expert_intermediate_size=TINY_ARCH["moe_modality_specific_expert_intermediate_size"],
        ),
    )


@torch.no_grad()
def randomize_(module: torch.nn.Module, seed: int = 0) -> None:
    """Deterministic, well-scaled random weights for every tensor."""
    gen = torch.Generator().manual_seed(seed)
    for name, tensor in sorted(module.state_dict(keep_vars=True).items()):
        if name.endswith("rope.bands"):
            continue
        shape = tensor.shape
        if name.endswith(("norm.weight", "_norm_video.weight", "_norm_audio.weight")):
            value = 0.1 * torch.randn(shape, generator=gen)
        elif name.endswith("sinks"):
            value = torch.randn(shape, generator=gen)
        elif "mhc_alpha" in name:
            value = 0.5 + 0.1 * torch.rand(shape, generator=gen)
        elif "mhc_bias" in name:
            value = 0.5 * torch.randn(shape, generator=gen)
        elif "expert_bias" in name:
            value = 0.05 * torch.randn(shape, generator=gen)
        elif tensor.dim() >= 2:
            fan_in = shape[-2] if name.endswith(("W_gate", "W_up", "W_down")) else shape[-1]
            value = torch.randn(shape, generator=gen) / fan_in**0.5
        else:
            value = 0.02 * torch.randn(shape, generator=gen)
        tensor.data.copy_(value.to(tensor.dtype))


@torch.no_grad()
def apply_official_router_bias_ema_(official_model: torch.nn.Module) -> None:
    """What the official checkpoint loader does after reading weights:
    ``router.expert_bias <- router.expert_bias_ema`` (default bias source)."""
    for name, buf in official_model.named_buffers():
        if name.endswith("router.expert_bias"):
            buf.copy_(official_model.get_buffer(name + "_ema"))


def diff_stats(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    a, b = a.float(), b.float()
    diff = (a - b).abs()
    return {
        "max_abs": diff.max().item(),
        "mean_abs": diff.mean().item(),
        "rel_l2": ((a - b).norm() / b.norm().clamp_min(1e-12)).item(),
    }


@pytest.fixture(scope="module")
def dist_single_rank():
    from fastvideo.distributed.parallel_state import (cleanup_dist_env_and_memory,
                                                      maybe_init_distributed_environment_and_model_parallel)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29613")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    maybe_init_distributed_environment_and_model_parallel(1, 1)
    yield
    cleanup_dist_env_and_memory()


@pytest.fixture
def deterministic_algorithms(monkeypatch):
    """What the official ``--deterministic`` flag sets: deterministic torch
    kernels (``scatter_add_`` in the MoE scatter) and the MoE kernel's
    sequential-scatter mode."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "1")
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    yield
    torch.use_deterministic_algorithms(previous)


def require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
