# SPDX-License-Identifier: Apache-2.0
"""Tests for FastVideo modular trainer optimizer construction."""

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard

from fastvideo.train.utils.optimizer import (
    build_optimizer_and_scheduler,
    clip_grad_norm_if_needed,
    seed_adamw_parameter_state,
)
from fastvideo.train.utils.training_config import OptimizerConfig, TrainingLoopConfig
from fastvideo.training.checkpointing_utils import SchedulerWrapper


def test_multistep_with_warmup_matches_mmaudio_scheduler_composition() -> None:
    parameter = torch.nn.Parameter(torch.zeros(()))
    config = OptimizerConfig(
        learning_rate=1e-4,
        lr_scheduler="multistep_with_warmup",
        lr_warmup_steps=2,
        lr_milestones=(3, 5),
        lr_gamma=0.1,
    )
    optimizer, scheduler = build_optimizer_and_scheduler(
        params=[parameter],
        optimizer_config=config,
        loop_config=TrainingLoopConfig(max_train_steps=10),
        learning_rate=config.learning_rate,
        betas=config.betas,
        scheduler_name=config.lr_scheduler,
    )

    assert isinstance(scheduler, torch.optim.lr_scheduler.SequentialLR)
    initial_lr = optimizer.param_groups[0]["lr"]
    assert initial_lr == pytest.approx(1e-4 / 3)

    values = []
    for _ in range(8):
        optimizer.step()
        scheduler.step()
        values.append(optimizer.param_groups[0]["lr"])

    assert values[1] == pytest.approx(1e-4)
    assert values[4] == pytest.approx(1e-5)
    assert values[6] == pytest.approx(1e-6)


def test_multistep_with_warmup_requires_milestones() -> None:
    parameter = torch.nn.Parameter(torch.zeros(()))
    with pytest.raises(ValueError, match="lr_milestones"):
        build_optimizer_and_scheduler(
            params=[parameter],
            optimizer_config=OptimizerConfig(
                learning_rate=1e-4,
                lr_scheduler="multistep_with_warmup",
                lr_warmup_steps=2,
            ),
            loop_config=TrainingLoopConfig(max_train_steps=10),
            learning_rate=1e-4,
            betas=(0.9, 0.95),
            scheduler_name="multistep_with_warmup",
        )


@pytest.mark.parametrize("fused", [False, True])
def test_seed_adamw_state_uses_expected_step_device(fused: bool) -> None:
    parameter = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.AdamW([parameter], fused=fused)
    seed_adamw_parameter_state(optimizer, parameter)
    expected = parameter.device if fused else torch.device("cpu")
    assert optimizer.state[parameter]["step"].device == expected


def test_seed_adamw_state_rejects_unowned_parameter() -> None:
    owned = torch.nn.Parameter(torch.zeros(()))
    unowned = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.AdamW([owned])
    with pytest.raises(ValueError, match="unowned"):
        seed_adamw_parameter_state(optimizer, unowned)


def test_scheduler_wrapper_stabilizes_multistep_milestone_keys() -> None:
    parameter = torch.nn.Parameter(torch.zeros(()))
    config = OptimizerConfig(
        learning_rate=1e-4,
        lr_scheduler="multistep_with_warmup",
        lr_warmup_steps=2,
        lr_milestones=(3, 5),
    )
    _, scheduler = build_optimizer_and_scheduler(
        params=[parameter],
        optimizer_config=config,
        loop_config=TrainingLoopConfig(max_train_steps=10),
        learning_rate=config.learning_rate,
        betas=config.betas,
        scheduler_name=config.lr_scheduler,
    )
    wrapper = SchedulerWrapper(scheduler)
    state = wrapper.state_dict()
    milestones = state["scheduler"]["_schedulers"][1]["milestones"]
    assert milestones == {"3": 1, "5": 1}

    # Model what DCP returns after flattening mapping keys to strings.
    wrapper.load_state_dict(state)
    restored = scheduler.state_dict()["_schedulers"][1]["milestones"]
    assert restored == {3: 1, 5: 1}


def _clip_with_equal_meshes_worker(rank: int, init_method: str) -> None:
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2)
    try:
        module = torch.nn.Module()
        placements = (Replicate(), Shard(0))
        for name, local_size, grad_value in (("a", 2, 3.0), ("b", 8, 2.0)):
            mesh = init_device_mesh("cpu", (1, 2), mesh_dim_names=("replicate", "shard"))
            parameter = torch.nn.Parameter(DTensor.from_local(torch.zeros(local_size), mesh, placements))
            parameter.grad = DTensor.from_local(torch.full((local_size, ), grad_value), mesh, placements)
            module.register_parameter(name, parameter)
        mesh_a, mesh_b = module.a.grad.device_mesh, module.b.grad.device_mesh
        assert mesh_a == mesh_b and mesh_a is not mesh_b

        # sqrt(4 * 3**2 + 16 * 2**2) over both ranks
        grad_norm = clip_grad_norm_if_needed(module, max_grad_norm=5.0)
        assert grad_norm == pytest.approx(10.0), f"grad norm {grad_norm}"
        torch.testing.assert_close(module.a.grad.to_local(), torch.full((2, ), 1.5))
    finally:
        dist.destroy_process_group()


def test_clip_grad_norm_counts_equal_meshes_once(tmp_path: Path) -> None:
    """Loading several models gives one model's gradients equal but distinct meshes."""
    if dist.is_initialized():
        pytest.skip("requires ownership of the default process group")

    rendezvous = (tmp_path / "grad-norm-rendezvous").resolve().as_uri()
    mp.spawn(_clip_with_equal_meshes_worker, args=(rendezvous, ), nprocs=2, join=True)
