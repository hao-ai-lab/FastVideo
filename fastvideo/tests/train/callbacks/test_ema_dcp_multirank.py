# SPDX-License-Identifier: Apache-2.0
"""Multi-rank DCP resume of sharded EMA state (CPU, gloo, real FSDP2).

``EMA_FSDP(mode="local_shard")`` keeps each rank's FSDP shard of every
parameter. Saved through ``CheckpointManager``'s ``dcp.save`` as plain tensors,
those shards were treated as replicated: DCP kept one rank's copy per key and
every rank loaded it back (silently wrong EMA on all other ranks, or a size
mismatch when shards are uneven). These tests save EMACallback,
PostHocEMACallback and DiffusionNFT EMA state from two ranks and check that
every rank gets its own shard back, at the same and at a different world size.
"""
from __future__ import annotations

import glob
from pathlib import Path
import socket
import types

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor

from fastvideo.train.callbacks.callback import CallbackDict
from fastvideo.train.methods.rl.diffusion_nft import _DiffusionNFTEMAState
from fastvideo.train.utils.checkpoint import CheckpointConfig, CheckpointManager, _FullModelState
from fastvideo.training.training_utils import EMA_FSDP

_SAVE_STEP = 5


def _free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.close()
    return port


def _build_model(world_size: int) -> torch.nn.Module:
    torch.manual_seed(0)
    # 8 rows shard evenly over 2 ranks (the silent-corruption case); 5 rows do
    # not.
    model = torch.nn.Sequential(torch.nn.Linear(7, 8), torch.nn.Linear(8, 5))
    mesh = init_device_mesh("cpu", (world_size, ))
    for layer in model:
        fully_shard(layer, mesh=mesh)
    fully_shard(model, mesh=mesh)
    return model


def _setup(model: torch.nn.Module, root: str) -> tuple[types.SimpleNamespace, CallbackDict, CheckpointManager]:
    method = types.SimpleNamespace(student=types.SimpleNamespace(transformer=model), tracker=None)
    method._student_ema = EMA_FSDP(model, decay=0.7, mode="local_shard")
    method._ema_update_count = 0
    method.checkpoint_state = lambda: {
        "roles.student.transformer": _FullModelState(model),
        "diffusion_nft.ema": _DiffusionNFTEMAState(method),
    }
    training_config = types.SimpleNamespace(checkpoint=types.SimpleNamespace(output_dir=root))
    callbacks = CallbackDict(
        {
            "ema": {
                "decay": 0.5
            },
            "posthoc_ema": {
                "_target_": "fastvideo.train.callbacks.posthoc_ema.PostHocEMACallback",
                "sigma_rels": [0.05, 0.1],
                "checkpoint_every": 1000,
            },
        },
        training_config=training_config,
    )
    callbacks.on_train_start(method, iteration=0)
    manager = CheckpointManager(
        method=method,
        dataloader=None,
        output_dir=root,
        config=CheckpointConfig(save_steps=1, keep_last=10),
        callbacks=callbacks,
    )
    # RNG snapshots capture CUDA generator state, which a CPU test lacks.
    manager._save_rng_snapshot = lambda checkpoint_dir: None
    return method, callbacks, manager


def _emas(method: types.SimpleNamespace, callbacks: CallbackDict) -> dict[str, EMA_FSDP]:
    emas = {"ema": callbacks._callbacks["ema"].student_ema, "nft": method._student_ema}
    for index, ema in enumerate(callbacks._callbacks["posthoc_ema"]._ema_models):
        emas[f"posthoc_{index}"] = ema
    return emas


def _worker(rank: int, world_size: int, port: int, mode: str, root: str) -> None:
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
    try:
        model = _build_model(world_size)
        method, callbacks, manager = _setup(model, root)

        if mode == "save":
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            for iteration in range(_SAVE_STEP):
                model(torch.randn(4, 7)).pow(2).mean().backward()
                optimizer.step()
                optimizer.zero_grad()
                callbacks.on_training_step_end(method, {}, iteration=iteration)
                method._student_ema.update(model)
                method._ema_update_count += 1

            ema = callbacks._callbacks["ema"].student_ema
            # Per-rank torch.save callers keep getting plain local shards.
            assert all(type(t) is torch.Tensor for t in ema.state_dict().values())
            assert all(isinstance(t, DTensor) for t in ema.dcp_state_dict().values())

            reference = {name: dict(e.shadow) for name, e in _emas(method, callbacks).items()}
            torch.save(reference, Path(root) / f"reference_rank{rank}.pt")
            manager.save(_SAVE_STEP)
            return

        manager.maybe_resume(resume_from_checkpoint=str(Path(root) / f"checkpoint-{_SAVE_STEP}"))
        references = [torch.load(path) for path in sorted(glob.glob(str(Path(root) / "reference_rank*.pt")))]
        for ema_name, ema in _emas(method, callbacks).items():
            for param_name, loaded in ema.shadow.items():
                full = torch.cat([reference[ema_name][param_name] for reference in references], dim=0)
                chunks = torch.chunk(full, world_size, dim=0)
                expected = chunks[rank] if rank < len(chunks) else full[:0]
                assert type(loaded) is torch.Tensor, (ema_name, param_name, type(loaded))
                torch.testing.assert_close(loaded,
                                           expected,
                                           rtol=0.0,
                                           atol=0.0,
                                           msg=f"rank {rank}: {ema_name}.{param_name}")
        assert callbacks._callbacks["ema"]._ema_started
        assert callbacks._callbacks["posthoc_ema"]._calls == _SAVE_STEP
        assert method._ema_update_count == _SAVE_STEP
    finally:
        dist.destroy_process_group()


def _run(world_size: int, mode: str, root: Path) -> None:
    mp.start_processes(
        _worker,
        args=(world_size, _free_port(), mode, str(root)),
        nprocs=world_size,
        join=True,
        start_method="spawn",
    )


def test_sharded_ema_resumes_per_rank_shards_through_dcp(tmp_path: Path) -> None:
    """Every rank gets its own EMA shard back, at the saved and a larger world size."""
    _run(2, "save", tmp_path)
    _run(2, "load", tmp_path)
    _run(3, "load", tmp_path)
