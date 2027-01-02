# SPDX-License-Identifier: Apache-2.0
"""Sequence + expert parallel MAGI-2 DiT matches the single-GPU result.

The tiny preview DiT runs once on one GPU and once under ``torchrun`` with
``sp_size=2``: the packed sequence is padded and sharded, attention is
Ulysses (head-sharded), and each rank holds half of every MoE layer's heads,
sliced from the full checkpoint tensors by ``weight_loader``.

The runs cannot be bitwise equal: cuBLAS picks different GEMM tilings for a
half-length shard, so every projection differs in the last bf16 bits. With
random weights such noise flips top-k routing and grows chaotically, so the
test pins the routing with large selection biases (each head always picks
its own fixed experts, spread over both ranks' halves). A wrong expert
slice, head shard or sequence shard then shows up as an O(1) error.

Requires 2 GPUs.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.local_tests.magi2._common import (deterministic_algorithms, diff_stats, dist_single_rank, randomize_,
                                             tiny_fastvideo_config)

__all__ = ["deterministic_algorithms", "dist_single_rank"]

_REPO = Path(__file__).resolve().parents[3]


def _inputs(seed: int = 5):
    from fastvideo.pipelines.basic.magi2.packing import Magi2Sample, pack
    gen = torch.Generator().manual_seed(seed)
    latent = torch.randn(48, 3, 4, 6, generator=gen)
    audio = torch.randn(11, 64, generator=gen)
    texts = [torch.randn(n, 256, generator=gen).bfloat16() for n in (13, 8)]
    # An odd total length exercises the SP padding segment.
    packed = pack([Magi2Sample(latent, audio, text, t=torch.tensor(0.4)) for text in texts])
    assert sum(packed.seqlens) % 2 == 1
    return {
        "x": packed.tokens,
        "coords_mapping": packed.coords,
        "modality_mapping": packed.modality,
        "seqlens": packed.seqlens,
        "time_token_sequence": packed.time_tokens,
    }


@torch.no_grad()
def _pin_routing_(model: torch.nn.Module, offset: int = 0) -> None:
    from fastvideo.models.dits.magi2.moe import Magi2MultiHeadMoE
    for moe in model.modules():
        if isinstance(moe, Magi2MultiHeadMoE):
            bias = torch.zeros(moe.num_heads, moe.num_experts)
            for head in range(moe.num_heads):
                for k in range(moe.top_k):
                    bias[head, (3 * head + 5 * k + offset) % moe.num_experts] = 100.0 + k
            moe.router.expert_bias_ema.copy_(bias.flatten())


@pytest.mark.parametrize("moe_backend", ["triton", "torch"])
def test_sp2_matches_single_gpu(dist_single_rank, deterministic_algorithms, moe_backend, tmp_path):
    if torch.cuda.device_count() < 2:
        pytest.skip("needs 2 GPUs")
    from fastvideo.models.dits.magi2 import Magi2PreviewTransformer
    model = Magi2PreviewTransformer(tiny_fastvideo_config())
    randomize_(model, seed=0)
    _pin_routing_(model)
    model = model.cuda().eval()
    model.set_moe_backend(moe_backend, deterministic=True)
    inputs = _inputs()
    with torch.no_grad():
        ref = model(inputs["x"].cuda(), **{k: (v.cuda() if isinstance(v, torch.Tensor) else v)
                                          for k, v in inputs.items() if k != "x"}).cpu()

    in_path, out_path = tmp_path / "inputs.pt", tmp_path / "sp_out.pt"
    torch.save({"state": model.state_dict(), "inputs": inputs, "moe_backend": moe_backend}, in_path)
    env = dict(os.environ, PYTHONPATH=f"{_REPO}{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
               CUBLAS_WORKSPACE_CONFIG=":4096:8", MASTER_PORT="29655")
    env.pop("CUDA_VISIBLE_DEVICES", None) if torch.cuda.device_count() >= 2 else None
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
           str(Path(__file__).with_name("_sp_worker.py")), str(in_path), str(out_path)]
    result = subprocess.run(cmd, env=env, cwd=_REPO, capture_output=True, text=True, timeout=1200)
    assert result.returncode == 0, result.stderr[-4000:]

    out = torch.load(out_path)
    stats = diff_stats(out, ref)
    print(f"[sp2 vs sp1, moe={moe_backend}] {stats}")
    assert stats["rel_l2"] < 3e-2, stats

    # Negative control: the same single-GPU model routed to other experts
    # must land far outside that tolerance.
    _pin_routing_(model, offset=1)
    with torch.no_grad():
        other = model(inputs["x"].cuda(), **{k: (v.cuda() if isinstance(v, torch.Tensor) else v)
                                            for k, v in inputs.items() if k != "x"}).cpu()
    control = diff_stats(other, ref)
    print(f"[wrong experts vs sp1] {control}")
    assert control["rel_l2"] > 10 * stats["rel_l2"], control
