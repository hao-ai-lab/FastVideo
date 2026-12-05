# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 refiner parity with the released weights.

The pre-adapter, layers 0-2 (0 and 1 are multi-modality layers, 2 is a
shared-weight layer) and the post-adapter are loaded from the converter's
``transformer_2/`` shards into a 3-layer official refiner and a 3-layer port,
then run on the same video latent and text features, each side through its
own packer, in the bitwise setup of ``test_magi2_refiner_parity.py``: the
official window attention runs FlexAttention on the mask spelled out from its
own ``(q_range, k_range)`` pairs, ``torch.compile`` is off.

Environment: ``MAGI2_FASTVIDEO_DIR``, ``MAGI2_OFFICIAL_REF_DIR``.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from tests.local_tests.magi2._common import diff_stats, dist_single_rank, require_cuda
from tests.local_tests.magi2.test_magi2_refiner_parity import _run_official, _run_ours

__all__ = ["dist_single_rank"]

_ROOT = Path(__file__).resolve().parents[4]
FASTVIDEO_DIR = Path(os.environ.get("MAGI2_FASTVIDEO_DIR", _ROOT / "magi2-weights" / "MAGI-2-preview-FastVideo"))
NUM_LAYERS = 3
BLOCK_SIZE = (8, 4, 4)
RADIUS = (2, 2, 2)
# Ragged against the 8x4x4 blocks, with more blocks than the window covers in h and w.
VIDEO_SHAPE = (11, 22, 26)
TEXT_LEN = 57


def _load_state_dict() -> dict[str, torch.Tensor]:
    root = FASTVIDEO_DIR / "transformer_2"
    with open(root / "model.safetensors.index.json") as f:
        weight_map = json.load(f)["weight_map"]
    keep = re.compile(rf"^(pre_adapter|post_adapter)\.|^block\.layers\.({'|'.join(map(str, range(NUM_LAYERS)))})\.")
    state: dict[str, torch.Tensor] = {}
    for shard in sorted(set(weight_map.values())):
        with safe_open(str(root / shard), framework="pt") as f:
            for key in f.keys():
                if keep.match(key):
                    state[key] = f.get_tensor(key)
    return state


@pytest.fixture(scope="module")
def models(dist_single_rank):
    require_cuda()
    if not (FASTVIDEO_DIR / "transformer_2").exists():
        pytest.skip(f"{FASTVIDEO_DIR / 'transformer_2'} not found")
    from fastvideo.configs.models.dits.magi2_refiner import Magi2RefinerArchConfig, Magi2RefinerConfig
    from fastvideo.models.dits.magi2 import Magi2RefinerTransformer
    from tests.local_tests.helpers.magi2_official import import_official_refiner, official_refiner_config
    official = import_official_refiner()
    state = _load_state_dict()
    ref = official.Transformer(
        official_refiner_config(num_layers=NUM_LAYERS, mm_layers=[0, 1], local_attn_layers=list(range(NUM_LAYERS))))
    missing, unexpected = ref.load_state_dict(state, strict=True)
    assert not missing and not unexpected
    ours = Magi2RefinerTransformer(
        Magi2RefinerConfig(arch_config=Magi2RefinerArchConfig(
            num_layers=NUM_LAYERS, mm_layers=(0, 1), local_attn_layers=tuple(range(NUM_LAYERS)))))
    missing, unexpected = ours.load_state_dict(state, strict=True)
    assert not missing and not unexpected
    for name, tensor in ours.state_dict().items():
        assert tensor.dtype == state[name].dtype, name
    return ref.cuda().eval(), ours.cuda().eval()


@pytest.fixture(scope="module")
def official_modules():
    from tests.local_tests.helpers.magi2_official import import_official, import_official_refiner
    return {
        "model": import_official_refiner("inference.model.magi2_refiner"),
        "proxy": import_official_refiner("inference.pipeline.refiner_data_proxy"),
        "config": import_official("inference.common.magi2_config"),
    }


@torch.no_grad()
def test_magi2_refiner_real_layers_bitwise(models, official_modules, monkeypatch):
    import torch._dynamo

    from tests.local_tests.helpers.magi2_official import use_flex_window_attention
    monkeypatch.setattr(torch._dynamo.config, "disable", True)
    use_flex_window_attention(monkeypatch)
    ref, ours = models
    gen = torch.Generator(device="cuda").manual_seed(0)
    latent = torch.randn(1, 48, *VIDEO_SHAPE, device="cuda", generator=gen)
    # Text features at the scale of the Qwen3.5 prompt embeddings.
    text = (0.5 * torch.randn(1, TEXT_LEN, 5120, device="cuda", generator=gen)).bfloat16()
    ref_out = _run_official(official_modules, ref, latent, text, BLOCK_SIZE, RADIUS)
    our_out = _run_ours(ours, latent, text, BLOCK_SIZE).reshape(ref_out.shape)
    print(f"[magi2 refiner real layers 0-{NUM_LAYERS - 1}] {diff_stats(our_out, ref_out)}")
    assert torch.equal(our_out, ref_out)


def test_magi2_refiner_real_window_is_sparse():
    """Guard: the test layout must leave some video blocks outside each other's window."""
    import math
    grid = [math.ceil(n / b) for n, b in zip(VIDEO_SHAPE, BLOCK_SIZE)]
    assert any(g > 2 * r + 1 for g, r in zip(grid, RADIUS))


