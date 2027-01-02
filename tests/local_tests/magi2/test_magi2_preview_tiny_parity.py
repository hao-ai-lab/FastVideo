# SPDX-License-Identifier: Apache-2.0
"""Reduced-size MAGI-2 Preview DiT parity against the official model.

Both models get identical random weights and the packed inputs built by the
official ``Magi2DataProxy`` (the upstream boundary for packing).

``test_..._bitwise`` removes every source of rounding difference and expects
identical outputs: the official FA3 stub uses the same SDPA kernel as the
port, ``torch.compile`` is disabled (the official model compiles its
SwiGLU7 and RMSNorm), the official RMSNorm uses its torch path, and the MoE
kernel scatters deterministically on both sides.

The attention and MoE kernels are covered against independent references by
``test_magi2_components.py``. With random weights the top-k routing makes the
end-to-end comparison chaotic under ordinary bf16 noise, so the full-model
check is the bitwise one.

Requires the official checkout (``MAGI2_OFFICIAL_REF_DIR``) and CUDA.
"""

from __future__ import annotations

import pytest
import torch

from tests.local_tests.magi2._common import (apply_official_router_bias_ema_, deterministic_algorithms, diff_stats,
                                             dist_single_rank,
                                             randomize_, require_cuda, tiny_fastvideo_config, tiny_official_config)

__all__ = ["deterministic_algorithms", "dist_single_rank"]


def official_packed_inputs(official, seed: int = 1):
    """One CFG step's packed inputs from the official sampler and proxy."""
    proxy_mod = official["proxy"]
    gen = torch.Generator(device="cuda").manual_seed(seed)
    latent = torch.randn(1, 48, 3, 4, 6, device="cuda", generator=gen)
    audio = torch.randn(1, 10, 64, device="cuda", generator=gen)
    txt = torch.randn(1, 12, 256, device="cuda", generator=gen).bfloat16()
    null_txt = torch.randn(1, 9, 256, device="cuda", generator=gen).bfloat16()
    sampler = official["sampler"].Magi2PreviewSampler(model=None, data_proxy=None, device="cuda", dtype=torch.bfloat16)
    model_input = sampler.prepare_model_input(latent=latent,
                                              audio_latent=audio,
                                              txt_feat=txt,
                                              null_txt_feat=null_txt,
                                              ref_audio_feat=torch.zeros(1, 0, 64, device="cuda"),
                                              t=torch.tensor(731.0, device="cuda"),
                                              cfg_config=proxy_mod.CFGConfig())
    proxy = proxy_mod.Magi2DataProxy(official["config"].DataProxyConfig())
    return proxy.process_input(model_input)


@pytest.fixture(scope="module")
def official():
    from tests.local_tests.helpers.magi2_official import import_official
    return {
        "model": import_official("inference.model.magi2_preview"),
        "config": import_official("inference.common.magi2_config"),
        "proxy": import_official("inference.pipeline.preview_data_proxy"),
        "sampler": import_official("inference.pipeline.sampler"),
    }


@pytest.fixture
def exact_mode(monkeypatch, deterministic_algorithms):
    import torch._dynamo

    from tests.local_tests.helpers.magi2_official import set_attention_mode
    monkeypatch.setenv("MAGI2_MHC_BACKEND", "torch")
    monkeypatch.setattr(torch._dynamo.config, "disable", True)
    set_attention_mode("sdpa")
    yield
    set_attention_mode("math")


def _build_pair(official, moe_backend: str, deterministic: bool):
    from fastvideo.models.dits.magi2 import Magi2PreviewTransformer
    ref = official["model"].Transformer(tiny_official_config())
    randomize_(ref, seed=0)
    ours = Magi2PreviewTransformer(tiny_fastvideo_config())
    missing, unexpected = ours.load_state_dict(ref.state_dict(), strict=True)
    assert not missing and not unexpected
    # The official loader replaces the router bias with its EMA after loading.
    apply_official_router_bias_ema_(ref)
    ref = ref.cuda().eval()
    ours = ours.cuda().eval()
    ours.set_moe_backend(moe_backend, deterministic=deterministic)
    return ref, ours


def test_magi2_preview_state_dict_matches_official(dist_single_rank, official):
    from fastvideo.models.dits.magi2 import Magi2PreviewTransformer
    ref_sd = official["model"].Transformer(tiny_official_config()).state_dict()
    our_sd = Magi2PreviewTransformer(tiny_fastvideo_config()).state_dict()
    assert set(ref_sd) == set(our_sd)
    for name, tensor in ref_sd.items():
        assert our_sd[name].shape == tensor.shape, name
        assert our_sd[name].dtype == tensor.dtype, name


@torch.no_grad()
def test_magi2_preview_tiny_forward_bitwise(dist_single_rank, official, exact_mode):
    require_cuda()
    ref, ours = _build_pair(official, moe_backend="triton", deterministic=True)
    for module in ref.modules():
        if type(module).__name__ == "MultiModalityRMSNorm":
            module.backend = "torch"
    x, coords, modality, varlen, time_tokens = official_packed_inputs(official)
    ref_out = ref(x, coords, modality, varlen, time_tokens)
    our_out = ours(x,
                   coords_mapping=coords,
                   modality_mapping=modality,
                   seqlens=varlen.cu_seqlens_q.diff().tolist(),
                   time_token_sequence=time_tokens)
    print(f"[magi2 tiny bitwise] {diff_stats(our_out, ref_out)}")
    assert torch.equal(our_out, ref_out)
