# SPDX-License-Identifier: Apache-2.0
"""Component checks for the MAGI-2 DiT against independent references.

* Sink attention: the fused-SDPA + log-sum-exp correction equals a softmax
  over the keys plus one extra column holding the sink logit (value 0).
* Routed experts: the PyTorch path and the vendored Triton kernel agree,
  and both match an fp32 per-token loop written from the routing definition.
* Routing: ``compute_topk_probs_and_indices`` / ``global_sort`` match the
  official ``flash_mh_moe`` routing functions.
"""

from __future__ import annotations

import pytest
import torch

from tests.local_tests.magi2._common import deterministic_algorithms, diff_stats, dist_single_rank, require_cuda

__all__ = ["deterministic_algorithms", "dist_single_rank"]


def _sink_column_reference(q, k, v, seqlens, sinks):
    """Softmax over ``[scores | sink]`` per segment; fp32 throughout."""
    outs = []
    start = 0
    for n in seqlens:
        qs, ks, vs = (t[start:start + n].float() for t in (q, k, v))
        scores = torch.einsum("qhd,khd->hqk", qs, ks) * q.shape[-1]**-0.5
        sink = sinks.float().T.reshape(scores.shape[0], 1, -1).expand(-1, scores.shape[1], -1)
        probs = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :n]
        outs.append(torch.einsum("hqk,khd->qhd", probs, vs))
        start += n
    return torch.cat(outs, dim=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.no_grad()
def test_sink_attention_matches_sink_column_softmax(device):
    if device == "cuda":
        require_cuda()
    from fastvideo.models.dits.magi2.attention import sink_varlen_attention
    gen = torch.Generator().manual_seed(0)
    seqlens = [37, 0, 64, 5]
    total, heads, dim = sum(seqlens), 6, 128
    q, k, v = (torch.randn(total, heads, dim, generator=gen).bfloat16().to(device) for _ in range(3))
    sinks = (2.0 * torch.randn(1, heads, generator=gen)).to(device)
    out = sink_varlen_attention(q, k, v, seqlens, sinks)
    ref = _sink_column_reference(q, k, v, [s for s in seqlens if s], sinks)
    stats = diff_stats(out, ref)
    print(f"[sink attention {device}] {stats}")
    assert out.dtype == torch.bfloat16
    assert stats["rel_l2"] < 1e-2, stats


def _per_token_expert_reference(x, topk_probs, topk_indices, w_gate, w_up, w_down):
    """Routing definition, one (token, head, k) at a time; fp32."""
    from fastvideo.models.dits.magi2.layers import swiglu7
    seqlen, heads, _ = x.shape
    experts = w_gate.shape[0] // heads
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for h in range(heads):
        for kk in range(topk_indices.shape[-1]):
            e = h * experts + topk_indices[h, :, kk]
            xs = x[:, h].float()
            gate = torch.einsum("sd,sdi->si", xs, w_gate[e].float())
            up = torch.einsum("sd,sdi->si", xs, w_up[e].float())
            hidden = swiglu7(torch.stack((gate, up), -1).flatten(-2))
            out[:, h] += topk_probs[h, :, kk, None] * torch.einsum("si,sid->sd", hidden, w_down[e].float())
    return out


@pytest.mark.parametrize("backend", ["torch", "triton"])
@torch.no_grad()
def test_multihead_moe_matches_per_token_reference(dist_single_rank, backend):
    require_cuda()
    from fastvideo.models.dits.magi2.moe import Magi2MultiHeadMoE
    torch.manual_seed(0)
    moe = Magi2MultiHeadMoE(hidden_size=768,
                            num_heads=12,
                            num_experts=8,
                            top_k=3,
                            expert_intermediate_size=128,
                            score_func="sigmoid",
                            route_norm=True,
                            route_scale=4.9,
                            router_bias_source="ema").cuda()
    for p in moe.parameters():
        p.data.normal_(0, 0.05)
    moe.backend = backend
    x = torch.randn(200, 768, device="cuda").bfloat16()
    out = moe(x)
    probs, indices = moe._route(x.view(-1, 12, 64))
    ref = _per_token_expert_reference(x.view(-1, 12, 64), probs, indices, moe.W_gate, moe.W_up,
                                      moe.W_down).reshape(200, 768)
    stats = diff_stats(out, ref)
    print(f"[moe {backend}] {stats}")
    assert stats["rel_l2"] < 1e-2, stats


@torch.no_grad()
def test_moe_row_chunking_matches_single_call(dist_single_rank, deterministic_algorithms, monkeypatch):
    """Capping rows per grouped GEMM (the 540p memory bound) only regroups experts across calls: with
    deterministic scatter the output is bit-identical to one call."""
    require_cuda()
    from fastvideo.models.dits.magi2 import moe as moe_module
    torch.manual_seed(0)
    moe = moe_module.Magi2MultiHeadMoE(hidden_size=768,
                                       num_heads=12,
                                       num_experts=8,
                                       top_k=3,
                                       expert_intermediate_size=128,
                                       score_func="sigmoid",
                                       route_norm=True,
                                       route_scale=4.9,
                                       router_bias_source="ema").cuda()
    for p in moe.parameters():
        p.data.normal_(0, 0.05)
    moe.backend = "torch"
    moe.deterministic = True
    x = torch.randn(200, 768, device="cuda").bfloat16()
    single = moe(x)
    # 7200 routed rows over 96 experts: 300 rows per call gives ~25 calls.
    monkeypatch.setattr(moe_module, "_GROUPED_MM_MAX_ROWS", 300)
    _, _, offsets = moe_module.global_sort(*moe._route(x.view(-1, 12, 64)), 8)
    chunks = moe_module._expert_chunks(offsets.tolist())
    assert len(chunks) > 10
    assert [c[0] for c in chunks[1:]] == [c[1] for c in chunks[:-1]] and chunks[-1][1] == 96
    assert torch.equal(moe(x), single)


@torch.no_grad()
def test_routing_matches_official():
    from tests.local_tests.helpers.magi2_official import import_official
    route = import_official("inference.flash_mh_moe.route")

    from fastvideo.models.dits.magi2.moe import compute_topk_probs_and_indices, global_sort
    gen = torch.Generator().manual_seed(0)
    logits = torch.randn(4, 50, 16, generator=gen)
    bias = 0.1 * torch.randn(4, 16, generator=gen)
    ours = compute_topk_probs_and_indices(logits, 6, "sigmoid", bias, True)
    ref = route.compute_topk_probs_and_indices(logits, 6, "sigmoid", bias, route_norm=True)
    assert torch.equal(ours[0], ref[0]) and torch.equal(ours[1], ref[1])
    for a, b in zip(global_sort(*ours, num_experts=16), route.flash_mh_moe_global_sort(*ref, num_experts=16)):
        assert torch.equal(a, b)
