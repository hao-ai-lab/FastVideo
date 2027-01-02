# SPDX-License-Identifier: Apache-2.0
# Adapted from SandAI-org/MAGI-2-preview (Apache-2.0), revision 073c84f2,
# inference/model/magi2_preview.py (``Attention``, ``flash_attn_with_sink``).
"""Gated self-attention with learnable sink logits for MAGI-2.

The official model runs FA3 plus MagiAttention's sink correction, both
Hopper-only. This module computes the same quantity with PyTorch's fused
SDPA kernels: each varlen segment is attended on its own, the kernel's
log-sum-exp is returned, and the output is rescaled as if one extra key with
logit ``sink`` and a zero value had been present::

    out *= exp(lse - logaddexp(lse, logsumexp(sinks)))

Sequence parallelism is Ulysses: q/k/v are all-to-all'd from a sequence
shard to a head shard, so each rank attends over the full sequence for
``num_heads / sp_size`` heads. The fused SDPA kernels are called directly
because ``DistributedAttention`` does not expose the log-sum-exp.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from fastvideo.distributed.communication_op import sequence_model_parallel_all_to_all_4D
from fastvideo.distributed.parallel_state import get_sp_parallel_rank, get_sp_world_size
from fastvideo.models.dits.magi2.layers import (ModalityDispatcher, ModalityGroupedLinear, MultiModalityRMSNorm,
                                                apply_rotary_emb_torch)

_LSE_KERNEL_ORDER = ("cudnn", "flash", "efficient")
_lse_kernel_cache: dict[tuple, str] = {}


def _call_lse_kernel(name: str, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                     scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    if name == "cudnn":
        out = torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, v, None, True, 0.0, False, False, scale=scale)
    elif name == "flash":
        out = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False, scale=scale)
    elif name == "efficient":
        out = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, None, True, 0.0, False, scale=scale)
    else:
        raise ValueError(name)
    return out[0], out[1].reshape(q.shape[0], q.shape[1], q.shape[2])


def _attention_with_lse(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                        scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Full attention on ``[H, L, D]`` inputs; returns ``(out [L,H,D], lse [L,H] fp32)``."""
    q4, k4, v4 = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
    if q.is_cuda:
        key = (q.device.index, q.dtype, q.shape[-1])
        cached = _lse_kernel_cache.get(key)
        # The key omits the shape, so a later shape can still need another kernel.
        order = sorted(_LSE_KERNEL_ORDER, key=lambda name: name != cached)
        last_error: Exception | None = None
        for name in order:
            try:
                out, lse = _call_lse_kernel(name, q4, k4, v4, scale)
            except torch.OutOfMemoryError:
                raise
            except RuntimeError as exc:  # kernel not available for this GPU / shape
                last_error = exc
                continue
            _lse_kernel_cache.setdefault(key, name)
            return out[0].transpose(0, 1), lse[0].transpose(0, 1).float()
        raise RuntimeError("No fused SDPA kernel returned a log-sum-exp for MAGI-2 attention") from last_error
    # CPU / reference path.
    scores = torch.einsum("hqd,hkd->hqk", q.float(), k.float()) * scale
    lse = torch.logsumexp(scores, dim=-1)
    out = torch.einsum("hqk,hkd->hqd", torch.softmax(scores, dim=-1), v.float()).to(q.dtype)
    return out.transpose(0, 1), lse.transpose(0, 1)


def sink_varlen_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, seqlens: list[int],
                          sinks: torch.Tensor | None) -> torch.Tensor:
    """Bidirectional attention per packed segment, corrected with sink logits.

    ``q``/``k``/``v``: ``[L, H, D]`` (bf16); ``seqlens`` partition ``L``;
    ``sinks``: ``[num_sink_tokens, H]`` fp32 or ``None``.
    """
    scale = q.shape[-1]**-0.5
    lse_sink = torch.logsumexp(sinks.float(), dim=0) if sinks is not None else None
    outs = []
    start = 0
    for seqlen in seqlens:
        end = start + seqlen
        if seqlen == 0:
            continue
        out, lse = _attention_with_lse(q[start:end].transpose(0, 1).contiguous(),
                                       k[start:end].transpose(0, 1).contiguous(),
                                       v[start:end].transpose(0, 1).contiguous(), scale)
        if lse_sink is not None:
            weight = torch.exp(lse - torch.logaddexp(lse, lse_sink.unsqueeze(0)))
            out = (out.float() * weight.unsqueeze(-1)).to(out.dtype)
        outs.append(out)
        start = end
    return torch.cat(outs, dim=0)


class Magi2Attention(nn.Module):

    def __init__(self, hidden_size: int, num_heads_q: int, num_heads_kv: int, head_dim: int, num_modality: int,
                 sink_token_num: int) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.num_heads_q = num_heads_q
        self.num_heads_kv = num_heads_kv
        self.q_size = num_heads_q * head_dim
        self.kv_size = num_heads_kv * head_dim
        self.pre_norm = MultiModalityRMSNorm(hidden_size, eps=1e-6, num_modality=num_modality)
        self.linear_g = ModalityGroupedLinear(hidden_size, num_heads_q, num_experts=num_modality)
        self.linear_qkv = ModalityGroupedLinear(hidden_size, self.q_size + 2 * self.kv_size, num_experts=num_modality)
        self.linear_proj = ModalityGroupedLinear(self.q_size, hidden_size, num_experts=num_modality)
        self.sinks = nn.Parameter(torch.empty(max(1, sink_token_num), num_heads_q, dtype=torch.float32))
        self.q_norm = MultiModalityRMSNorm(head_dim, num_modality=num_modality, out_dtype=torch.float32)
        self.k_norm = MultiModalityRMSNorm(head_dim, num_modality=num_modality, out_dtype=torch.float32)

    def forward(self, hidden_states: torch.Tensor, rope: torch.Tensor, seqlens: list[int],
                modality_dispatcher: ModalityDispatcher) -> torch.Tensor:
        num_tokens = hidden_states.size(0)
        x = self.pre_norm(hidden_states, modality_dispatcher=modality_dispatcher)
        g = self.linear_g(x, modality_dispatcher=modality_dispatcher)
        qkv = self.linear_qkv(x, modality_dispatcher=modality_dispatcher)
        q, k, v = torch.split(qkv, [self.q_size, self.kv_size, self.kv_size], dim=1)
        q = q.reshape(num_tokens, self.num_heads_q, self.head_dim)
        k = k.reshape(num_tokens, self.num_heads_kv, self.head_dim)
        v = v.reshape(num_tokens, self.num_heads_kv, self.head_dim)
        g = g.reshape(num_tokens, self.num_heads_q, 1)

        q = self.q_norm(q, modality_dispatcher=modality_dispatcher)
        k = self.k_norm(k, modality_dispatcher=modality_dispatcher)

        # Back to packed order for RoPE and segment boundaries.
        q = modality_dispatcher.inv_permute(q)
        k = modality_dispatcher.inv_permute(k)
        v = modality_dispatcher.inv_permute(v)

        sin_emb, cos_emb = rope.tensor_split(2, -1)
        q = apply_rotary_emb_torch(q, cos_emb, sin_emb)
        k = apply_rotary_emb_torch(k, cos_emb, sin_emb)
        q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()

        sinks = self.sinks
        sp_size = get_sp_world_size()
        if sp_size > 1:
            # [S_local, H, D] -> [S_total, H / sp, D]
            q, k, v = (sequence_model_parallel_all_to_all_4D(t.unsqueeze(0), scatter_dim=2, gather_dim=1).squeeze(0)
                       for t in (q, k, v))
            sinks = torch.chunk(sinks, sp_size, dim=-1)[get_sp_parallel_rank()]

        out = sink_varlen_attention(q, k, v, seqlens, sinks)

        if sp_size > 1:
            out = sequence_model_parallel_all_to_all_4D(out.unsqueeze(0), scatter_dim=1, gather_dim=2).squeeze(0)

        out = modality_dispatcher.permute(out)
        out = out * torch.sigmoid(g)
        out = out.reshape(-1, self.q_size).to(torch.bfloat16)
        return self.linear_proj(out, modality_dispatcher=modality_dispatcher)
