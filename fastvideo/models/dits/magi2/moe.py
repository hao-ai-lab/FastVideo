# SPDX-License-Identifier: Apache-2.0
# Adapted from SandAI-org/MAGI-2-preview (Apache-2.0), revision 073c84f2,
# inference/model/magi2_preview.py (``CoreMultiHeadMoE``,
# ``MultiHeadMoELayer``, ``ep_dispatch``) and inference/flash_mh_moe/route.py.
"""Multi-head mixture-of-experts for MAGI-2.

A token's ``hidden_size`` vector is split into ``num_heads`` chunks. Each
chunk is routed independently: every head owns a sigmoid router and
``num_experts`` SwiGLU7 experts that map ``d_head -> d_expert -> d_head``.

Expert parallelism ("head parallel") shards the heads over the sequence
parallel group: an all-to-all turns ``[S_local, H, d]`` into
``[S_total, H / ep, d]`` so each rank runs only its own heads' experts, and a
second all-to-all brings the outputs back. Each rank stores only its heads'
slice of the expert tensors; ``weight_loader`` slices them at load time.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fastvideo.distributed.communication_op import sequence_model_parallel_all_to_all_4D
from fastvideo.distributed.parallel_state import get_sp_parallel_rank, get_sp_world_size
from fastvideo.models.dits.magi2.layers import (ModalityDispatcher, ModalityGroupedLinear, MultiModalityRMSNorm,
                                                swiglu7)

# "auto": the vendored Triton kernel on Hopper, the PyTorch (grouped GEMM) path
# on Blackwell and CPU.
MOE_BACKENDS = ("auto", "triton", "torch")
_GROUPED_MM_MAX_GROUPS = 512
# Routed rows per grouped GEMM call. The gate/up products and the SwiGLU
# temporaries scale with it: at 540p (about 1.4M rows per 512 experts on
# each of 2 GPUs) one unbounded call needs ~30 GB on top of the weights.
_GROUPED_MM_MAX_ROWS = 1 << 18


def compute_topk_probs_and_indices(router_logits: torch.Tensor,
                                   top_k: int,
                                   score_func: str,
                                   expert_bias: torch.Tensor | None,
                                   route_norm: bool,
                                   norm_eps: float = 1e-12) -> tuple[torch.Tensor, torch.Tensor]:
    """Aux-loss-free top-k: the bias picks experts but does not weight them.

    ``router_logits``: ``[H, S, E]``; returns probs/indices ``[H, S, K]``.
    """
    num_heads, _, num_experts = router_logits.shape
    if score_func == "softmax":
        router_scores = F.softmax(router_logits, dim=-1)
    elif score_func == "sigmoid":
        router_scores = torch.sigmoid(router_logits)
    else:
        raise ValueError(f"Unknown score_func: {score_func}")
    topk_scores = router_scores
    if expert_bias is not None:
        topk_scores = topk_scores + expert_bias.view(num_heads, 1, num_experts)
    _, topk_indices = torch.topk(topk_scores, top_k, dim=-1)
    topk_probs = router_scores.gather(-1, topk_indices)
    if route_norm:
        topk_probs = F.normalize(topk_probs, p=1, dim=-1, eps=norm_eps)
    return topk_probs, topk_indices


def global_sort(topk_probs: torch.Tensor, topk_indices: torch.Tensor,
                num_experts: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CSR layout over flattened ``(head, expert)`` ids.

    Returns ``gather_ids [T]`` (token index per routed row), ``probs [T]``
    (fp32) and ``expert_offsets [H * E + 1]``.
    """
    num_heads, seqlen, top_k = topk_indices.shape
    device = topk_indices.device
    global_indices = topk_indices + torch.arange(num_heads, device=device).view(num_heads, 1, 1) * num_experts
    flat_indices = global_indices.reshape(-1)
    flat_probs = topk_probs.reshape(-1)
    flat_token_ids = torch.arange(seqlen, device=device).view(1, seqlen, 1).expand(num_heads, seqlen,
                                                                                    top_k).reshape(-1)
    sorted_order = flat_indices.argsort(stable=True)
    gather_ids = flat_token_ids[sorted_order].to(torch.int32)
    probs_sorted = flat_probs[sorted_order].float()
    expert_counts = torch.bincount(flat_indices, minlength=num_heads * num_experts)
    expert_offsets = torch.zeros(num_heads * num_experts + 1, device=device, dtype=torch.long)
    expert_offsets[1:] = expert_counts.cumsum(0)
    return gather_ids, probs_sorted, expert_offsets


def _expert_chunks(bounds: list[int]) -> list[tuple[int, int]]:
    """Split flat experts into ``[first, last)`` ranges of at most
    ``_GROUPED_MM_MAX_GROUPS`` experts and, unless one expert alone exceeds
    it, ``_GROUPED_MM_MAX_ROWS`` routed rows."""
    chunks = []
    num_experts = len(bounds) - 1
    first = 0
    while first < num_experts:
        last = first + 1
        while (last < num_experts and last - first < _GROUPED_MM_MAX_GROUPS
               and bounds[last + 1] - bounds[first] <= _GROUPED_MM_MAX_ROWS):
            last += 1
        chunks.append((first, last))
        first = last
    return chunks


def _expert_forward_torch(x: torch.Tensor, gather_ids: torch.Tensor, probs: torch.Tensor,
                          expert_offsets: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor,
                          w_down: torch.Tensor) -> torch.Tensor:
    """Reference expert computation; mirrors the Triton kernel's math.

    ``x``: ``[S, H, d]``; ``w_gate``/``w_up``: ``[H*E, d, I]``;
    ``w_down``: ``[H*E, I, d]``. Returns ``[S, H, d]`` in ``x.dtype``.
    """
    seqlen, num_heads, d_head = x.shape
    num_flat_experts = expert_offsets.numel() - 1
    experts_per_head = num_flat_experts // num_heads
    counts = expert_offsets.diff()
    head_ids = torch.repeat_interleave(
        torch.arange(num_flat_experts, device=x.device) // experts_per_head, counts)
    rows = gather_ids.long() * num_heads + head_ids
    x_sorted = x.reshape(seqlen * num_heads, d_head).index_select(0, rows)

    if x.is_cuda and hasattr(torch, "_grouped_mm"):
        # ``_grouped_mm`` rejects calls with 1024 or more groups.
        y_sorted = x_sorted.new_empty(x_sorted.shape, dtype=torch.float32)
        bounds = expert_offsets.tolist()
        for first, last in _expert_chunks(bounds):
            row_start, row_end = bounds[first], bounds[last]
            if row_end == row_start:
                continue
            offs = (expert_offsets[first + 1:last + 1] - row_start).to(torch.int32)
            xs = x_sorted[row_start:row_end]
            gate = torch._grouped_mm(xs, w_gate[first:last], offs=offs)
            up = torch._grouped_mm(xs, w_up[first:last], offs=offs)
            hidden = swiglu7(torch.stack((gate, up), dim=-1).flatten(-2), out_dtype=w_down.dtype)
            y_sorted[row_start:row_end] = torch._grouped_mm(hidden, w_down[first:last], offs=offs).float()
    else:
        y_sorted = x_sorted.new_zeros(x_sorted.shape, dtype=torch.float32)
        bounds = expert_offsets.tolist()
        for expert in range(num_flat_experts):
            start, end = bounds[expert], bounds[expert + 1]
            if end == start:
                continue
            xs = x_sorted[start:end].float()
            gate = xs @ w_gate[expert].float()
            up = xs @ w_up[expert].float()
            hidden = swiglu7(torch.stack((gate, up), dim=-1).flatten(-2), out_dtype=w_down.dtype)
            y_sorted[start:end] = hidden.float() @ w_down[expert].float()

    y_sorted = (y_sorted * probs.unsqueeze(-1)).to(x.dtype)
    y = torch.zeros(seqlen * num_heads, d_head, device=x.device, dtype=x.dtype)
    y.index_add_(0, rows, y_sorted)
    return y.view(seqlen, num_heads, d_head)


def _make_ep_weight_loader(num_rows_global: int):
    """Slice the ``(head, expert)``-major checkpoint rows this rank owns."""

    def weight_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        local_rows = param.shape[0]
        if loaded_weight.shape[0] != num_rows_global:
            raise ValueError(f"Expected {num_rows_global} expert rows, got {tuple(loaded_weight.shape)}")
        start = get_sp_parallel_rank() * local_rows
        param.data.copy_(loaded_weight[start:start + local_rows])

    return weight_loader


class Magi2MultiHeadMoE(nn.Module):
    """Routed experts of one MoE layer (official ``CoreMultiHeadMoE``)."""

    def __init__(self, hidden_size: int, num_heads: int, num_experts: int, top_k: int, expert_intermediate_size: int,
                 score_func: str, route_norm: bool, route_scale: float, router_bias_source: str) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.num_heads = num_heads
        self.num_experts = num_experts
        self.top_k = top_k
        self.d_head = hidden_size // num_heads
        self.d_expert = expert_intermediate_size
        self.score_func = score_func
        self.route_norm = route_norm
        self.route_scale = route_scale
        self.router_bias_source = router_bias_source
        self.backend = "auto"
        # Sequential scatter instead of atomics in the Triton kernel, for
        # bit-reproducible outputs (official ``MAGI2_DETERMINISTIC=1``).
        self.deterministic = False

        self.ep_size = get_sp_world_size()
        if num_heads % self.ep_size != 0:
            # The official runtime pads heads with zero experts here. FastVideo
            # requires an even split instead (sp_size in {1, 2, 3, 4, 6, 12}).
            raise ValueError(f"MAGI-2 expert parallelism needs num_heads ({num_heads}) divisible by "
                             f"sp_size ({self.ep_size})")
        self.local_num_heads = num_heads // self.ep_size
        local_rows = self.local_num_heads * num_experts
        global_rows = num_heads * num_experts

        self.gate = nn.Parameter(torch.empty(local_rows, self.d_head, dtype=torch.float32))
        self.W_gate = nn.Parameter(torch.empty(local_rows, self.d_head, self.d_expert, dtype=torch.bfloat16))
        self.W_up = nn.Parameter(torch.empty(local_rows, self.d_head, self.d_expert, dtype=torch.bfloat16))
        self.W_down = nn.Parameter(torch.empty(local_rows, self.d_expert, self.d_head, dtype=torch.bfloat16))
        self.router = nn.Module()
        # Stored as frozen parameters (not buffers) so the loader's per-
        # parameter ``weight_loader`` can slice them for expert parallelism.
        self.router.expert_bias = nn.Parameter(torch.zeros(local_rows, dtype=torch.float32), requires_grad=False)
        self.router.expert_bias_ema = nn.Parameter(torch.zeros(local_rows, dtype=torch.float32),
                                                   requires_grad=False)
        loader = _make_ep_weight_loader(global_rows)
        for param in (self.gate, self.W_gate, self.W_up, self.W_down, self.router.expert_bias,
                      self.router.expert_bias_ema):
            param.weight_loader = loader  # type: ignore[attr-defined]

    def _route(self, x_heads: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        num_heads = x_heads.size(1)
        gate = self.gate.view(num_heads, self.num_experts, self.d_head).float()
        router_logits = torch.einsum("shd,hed->hse", x_heads.float(), gate)
        bias = self.router.expert_bias_ema if self.router_bias_source == "ema" else self.router.expert_bias
        topk_probs, topk_indices = compute_topk_probs_and_indices(router_logits,
                                                                  top_k=self.top_k,
                                                                  score_func=self.score_func,
                                                                  expert_bias=bias.view(num_heads, self.num_experts),
                                                                  route_norm=self.route_norm)
        return topk_probs * self.route_scale, topk_indices

    def _use_triton(self, x: torch.Tensor) -> bool:
        if self.backend == "torch":
            return False
        if self.backend == "triton":
            return True
        if not (x.is_cuda and self.d_head % 64 == 0 and self.d_expert % 32 == 0):
            return False
        # On Blackwell the grouped-GEMM path is ~3.5x faster than the Triton
        # kernel (16k tokens x 12 heads x 256 experts on B200).
        return torch.cuda.get_device_capability(x.device)[0] < 10

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_heads = x.view(-1, self.num_heads, self.d_head)
        if self.ep_size > 1:
            # [S_local, H, d] -> [S_total, H / ep, d]
            x_heads = sequence_model_parallel_all_to_all_4D(x_heads.unsqueeze(0), scatter_dim=2,
                                                            gather_dim=1).squeeze(0)
        topk_probs, topk_indices = self._route(x_heads)
        gather_ids, probs, expert_offsets = global_sort(topk_probs, topk_indices, self.num_experts)
        if gather_ids.numel() == 0:
            out = torch.zeros_like(x_heads)
        elif self._use_triton(x_heads):
            from fastvideo.models.dits.magi2.mh_moe_triton import mh_moe_fwd_func
            out = mh_moe_fwd_func(x=x_heads,
                                  gather_ids=gather_ids,
                                  probs=probs,
                                  expert_offsets=expert_offsets,
                                  W_gate=self.W_gate,
                                  W_up=self.W_up,
                                  W_down=self.W_down,
                                  deterministic=self.deterministic)
        else:
            out = _expert_forward_torch(x_heads, gather_ids, probs, expert_offsets, self.W_gate, self.W_up,
                                        self.W_down)
        if self.ep_size > 1:
            out = sequence_model_parallel_all_to_all_4D(out.unsqueeze(0), scatter_dim=1, gather_dim=2).squeeze(0)
        return out.reshape(-1, self.num_heads * self.d_head)


class Magi2MoELayer(nn.Module):
    """Pre-norm -> split -> routed experts -> merge, plus shared experts."""

    def __init__(self, hidden_size: int, num_modality: int, moe_num_heads: int, moe_num_experts: int, moe_top_k: int,
                 expert_intermediate_size: int, shared_expert_intermediate_size: int,
                 modality_specific_expert_intermediate_size: int, score_func: str, route_norm: bool,
                 route_scale: float, router_bias_source: str) -> None:
        super().__init__()
        self.shared_size = shared_expert_intermediate_size
        self.modality_size = modality_specific_expert_intermediate_size
        self.moe_mlp = Magi2MultiHeadMoE(hidden_size, moe_num_heads, moe_num_experts, moe_top_k,
                                         expert_intermediate_size, score_func, route_norm, route_scale,
                                         router_bias_source)
        self.shared_expert_fc1 = ModalityGroupedLinear(hidden_size, shared_expert_intermediate_size * 2)
        self.shared_expert_fc2 = ModalityGroupedLinear(shared_expert_intermediate_size, hidden_size)
        self.modality_specific_shared_expert_fc1 = ModalityGroupedLinear(
            hidden_size, modality_specific_expert_intermediate_size * 2, num_experts=num_modality)
        self.modality_specific_shared_expert_fc2 = ModalityGroupedLinear(modality_specific_expert_intermediate_size,
                                                                         hidden_size,
                                                                         num_experts=num_modality)
        self.pre_norm = MultiModalityRMSNorm(hidden_size, num_modality=num_modality)
        self.split_linear = ModalityGroupedLinear(hidden_size, hidden_size)
        self.merge_linear = ModalityGroupedLinear(hidden_size, hidden_size)

    def _shared_expert_forward(self, norm_output: torch.Tensor,
                               modality_dispatcher: ModalityDispatcher) -> torch.Tensor:
        x1 = self.shared_expert_fc1(norm_output)
        x2 = self.modality_specific_shared_expert_fc1(norm_output, modality_dispatcher=modality_dispatcher)
        x = swiglu7(torch.concat([x1, x2], dim=-1))
        x1, x2 = x.split([self.shared_size, self.modality_size], dim=-1)
        x1 = self.shared_expert_fc2(x1)
        x2 = self.modality_specific_shared_expert_fc2(x2.contiguous(), modality_dispatcher=modality_dispatcher)
        return x1 + x2

    def forward(self, hidden_states: torch.Tensor, modality_dispatcher: ModalityDispatcher) -> torch.Tensor:
        norm_output = self.pre_norm(hidden_states, modality_dispatcher=modality_dispatcher)
        moe_out = self.merge_linear(self.moe_mlp(self.split_linear(norm_output)))
        return moe_out + self._shared_expert_forward(norm_output, modality_dispatcher)


class Magi2MLP(nn.Module):
    """Dense SwiGLU7 MLP, optionally with one weight set per modality."""

    def __init__(self, hidden_size: int, intermediate_size: int, num_modality: int) -> None:
        super().__init__()
        self.pre_norm = MultiModalityRMSNorm(hidden_size, num_modality=num_modality)
        self.up_gate_proj = ModalityGroupedLinear(hidden_size, intermediate_size * 2, num_experts=num_modality)
        self.down_proj = ModalityGroupedLinear(intermediate_size, hidden_size, num_experts=num_modality)

    def forward(self, x: torch.Tensor, modality_dispatcher: ModalityDispatcher) -> torch.Tensor:
        x = self.pre_norm(x, modality_dispatcher=modality_dispatcher)
        x = self.up_gate_proj(x, modality_dispatcher=modality_dispatcher)
        x = swiglu7(x)
        return self.down_proj(x, modality_dispatcher=modality_dispatcher)


def dense_intermediate_size(hidden_size: int, intermediate_factor: int) -> int:
    """Gated-activation width rule from the official ``TransformerLayer``."""
    return int(hidden_size * intermediate_factor * 2 / 3) // 128 * 128


__all__ = [
    "MOE_BACKENDS",
    "Magi2MLP",
    "Magi2MoELayer",
    "Magi2MultiHeadMoE",
    "compute_topk_probs_and_indices",
    "dense_intermediate_size",
    "global_sort",
]
