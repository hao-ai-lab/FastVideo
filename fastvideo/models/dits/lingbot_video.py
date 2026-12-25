# SPDX-License-Identifier: Apache-2.0
"""FastVideo-native LingBot-Video Dense and MoE diffusion transformers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from fastvideo.configs.models.dits.lingbot_video import LingBotVideoConfig, _is_lingbot_video_block
from fastvideo.distributed.communication_op import (
    sequence_model_parallel_all_gather_with_unpad,
    sequence_model_parallel_all_to_all_4D,
    sequence_model_parallel_shard,
)
from fastvideo.distributed.parallel_state import get_sp_world_size, model_parallel_is_initialized
from fastvideo.layers.linear import ReplicatedLinear
from fastvideo.layers.visual_embedding import Timesteps
from fastvideo.models.dits.base import BaseDiT
from fastvideo.platforms import AttentionBackendEnum


@dataclass
class LingBotVideoTransformerOutput:
    """Output container matching the released transformer contract."""

    sample: torch.Tensor


_FP32_MODULE_NAMES = (
    "time_embedder",
    "time_modulation",
    "scale_shift_table",
    "norm",
    "norm1",
    "norm2",
    "norm_q",
    "norm_k",
    "norm_post_attn",
    "norm_post_ffn",
    "norm_out",
    "norm_out_modulation",
    "router",
)


def _keep_in_fp32(name: str) -> bool:
    """Return whether a released checkpoint module keeps fp32 parameters."""
    return any(module_name in name.split(".") for module_name in _FP32_MODULE_NAMES)


def _sequence_parallel_world_size() -> int:
    """Use standalone single-rank behavior before distributed initialization."""
    return get_sp_world_size() if model_parallel_is_initialized() else 1


class LingBotVideoLinear(ReplicatedLinear):
    """Replicated FastVideo linear with the tensor-only official call contract."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return super().forward(hidden_states)[0]


class LingBotVideoRMSNorm(nn.Module):
    """RMSNorm with fp32 accumulation and input-dtype output."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalize the last dimension using the official accumulation order."""
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).to(input_dtype)


def _apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Apply complex 3D rotary embeddings to `(B, S, H, D)` tensors."""
    with torch.amp.autocast("cuda", enabled=False):
        x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        return torch.view_as_real(x_complex * freqs_cis.unsqueeze(2)).flatten(3).type_as(x)


class LingBotVideoRotaryEmbedding(nn.Module):
    """Complex64 rotary table indexed by temporal and spatial positions."""

    def __init__(self, axes_dims: tuple[int, ...], axes_lens: tuple[int, ...], theta: float) -> None:
        super().__init__()
        self.axes_dims = tuple(axes_dims)
        self.axes_lens = list(axes_lens)
        self.theta = theta
        self.freqs_cis: list[torch.Tensor] | None = None

    @staticmethod
    def _precompute(dims: tuple[int, ...], lengths: tuple[int, ...], theta: float) -> list[torch.Tensor]:
        """Build the per-axis complex frequency tables on CPU."""
        tables: list[torch.Tensor] = []
        for dim, length in zip(dims, lengths, strict=True):
            frequencies = 1.0 / (theta**(torch.arange(0, dim, 2, dtype=torch.float64, device="cpu") / dim))
            positions = torch.arange(length, dtype=torch.float64, device="cpu")
            phases = torch.outer(positions, frequencies).float()
            tables.append(torch.polar(torch.ones_like(phases), phases).to(torch.complex64))
        return tables

    def forward(self, position_ids: torch.Tensor, maxima: tuple[int, ...] | None = None) -> torch.Tensor:
        """Gather and concatenate rotary frequencies for `(S, 3)` positions, growing the tables when needed."""
        if maxima is None:
            maxima = tuple(int(value) for value in position_ids.max(dim=0).values.tolist())
        if self.freqs_cis is None or any(maximum >= length
                                         for maximum, length in zip(maxima, self.axes_lens, strict=True)):
            for index, maximum in enumerate(maxima):
                if maximum >= self.axes_lens[index]:
                    self.axes_lens[index] = int(maximum * 1.5) + 1
            self.freqs_cis = self._precompute(self.axes_dims, tuple(self.axes_lens), self.theta)
        if self.freqs_cis[0].device != position_ids.device:
            self.freqs_cis = [table.to(position_ids.device) for table in self.freqs_cis]
        return torch.cat([self.freqs_cis[index][position_ids[:, index]] for index in range(len(self.axes_dims))],
                         dim=-1)


def _make_joint_position_ids(
    text_len: int,
    grid_t: int,
    grid_h: int,
    grid_w: int,
    device: torch.device,
) -> torch.Tensor:
    """Create official `[video; text]` 3D positions for one sample."""
    temporal = torch.arange(grid_t, device=device, dtype=torch.int32) + text_len + 1
    height = torch.arange(grid_h, device=device, dtype=torch.int32)
    width = torch.arange(grid_w, device=device, dtype=torch.int32)
    video_positions = torch.stack(torch.meshgrid(temporal, height, width, indexing="ij"), dim=-1).flatten(0, 2)
    text_positions = torch.zeros(text_len, 3, device=device, dtype=torch.int32)
    text_positions[:, 0] = torch.arange(1, text_len + 1, device=device)
    return torch.cat([video_positions, text_positions], dim=0)


class LingBotVideoTextEmbedder(nn.Module):
    """Project Qwen3-VL hidden states into the DiT hidden dimension."""

    def __init__(self, text_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.norm = LingBotVideoRMSNorm(text_dim, eps=1e-6)
        self.linear_1 = LingBotVideoLinear(text_dim, hidden_size, bias=True)
        self.linear_2 = LingBotVideoLinear(hidden_size, hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.silu(self.linear_1(self.norm(hidden_states))))


class LingBotVideoAttention(nn.Module):
    """Joint video-text attention shared by the Dense and MoE variants."""

    def __init__(self, hidden_size: int, num_heads: int, norm_eps: float, qkv_bias: bool, out_bias: bool) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.to_q = LingBotVideoLinear(hidden_size, hidden_size, bias=qkv_bias)
        self.to_k = LingBotVideoLinear(hidden_size, hidden_size, bias=qkv_bias)
        self.to_v = LingBotVideoLinear(hidden_size, hidden_size, bias=qkv_bias)
        self.norm_q = LingBotVideoRMSNorm(self.head_dim, norm_eps)
        self.norm_k = LingBotVideoRMSNorm(self.head_dim, norm_eps)
        self.to_out = LingBotVideoLinear(hidden_size, hidden_size, bias=out_bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        original_seq_len: int | None = None,
    ) -> torch.Tensor:
        """Run non-causal SDPA. `original_seq_len` is set when the tokens are sharded across ranks."""
        heads = (self.num_heads, self.head_dim)
        query = _apply_rotary_emb(self.norm_q(self.to_q(hidden_states).unflatten(2, heads)), rotary_emb)
        key = _apply_rotary_emb(self.norm_k(self.to_k(hidden_states).unflatten(2, heads)), rotary_emb)
        value = self.to_v(hidden_states).unflatten(2, heads)

        if original_seq_len is not None:
            # Attention needs the full unpadded joint sequence while projections
            # and residual blocks stay sharded over tokens.
            qkv = torch.cat([query, key, value], dim=0)
            qkv = sequence_model_parallel_all_to_all_4D(qkv, scatter_dim=2, gather_dim=1)
            padded_seq_len = qkv.shape[1]
            query, key, value = qkv[:, :original_seq_len].chunk(3, dim=0)
        output = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
        ).transpose(1, 2)
        if original_seq_len is not None:
            output = F.pad(output, (0, 0, 0, 0, 0, padded_seq_len - original_seq_len))
            output = sequence_model_parallel_all_to_all_4D(output, scatter_dim=1, gather_dim=2)
        return self.to_out(output.reshape(*hidden_states.shape[:2], -1).type_as(hidden_states))


class LingBotVideoMLP(nn.Module):
    """Dense SwiGLU feed-forward network."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = LingBotVideoLinear(hidden_size, intermediate_size, bias=False)
        self.up_proj = LingBotVideoLinear(hidden_size, intermediate_size, bias=False)
        self.down_proj = LingBotVideoLinear(intermediate_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class LingBotVideoRouter(nn.Module):
    """Released token-choice router with bias-only expert selection correction."""

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        score_func: str,
        norm_topk_prob: bool,
        n_group: int | None,
        topk_group: int | None,
        route_scale: float,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.score_func = score_func
        self.norm_topk_prob = norm_topk_prob
        self.n_group = n_group
        self.topk_group = topk_group
        self.route_scale = route_scale
        self.weight = nn.Parameter(torch.empty(num_experts, hidden_size))
        self.register_buffer("e_score_correction_bias", torch.zeros(num_experts), persistent=True)

    def _group_limited_topk(self, scores_for_choice: torch.Tensor) -> torch.Tensor:
        """Restrict token choices to the `topk_group` groups with the strongest top-two expert scores."""
        grouped = scores_for_choice.view(scores_for_choice.shape[0], self.n_group, self.num_experts // self.n_group)
        group_scores = grouped.topk(2, dim=-1)[0].sum(dim=-1)
        group_indices = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(1, group_indices, True)
        masked_scores = grouped.masked_fill(~group_mask.unsqueeze(-1), float("-inf")).flatten(1)
        return torch.topk(masked_scores, k=self.top_k, dim=-1, sorted=False)[1]

    def forward(self,
                tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Score in fp32, select with correction bias, and weight without it."""
        with torch.amp.autocast(tokens.device.type, enabled=False):
            logits = F.linear(tokens.float(), self.weight.float())
        scores = F.softmax(logits, dim=-1) if self.score_func == "softmax" else logits.sigmoid()
        scores_for_choice = scores + self.e_score_correction_bias.unsqueeze(0)
        if self.n_group is not None and self.n_group > 1:
            top_indices = self._group_limited_topk(scores_for_choice)
        else:
            top_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        top_scores = scores.gather(1, top_indices)
        if self.top_k > 1 and self.norm_topk_prob:
            top_scores = top_scores / (top_scores.sum(dim=-1, keepdim=True) + 1e-20)
        top_scores = top_scores * self.route_scale
        return top_indices, top_scores.to(tokens.dtype), logits, scores, scores_for_choice


class LingBotVideoGroupedExperts(nn.Module):
    """Released grouped-expert parameter layout: w1/w3 `[E,I,H]`, w2 `[E,H,I]`."""

    def __init__(self, num_experts: int, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.w1 = nn.Parameter(torch.empty(num_experts, intermediate_size, hidden_size))
        self.w2 = nn.Parameter(torch.empty(num_experts, hidden_size, intermediate_size))
        self.w3 = nn.Parameter(torch.empty(num_experts, intermediate_size, hidden_size))


def _round_up_to_multiple(value: Any, multiple: int) -> Any:
    """Round an integer or integer tensor up to the next multiple."""
    return ((value + multiple - 1) // multiple) * multiple


class LingBotVideoSparseMoeBlock(nn.Module):
    """Token-choice sparse feed-forward block matching the released state surface."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        moe_intermediate_size: int,
        score_func: str,
        norm_topk_prob: bool,
        n_group: int | None,
        topk_group: int | None,
        routed_scaling_factor: float,
        n_shared_experts: int | None,
    ) -> None:
        super().__init__()
        del intermediate_size
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.router = LingBotVideoRouter(hidden_size, num_experts, top_k, score_func, norm_topk_prob, n_group,
                                         topk_group, routed_scaling_factor)
        self.experts = LingBotVideoGroupedExperts(num_experts, hidden_size, moe_intermediate_size)
        self.shared_experts = None
        if n_shared_experts is not None and n_shared_experts > 0:
            self.shared_experts = LingBotVideoMLP(hidden_size, moe_intermediate_size * n_shared_experts)

    @staticmethod
    def _reorder_tokens(
        tokens: torch.Tensor,
        top_scores: torch.Tensor,
        top_indices: torch.Tensor,
        num_experts: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        """Pack active token choices into stable expert-major order."""
        num_tokens, top_k = top_indices.shape
        flat_scores = top_scores.reshape(-1)
        active_positions = torch.where(flat_scores != 0)[0]
        active_experts = top_indices.reshape(-1)[active_positions]
        counts = torch.zeros(num_experts, device=tokens.device, dtype=torch.int64)
        counts.scatter_add_(0, active_experts, torch.ones_like(active_experts))
        sorted_positions = active_positions[torch.argsort(active_experts, stable=True)]
        permuted_tokens = tokens[sorted_positions // top_k]
        return permuted_tokens, counts, sorted_positions, flat_scores[sorted_positions], num_tokens, top_k

    @staticmethod
    def _pad_grouped_tokens(tokens: torch.Tensor,
                            counts: torch.Tensor,
                            align: int = 8) -> tuple[torch.Size, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Align each expert segment for `torch._grouped_mm` and retain unpad indices."""
        num_tokens = tokens.shape[0]
        max_length = _round_up_to_multiple(num_tokens + counts.shape[0] * align, align)
        # Build the small padding index on CPU after one synchronization instead
        # of reading three CUDA scalars for every expert.
        counts_cpu = counts.to(device="cpu", dtype=torch.int64)
        aligned_counts_cpu = _round_up_to_multiple(torch.clamp_min(counts_cpu, align), align).to(torch.int32)
        write_offsets = torch.cumsum(aligned_counts_cpu, dim=0) - aligned_counts_cpu
        # Every slot not written below points at the shared zero row appended to the tokens.
        permuted_indices = torch.full((max_length, ), num_tokens, dtype=torch.int64, device="cpu")
        start = 0
        for expert_index in range(counts_cpu.shape[0]):
            length, write_start = int(counts_cpu[expert_index]), int(write_offsets[expert_index])
            permuted_indices[write_start:write_start + length] = torch.arange(start, start + length, device="cpu")
            start += length
        permuted_indices = permuted_indices.to(tokens.device)
        tokens_with_pad = torch.vstack((tokens, tokens.new_zeros((tokens.shape[-1], ))))
        return (tokens_with_pad.shape, tokens_with_pad[permuted_indices], permuted_indices,
                aligned_counts_cpu.to(tokens.device))

    @staticmethod
    def _unpad_grouped_tokens(output: torch.Tensor, input_shape: torch.Size,
                              permuted_indices: torch.Tensor) -> torch.Tensor:
        """Undo per-expert alignment while dropping the shared padding row."""
        unpermuted = output.new_empty(input_shape)
        unpermuted[permuted_indices, :] = output
        return unpermuted[:-1]

    def _run_grouped_experts(self, tokens: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        """Use the released bf16 grouped matmuls on CUDA and an eager CPU fallback."""
        if tokens.device.type == "cpu" or not hasattr(torch, "_grouped_mm"):
            return self._run_experts_for_loop(tokens, counts)
        input_shape, padded_tokens, permuted_indices, aligned_counts = self._pad_grouped_tokens(tokens, counts)
        offsets = torch.cumsum(aligned_counts, dim=0, dtype=torch.int32)

        def grouped_mm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            # Cast per call: sharing one bf16 copy would sum the token gradients of w1 and w3 in bf16
            return torch._grouped_mm(x.bfloat16(), weight.bfloat16().transpose(-2, -1), offs=offsets)

        hidden = F.silu(grouped_mm(padded_tokens, self.experts.w1)) * grouped_mm(padded_tokens, self.experts.w3)
        output = grouped_mm(hidden, self.experts.w2).type_as(padded_tokens)
        return self._unpad_grouped_tokens(output, input_shape, permuted_indices)

    def _run_experts_for_loop(self, tokens: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        """Evaluate contiguous expert segments eagerly for CPU correctness tests."""
        outputs: list[torch.Tensor] = []
        for expert_index, expert_tokens in enumerate(torch.split(tokens, counts.tolist(), dim=0)):
            if expert_tokens.numel() == 0:
                continue
            hidden = F.silu(expert_tokens @ self.experts.w1[expert_index].transpose(-2, -1))
            hidden = hidden * (expert_tokens @ self.experts.w3[expert_index].transpose(-2, -1))
            outputs.append(hidden @ self.experts.w2[expert_index].transpose(-2, -1))
        return torch.cat(outputs, dim=0) if outputs else torch.zeros_like(tokens)

    @staticmethod
    def _restore_tokens(
        expert_output: torch.Tensor,
        sorted_positions: torch.Tensor,
        sorted_scores: torch.Tensor,
        num_tokens: int,
        top_k: int,
    ) -> torch.Tensor:
        """Restore token order and combine expert outputs with fp32 weighted sums."""
        hidden_size = expert_output.shape[-1]
        unsorted = expert_output.new_zeros(num_tokens * top_k, hidden_size)
        unsorted[sorted_positions] = expert_output
        scores = sorted_scores.new_zeros(num_tokens * top_k, 1)
        scores[sorted_positions, 0] = sorted_scores
        weighted = unsorted.view(num_tokens, top_k, hidden_size).float() * scores.view(num_tokens, top_k, 1)
        return weighted.sum(dim=1).to(expert_output.dtype)

    def _run_selected_experts(
        self,
        tokens: torch.Tensor,
        top_scores: torch.Tensor,
        top_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Dispatch routed choices, execute experts, and restore token-major order."""
        permuted_tokens, counts, *routing = self._reorder_tokens(tokens, top_scores, top_indices,
                                                                 self.router.num_experts)
        return self._restore_tokens(self._run_grouped_experts(permuted_tokens, counts), *routing)

    def forward(self, hidden_states: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Route token choices, zero padded routes, and add optional shared experts."""
        tokens = hidden_states.view(-1, self.hidden_size)
        top_indices, top_scores = self.router(tokens)[:2]
        if padding_mask is not None:
            top_scores = top_scores * padding_mask.unsqueeze(-1).to(top_scores.dtype)
            top_scores = top_scores / (top_scores.sum(dim=-1, keepdim=True) + 1e-9)
            top_scores = top_scores * self.router.route_scale
        output = self._run_selected_experts(tokens, top_scores, top_indices)
        output = output.view(hidden_states.shape[0], -1, self.hidden_size)
        if self.shared_experts is not None:
            output = output + self.shared_experts(hidden_states)
        return output


class LingBotVideoBlock(nn.Module):
    """One Dense or sparse LingBot-Video transformer block."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        intermediate_size: int,
        norm_eps: float,
        qkv_bias: bool,
        out_bias: bool,
        num_experts: int,
        num_experts_per_tok: int,
        moe_intermediate_size: int,
        decoder_sparse_step: int,
        mlp_only_layers: tuple[int, ...] | list[int],
        n_shared_experts: int | None,
        score_func: str,
        norm_topk_prob: bool,
        n_group: int | None,
        topk_group: int | None,
        routed_scaling_factor: float,
        layer_idx: int,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.scale_shift_table = nn.Parameter(torch.zeros(1, 6 * hidden_size))
        self.norm1 = LingBotVideoRMSNorm(hidden_size, norm_eps)
        self.attn = LingBotVideoAttention(hidden_size, num_attention_heads, norm_eps, qkv_bias, out_bias)
        self.norm_post_attn = LingBotVideoRMSNorm(hidden_size, norm_eps)
        self.norm2 = LingBotVideoRMSNorm(hidden_size, norm_eps)
        if layer_idx not in mlp_only_layers and (num_experts > 0 and (layer_idx + 1) % decoder_sparse_step == 0):
            self.ffn = LingBotVideoSparseMoeBlock(hidden_size, intermediate_size, num_experts, num_experts_per_tok,
                                                  moe_intermediate_size, score_func, norm_topk_prob, n_group,
                                                  topk_group, routed_scaling_factor, n_shared_experts)
        else:
            self.ffn = LingBotVideoMLP(hidden_size, intermediate_size)
        self.norm_post_ffn = LingBotVideoRMSNorm(hidden_size, norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb6: torch.Tensor,
        rotary_emb: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        moe_padding_mask: torch.Tensor | None = None,
        original_seq_len: int | None = None,
    ) -> torch.Tensor:
        """Run attention and configured feed-forward residual branches with fp32 AdaLN."""
        expected_tokens = hidden_states.shape[0] * hidden_states.shape[1]
        if temb6.ndim != 2 or temb6.shape[0] != expected_tokens:
            raise ValueError("LingBotVideoBlock expects token-level temb6 with shape "
                             f"(B*S, 6D); got {tuple(temb6.shape)} for {tuple(hidden_states.shape)}.")
        modulation = temb6.view(*hidden_states.shape[:2], -1) + self.scale_shift_table.unsqueeze(0)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation.chunk(6, dim=-1)
        gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
        scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp
        bulk_dtype = self.attn.to_q.weight.dtype

        attention_input = (self.norm1(hidden_states) * scale_msa + shift_msa).to(bulk_dtype)
        attention_output = self.attn(attention_input, rotary_emb, attention_mask, original_seq_len)
        hidden_states = hidden_states + (gate_msa * self.norm_post_attn(attention_output)).to(hidden_states.dtype)

        mlp_input = (self.norm2(hidden_states) * scale_mlp + shift_mlp).to(bulk_dtype)
        if isinstance(self.ffn, LingBotVideoSparseMoeBlock):
            mlp_output = self.ffn(mlp_input, padding_mask=moe_padding_mask)
        else:
            mlp_output = self.ffn(mlp_input)
        return hidden_states + (gate_mlp * self.norm_post_ffn(mlp_output)).to(hidden_states.dtype)


class LingBotVideoTimestepEmbedding(nn.Module):
    """Two-layer timestep embedding with released parameter names."""

    def __init__(self, input_dim: int, hidden_size: int, bias: bool) -> None:
        super().__init__()
        self.linear_1 = LingBotVideoLinear(input_dim, hidden_size, bias=bias)
        self.linear_2 = LingBotVideoLinear(hidden_size, hidden_size, bias=bias)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.silu(self.linear_1(sample)))


class LingBotVideoTransformer3DModel(BaseDiT):
    """LingBot-Video DiT with a source-compatible Dense or MoE state surface."""

    _fsdp_shard_conditions = [_is_lingbot_video_block]
    _compile_conditions = [_is_lingbot_video_block]
    _supported_attention_backends = (
        AttentionBackendEnum.TORCH_SDPA,
        AttentionBackendEnum.FLASH_ATTN,
    )
    param_names_mapping = {r"^(.*)$": r"\1"}
    reverse_param_names_mapping = {r"^(.*)$": r"\1"}

    def _get_parameter_dtype(self, name: str, default_dtype: torch.dtype) -> torch.dtype:
        """Select the released mixed-precision dtype while loading each parameter."""
        return torch.float32 if _keep_in_fp32(name) else default_dtype

    def __init__(self, config: LingBotVideoConfig, hf_config: dict[str, Any]) -> None:
        """Construct the Dense or MoE variant from its released transformer config."""
        config.update_model_arch(hf_config)
        super().__init__(config, hf_config)
        head_dim = config.hidden_size // config.num_attention_heads
        if head_dim != sum(config.axes_dims):
            raise ValueError(f"head_dim {head_dim} != sum(axes_dims) {sum(config.axes_dims)}")
        sp_world_size = _sequence_parallel_world_size()
        assert config.num_attention_heads % sp_world_size == 0, (
            f"The number of attention heads ({config.num_attention_heads}) must be divisible by "
            f"the sequence parallel size ({sp_world_size})")
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_channels_latents = config.in_channels
        patch_volume = math.prod(config.patch_size)
        self.patch_embedder = LingBotVideoLinear(config.in_channels * patch_volume,
                                                 config.hidden_size,
                                                 bias=config.patch_embed_bias)
        self.time_proj = Timesteps(config.freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.time_embedder = LingBotVideoTimestepEmbedding(config.freq_dim, config.hidden_size,
                                                           config.timestep_mlp_bias)
        self.time_modulation = nn.Sequential(nn.SiLU(), LingBotVideoLinear(config.hidden_size, 6 * config.hidden_size))
        self.text_embedder = LingBotVideoTextEmbedder(config.text_dim, config.hidden_size)
        self.rope = LingBotVideoRotaryEmbedding(tuple(config.axes_dims), tuple(config.axes_lens), config.rope_theta)
        self.blocks = nn.ModuleList([
            LingBotVideoBlock(
                config.hidden_size,
                config.num_attention_heads,
                config.intermediate_size,
                config.norm_eps,
                config.qkv_bias,
                config.out_bias,
                config.num_experts,
                config.num_experts_per_tok,
                config.moe_intermediate_size,
                config.decoder_sparse_step,
                config.mlp_only_layers,
                config.n_shared_experts,
                config.score_func,
                config.norm_topk_prob,
                config.n_group,
                config.topk_group,
                config.routed_scaling_factor,
                layer_index,
            ) for layer_index in range(config.depth)
        ])
        self.norm_out = nn.LayerNorm(config.hidden_size, elementwise_affine=False, eps=config.norm_eps)
        self.norm_out_modulation = nn.Sequential(nn.SiLU(),
                                                 LingBotVideoLinear(config.hidden_size, 2 * config.hidden_size))
        self.proj_out = LingBotVideoLinear(config.hidden_size, patch_volume * config.out_channels)
        self.__post_init__()

    def to(self, *args: Any, **kwargs: Any) -> LingBotVideoTransformer3DModel:
        """Cast bulk weights while retaining the released fp32-sensitive modules."""
        device, dtype, non_blocking, _ = torch._C._nn._parse_to(*args, **kwargs)
        if dtype is None or dtype == torch.float32 or not dtype.is_floating_point:
            return super().to(*args, **kwargs)
        if device is not None:
            super().to(device=device, non_blocking=non_blocking)
        for name, tensor in [*self.named_parameters(), *self.named_buffers()]:
            if torch.is_floating_point(tensor):
                target_dtype = self._get_parameter_dtype(name, dtype)
                tensor.data = tensor.data.to(target_dtype, non_blocking=non_blocking)
                if tensor.grad is not None:
                    tensor.grad.data = tensor.grad.data.to(target_dtype, non_blocking=non_blocking)
        return self

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor | list[torch.Tensor],
        encoder_hidden_states_image: torch.Tensor | list[torch.Tensor] | None = None,
        guidance: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        return_dict: bool = True,
        **kwargs: Any,
    ) -> LingBotVideoTransformerOutput | tuple[torch.Tensor]:
        """Denoise video latents with joint video-text attention."""
        del encoder_hidden_states_image, guidance, kwargs
        if isinstance(encoder_hidden_states, list):
            if len(encoder_hidden_states) != 1:
                raise ValueError("LingBot-Video expects one text-encoder output tensor.")
            encoder_hidden_states = encoder_hidden_states[0]
        batch, channels, frames, height, width = hidden_states.shape
        patch_t, patch_h, patch_w = self.config.patch_size
        grid_t, grid_h, grid_w = frames // patch_t, height // patch_h, width // patch_w
        video_tokens = grid_t * grid_h * grid_w
        text_tokens = encoder_hidden_states.shape[1]
        device = hidden_states.device
        if encoder_attention_mask is None:
            encoder_attention_mask = torch.ones((batch, text_tokens), device=device, dtype=torch.bool)
        text_lengths = encoder_attention_mask.sum(dim=-1).long()

        patches = hidden_states.reshape(batch, channels, grid_t, patch_t, grid_h, patch_h, grid_w, patch_w)
        patches = patches.permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(batch, video_tokens,
                                                                  patch_t * patch_h * patch_w * channels)
        joint = torch.cat([self.patch_embedder(patches), self.text_embedder(encoder_hidden_states)], dim=1)

        rotary_parts: list[torch.Tensor] = []
        for index in range(batch):
            text_length = int(text_lengths[index].item())
            positions = _make_joint_position_ids(text_length, grid_t, grid_h, grid_w, device)
            rotary = self.rope(positions, maxima=(text_length + grid_t, grid_h - 1, grid_w - 1))
            if text_length < text_tokens:
                rotary = torch.cat([rotary, rotary.new_zeros(text_tokens - text_length, rotary.shape[-1])], dim=0)
            rotary_parts.append(rotary)
        rotary_emb = torch.stack(rotary_parts, dim=0)

        attention_mask = None
        moe_padding_mask = None
        if bool((text_lengths < text_tokens).any()):
            video_mask = torch.ones(batch, video_tokens, dtype=torch.bool, device=device)
            moe_padding_mask = torch.cat([video_mask, encoder_attention_mask.bool()], dim=1)
            attention_mask = moe_padding_mask[:, None, None, :]

        timestep_embedding = self.time_embedder(self.time_proj(timestep.float()))
        token_embedding = timestep_embedding.unsqueeze(1).expand(batch, joint.shape[1], -1)
        # Match the official CP order: project token modulation before
        # placing every token-aligned tensor on the same padded shard.
        temb6 = self.time_modulation(token_embedding.reshape(-1, self.hidden_size))
        original_joint_length: int | None = None
        if _sequence_parallel_world_size() > 1:
            temb6 = temb6.reshape(batch, joint.shape[1], -1)
            joint, original_joint_length = sequence_model_parallel_shard(joint, dim=1)
            rotary_emb, _ = sequence_model_parallel_shard(rotary_emb, dim=1)
            token_embedding, _ = sequence_model_parallel_shard(token_embedding, dim=1)
            temb6, _ = sequence_model_parallel_shard(temb6, dim=1)
            temb6 = temb6.reshape(-1, 6 * self.hidden_size)
            if moe_padding_mask is None:
                moe_padding_mask = torch.ones(batch, original_joint_length, dtype=torch.bool, device=device)
            moe_padding_mask, _ = sequence_model_parallel_shard(moe_padding_mask, dim=1)
        if moe_padding_mask is not None:
            moe_padding_mask = moe_padding_mask.reshape(-1)

        for block in self.blocks:
            joint = block(joint, temb6, rotary_emb, attention_mask, moe_padding_mask, original_joint_length)

        final_modulation = self.norm_out_modulation(token_embedding.reshape(-1, self.hidden_size))
        shift, scale = final_modulation.reshape(*joint.shape[:2], -1).chunk(2, dim=-1)
        projected = self.proj_out((self.norm_out(joint) * (1.0 + scale) + shift).to(self.proj_out.weight.dtype))
        if original_joint_length is not None:
            projected = sequence_model_parallel_all_gather_with_unpad(projected, original_joint_length, dim=1)
        output = projected[:, :video_tokens].reshape(batch, grid_t, grid_h, grid_w, patch_t, patch_h, patch_w, -1)
        output = output.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(batch, -1, frames, height, width)
        if not return_dict:
            return (output, )
        return LingBotVideoTransformerOutput(sample=output)


EntryClass = LingBotVideoTransformer3DModel
