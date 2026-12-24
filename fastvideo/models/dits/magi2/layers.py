# SPDX-License-Identifier: Apache-2.0
# Adapted from SandAI-org/MAGI-2-preview (Apache-2.0), revision 073c84f2,
# inference/model/magi2_preview.py.
"""Shared building blocks of the MAGI-2 Preview DiT.

Every layer here keeps the official parameter layout so the released
safetensors load without renaming. Only the pure-PyTorch code paths of the
official model are ported; its Triton RMSNorm is a speed-only alternative.
"""

from __future__ import annotations

import math
from enum import IntEnum

import torch
import torch.nn as nn
import torch.nn.functional as F


class Modality(IntEnum):
    VIDEO = 0
    AUDIO = 1
    TEXT = 2
    # Input-only marker for a per-sample time token; remapped to TEXT inside
    # the model so parameter shapes stay three-way.
    TIME = 3


NUM_MODALITIES = 3


def swiglu7(x: torch.Tensor,
            alpha: float = 1.702,
            limit: float = 7.0,
            out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """GPT-OSS clamped SwiGLU on interleaved (glu, linear) channels."""
    out_dtype = x.dtype if out_dtype is None else out_dtype
    x = x.to(torch.float32)
    x_glu, x_linear = x[..., ::2], x[..., 1::2]
    x_glu = x_glu.clamp(min=None, max=limit)
    x_linear = x_linear.clamp(min=-limit, max=limit)
    out_glu = x_glu * torch.sigmoid(alpha * x_glu)
    return (out_glu * (x_linear + 1)).to(out_dtype)


class ModalityDispatcher:
    """Sorts tokens by modality so modality-specific weights act on slices.

    The transformer keeps its hidden states permuted into
    ``[video | audio | text]`` order for the whole block stack; attention
    un-permutes q/k/v so RoPE and varlen boundaries see the packed order.
    """

    def __init__(self, modality_mapping: torch.Tensor, num_modalities: int = NUM_MODALITIES) -> None:
        self.modality_mapping = modality_mapping
        self.num_modalities = num_modalities
        self.permute_mapping = torch.argsort(modality_mapping)
        self.inv_permute_mapping = torch.argsort(self.permute_mapping)
        permuted = modality_mapping.index_select(0, self.permute_mapping)
        self.group_size = torch.bincount(permuted, minlength=num_modalities).to(torch.int32)
        self.group_size_cpu: list[int] = self.group_size.cpu().tolist()

    def dispatch(self, x: torch.Tensor) -> list[torch.Tensor]:
        return list(torch.split(x, self.group_size_cpu, dim=0))

    def undispatch(self, *groups: torch.Tensor) -> torch.Tensor:
        return torch.cat(groups, dim=0)

    def permute(self, x: torch.Tensor) -> torch.Tensor:
        return x.index_select(0, self.permute_mapping)

    def inv_permute(self, x: torch.Tensor) -> torch.Tensor:
        return x.index_select(0, self.inv_permute_mapping)


class MultiModalityRMSNorm(nn.Module):
    """RMSNorm with a ``(1 + w)`` gain, optionally one gain per modality.

    ``weight`` has shape ``[num_modality * num_patterns * dim]`` (fp32), and
    the gain is applied over the trailing ``[num_patterns, dim]`` dims, which
    lets the same class serve the per-head q/k norms.
    """

    def __init__(self,
                 dim: int,
                 eps: float = 1e-6,
                 num_modality: int = 1,
                 num_patterns: int = 1,
                 out_dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.num_modality = num_modality
        self.num_patterns = num_patterns
        self.out_dtype = out_dtype
        self.weight = nn.Parameter(torch.zeros(num_patterns * dim * num_modality, dtype=torch.float32))

    def forward(self, x: torch.Tensor, modality_dispatcher: ModalityDispatcher | None = None) -> torch.Tensor:
        out_dtype = self.out_dtype if self.out_dtype is not None else x.dtype
        t = x.float()
        t = t * torch.rsqrt(torch.mean(t**2, dim=-1, keepdim=True) + self.eps)
        if self.num_modality == 1:
            return (t * (self.weight.view(self.num_patterns, self.dim) + 1)).to(out_dtype)
        assert modality_dispatcher is not None, "multi-modality RMSNorm needs a dispatcher"
        weights = self.weight.chunk(self.num_modality, dim=-1)
        groups = modality_dispatcher.dispatch(t)
        for i in range(self.num_modality):
            groups[i] = groups[i] * (weights[i].view(self.num_patterns, self.dim) + 1)
        return modality_dispatcher.undispatch(*groups).to(out_dtype)


class ModalityGroupedLinear(nn.Module):
    """Linear layer with an independent weight per modality.

    Weight layout ``[num_experts * out_features, in_features]`` matches the
    official ``CustomGroupedLinear``. With ``num_experts == 1`` it is a plain
    bias-free linear; otherwise the input must already be modality-sorted.
    """

    def __init__(self,
                 in_features: int,
                 out_features: int,
                 num_experts: int = 1,
                 bias: bool = False,
                 dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_experts = num_experts
        self.weight = nn.Parameter(torch.empty(num_experts * out_features, in_features, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(torch.empty(num_experts * out_features, dtype=dtype))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor, modality_dispatcher: ModalityDispatcher | None = None) -> torch.Tensor:
        weight = self.weight.view(self.num_experts, self.out_features, self.in_features)
        bias = None if self.bias is None else self.bias.view(self.num_experts, self.out_features)
        if self.num_experts == 1 or modality_dispatcher is None:
            return F.linear(x, weight[0], None if bias is None else bias[0])
        outputs = []
        for idx, chunk in enumerate(modality_dispatcher.dispatch(x)):
            if chunk.shape[0] > 0:
                outputs.append(F.linear(chunk, weight[idx], None if bias is None else bias[idx]))
        if not outputs:
            return x.new_empty((0, self.out_features))
        return torch.cat(outputs, dim=0)


# ---------------------------------------------------------------------------
# Element-wise 3D RoPE
# ---------------------------------------------------------------------------


def freq_bands(num_bands: int,
               temperature: float = 10000.0,
               step: int = 2,
               device: torch.device | None = None) -> torch.Tensor:
    exp = torch.arange(0, num_bands, step, dtype=torch.int64, device=device).to(torch.float32) / num_bands
    return 1.0 / (temperature**exp)


class ElementWiseFourierEmbed(nn.Module):
    """Per-token sin/cos over ``(t, h, w)`` coordinates with size metadata.

    ``coords`` rows are ``(t, h, w, T, H, W, ref_T, ref_H, ref_W)``. The
    output is ``[L, 6 * dim // 8]``: sines for t/h/w then cosines.
    """

    def __init__(self, dim: int, temperature: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.temperature = temperature
        self.register_buffer("bands", freq_bands(dim // 8, temperature=temperature, step=1), persistent=True)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        coords_xyz = coords[:, :3]
        sizes = coords[:, 3:6]
        refs = coords[:, 6:9]
        scales = (refs - 1) / (sizes - 1)
        scales[(refs == 1) & (sizes == 1)] = 1
        centers = (sizes - 1) / 2
        centers[:, 0] = 0
        coords_xyz = coords_xyz - centers
        proj = coords_xyz.unsqueeze(-1) * scales.unsqueeze(-1) * self.bands
        return torch.cat((proj.sin(), proj.cos()), dim=1).flatten(1)


def get_coords(shape: tuple[int, int, int],
               ref_feat_shape: tuple[int, int, int],
               offset_thw: tuple[int, int, int] = (0, 0, 0),
               device: torch.device | str = "cpu",
               dtype: torch.dtype = torch.float32,
               time_positions: torch.Tensor | None = None) -> torch.Tensor:
    """Grid coordinates plus size metadata: ``[T*H*W, 9]``."""
    ori_t, ori_h, ori_w = shape
    ref_t, ref_h, ref_w = ref_feat_shape
    offset_t, offset_h, offset_w = offset_thw
    if time_positions is None:
        time_rng = torch.arange(ori_t, device=device, dtype=dtype) + offset_t
    else:
        time_rng = time_positions.to(device=device, dtype=dtype) + offset_t
    height_rng = torch.arange(ori_h, device=device, dtype=dtype) + offset_h
    width_rng = torch.arange(ori_w, device=device, dtype=dtype) + offset_w
    grid = torch.stack(torch.meshgrid(time_rng, height_rng, width_rng, indexing="ij"), dim=-1).reshape(-1, 3)
    meta = torch.tensor([ori_t, ori_h, ori_w, ref_t, ref_h, ref_w], device=device, dtype=dtype)
    return torch.cat([grid, meta.expand(grid.size(0), -1)], dim=-1)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb_torch(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Non-interleaved rotary embedding on the first ``2 * cos.shape[-1]`` dims.

    ``x``: ``[..., seqlen, nheads, headdim]``; ``cos``/``sin``:
    ``[seqlen, rotary_dim / 2]``.
    """
    ro_dim = cos.shape[-1] * 2
    assert ro_dim <= x.shape[-1]
    cos = cos.repeat(1, 2).unsqueeze(-2)
    sin = sin.repeat(1, 2).unsqueeze(-2)
    return torch.cat([x[..., :ro_dim] * cos + _rotate_half(x[..., :ro_dim]) * sin, x[..., ro_dim:]], dim=-1)


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    """Timestep sinusoid; ``position`` is diffusion time in ``[0, 1]``."""
    position = position.to(torch.float32) * 1000.0
    half = dim // 2
    freqs = torch.exp(-math.log(10000) *
                      torch.arange(start=0, end=half, dtype=torch.float32, device=position.device) / half)
    args = position[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding
