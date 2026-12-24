# SPDX-License-Identifier: Apache-2.0
# Adapted from SandAI-org/MAGI-2-preview (Apache-2.0), revision 073c84f2,
# inference/model/magi2_preview.py (``MHCHandler`` torch path).
"""Manifold-constrained hyper-connections (mHC) for MAGI-2.

The residual stream holds ``n`` parallel copies of the hidden state
(``[T, n, C]``). Before each sublayer the copies are mixed down to one input
with ``h_pre``; afterwards the sublayer output is broadcast back with
``h_post`` and the copies are re-mixed with a doubly-stochastic ``h_res``
(Sinkhorn-normalized). All mixing coefficients are predicted per token.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch


def _sigmoid_affine(x: torch.Tensor, alpha: torch.Tensor, bias: torch.Tensor, matmul_scale: float,
                    sigmoid_scale: float, out_dtype: torch.dtype) -> torch.Tensor:
    return (sigmoid_scale * torch.sigmoid(alpha * matmul_scale * x + bias.unsqueeze(0))).to(out_dtype)


def _sinkhorn_knopp(h: torch.Tensor, num_iters: int, eps: float) -> torch.Tensor:
    m = torch.exp(h - h.amax(dim=(-2, -1), keepdim=True))
    for _ in range(num_iters):
        m = m / (m.sum(dim=-2, keepdim=True) + eps)
        m = m / (m.sum(dim=-1, keepdim=True) + eps)
    return m


def _sinkhorn_knopp_affine(x: torch.Tensor, alpha: torch.Tensor, bias: torch.Tensor, matmul_scale: float,
                           num_iters: int, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    h = alpha * matmul_scale * x.to(torch.float32) + bias.unsqueeze(0).to(torch.float32)
    return _sinkhorn_knopp(h, num_iters, eps).to(out_dtype)


MHCTensorTuple = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class MHCHandler:
    """Stateless helper; the learnable mHC tensors live on the layer."""

    def __init__(self, n_stream: int, hidden_size: int, num_sk_iters: int = 20, sk_eps: float = 1e-12) -> None:
        self.n = n_stream
        self.hidden_size = hidden_size
        self.num_sk_iters = num_sk_iters
        self.sk_eps = sk_eps
        self.dtype = torch.float32
        self.matmul_scale = 1.0 / math.sqrt(float(n_stream * hidden_size))

    def flatten_mstream(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), -1)

    def apply_norm_and_compute_h_(self, x: torch.Tensor, norm_fn: Callable[[torch.Tensor], torch.Tensor],
                                  phi_fused: torch.Tensor) -> MHCTensorTuple:
        h_fused = torch.matmul(norm_fn(x).to(self.dtype), phi_fused)
        h_pre, h_post, h_res = torch.split(h_fused, [self.n, self.n, self.n * self.n], dim=-1)
        return h_pre, h_post, h_res.view(-1, self.n, self.n)

    def compute_and_apply_hpre(self, x: torch.Tensor, abh_pre: MHCTensorTuple, out_dtype: torch.dtype) -> torch.Tensor:
        alpha, bias, h_pre_ = abh_pre
        h_pre = _sigmoid_affine(h_pre_, alpha, bias, self.matmul_scale, sigmoid_scale=1.0, out_dtype=out_dtype)
        return torch.einsum("tn,tnc->tc", h_pre, x)

    def compute_hpost_and_hres(self, abh_post: MHCTensorTuple, abh_res: MHCTensorTuple,
                               out_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        alpha_post, bias_post, h_post_ = abh_post
        alpha_res, bias_res, h_res_ = abh_res
        h_post = _sigmoid_affine(h_post_,
                                 alpha_post,
                                 bias_post,
                                 self.matmul_scale,
                                 sigmoid_scale=2.0,
                                 out_dtype=out_dtype)
        h_res = _sinkhorn_knopp_affine(h_res_, alpha_res, bias_res, self.matmul_scale, self.num_sk_iters,
                                       self.sk_eps, out_dtype)
        return h_post, h_res

    @staticmethod
    def apply_hpost_and_hres(res: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor,
                             h_res: torch.Tensor) -> torch.Tensor:
        out_mstream = torch.einsum("tn,tc->tnc", h_post, out)
        mixed_res = torch.einsum("tij,tjc->tic", h_res, res)
        return mixed_res + out_mstream
