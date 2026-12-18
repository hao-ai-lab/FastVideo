# SPDX-License-Identifier: Apache-2.0
# Adapted from NVlabs/AnyFlow (Copyright 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0).
"""AnyFlow 2.0 continuous-horizon curvature output head for Wan models.

Reference: ``Anyflow2CurvatureHead`` in NVlabs/AnyFlow (AnyFlow 2.0, Dec 2026).
Replaces ``WanTransformer3DModel.proj_out`` with ``num_horizon_basis`` (e.g. 128)
global raw-time triangular bases analytically averaged over model-time intervals
``[t, r]``, enabling any-step flow-map sampling without an ``r_embedder`` inside
the DiT blocks.

Note: Analytical basis integration runs in float64 on CPU/CUDA (MPS is not
supported for float64 basis integration).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class AnyFlow2CurvatureHead(nn.Module):
    """Global raw-time triangular bases averaged over model-time intervals ``[t, r]``."""

    def __init__(
        self,
        base_proj: nn.Linear,
        num_horizon_basis: int,
        shift: float = 10.0,
        num_train_timesteps: int = 1000,
    ) -> None:
        super().__init__()
        if num_horizon_basis <= 0:
            raise ValueError(
                f"num_horizon_basis must be positive, got {num_horizon_basis}."
            )
        if shift <= 0:
            raise ValueError(f"AnyFlow2 basis shift must be positive, got {shift}.")
        self.shift = float(shift)
        self.num_train_timesteps = int(num_train_timesteps)
        self.in_features = base_proj.in_features
        self.out_features = base_proj.out_features
        self.num_horizon_basis = int(num_horizon_basis)

        self.basis_proj = nn.Linear(
            base_proj.in_features,
            base_proj.out_features * self.num_horizon_basis,
            bias=base_proj.bias is not None,
            dtype=base_proj.weight.dtype,
            device=base_proj.weight.device,
        )
        with torch.no_grad():
            if not base_proj.weight.is_meta:
                self.basis_proj.weight.copy_(
                    base_proj.weight.detach().repeat(self.num_horizon_basis, 1)
                )
            if base_proj.bias is not None and not base_proj.bias.is_meta:
                self.basis_proj.bias.copy_(
                    base_proj.bias.detach().repeat(self.num_horizon_basis)
                )

    def expand_base_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str = "",
        reverse_param_names_mapping: dict | None = None,
        skip_param_names: set[str] | None = None,
    ) -> None:
        """In-place adapt base Wan ``proj_out.{weight,bias}`` keys to ``basis_proj.*``.

        Native ``basis_proj.{weight,bias}`` tensors always take precedence when both
        forms are present; redundant base keys are popped so strict loading succeeds.
        Weight and bias are handled independently.
        """
        specs = (
            (prefix + "weight", prefix + "basis_proj.weight", (self.num_horizon_basis, 1), True),
            (prefix + "bias", prefix + "basis_proj.bias", (self.num_horizon_basis,), self.basis_proj.bias is not None),
        )
        for base_key, basis_key, repeat_dims, enabled in specs:
            if not enabled or base_key not in state_dict:
                continue
            base_tensor = state_dict.pop(base_key)
            base_reverse = (
                reverse_param_names_mapping.pop(base_key, None)
                if reverse_param_names_mapping is not None
                else None
            )
            if basis_key in state_dict:
                continue
            if skip_param_names and basis_key in skip_param_names:
                continue
            state_dict[basis_key] = base_tensor.detach().repeat(*repeat_dims)
            if reverse_param_names_mapping is not None and base_reverse is not None:
                # Expanded weights must export under their native basis_proj.* key;
                # keeping the base proj_out.* reverse entry would save expanded
                # shapes as base keys and double-expand on subsequent reload.
                reverse_param_names_mapping[basis_key] = (basis_key, None, None)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Allow loading both native ``basis_proj.*`` and base Wan ``proj_out.{weight,bias}``."""
        self.expand_base_state_dict(state_dict, prefix=prefix)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        for key in (prefix + "weight", prefix + "bias"):
            if key in unexpected_keys:
                unexpected_keys.remove(key)

    def _horizon_weights(self, value: torch.Tensor) -> torch.Tensor:
        value = value.float()
        if self.num_horizon_basis == 1:
            return torch.ones(*value.shape, 1, device=value.device, dtype=value.dtype)
        centers = torch.linspace(
            0.0, 1.0, self.num_horizon_basis, device=value.device, dtype=value.dtype
        )
        return (
            1.0 - (value.unsqueeze(-1) - centers).abs() * (self.num_horizon_basis - 1)
        ).clamp_min(0.0)

    def _raw_time(self, model_time: torch.Tensor) -> torch.Tensor:
        # Wan model time is sigma(raw_time) * num_train_timesteps.
        sigma = model_time.double() / self.num_train_timesteps
        return sigma / (self.shift - (self.shift - 1.0) * sigma)

    def _coefficients(
        self,
        query_timesteps: torch.Tensor,
        query_r_timesteps: torch.Tensor,
    ) -> torch.Tensor:
        qa, qb = torch.broadcast_tensors(
            self._raw_time(query_timesteps), self._raw_time(query_r_timesteps)
        )
        start, end = 1.0 - qa, 1.0 - qb
        eps = 1e-5
        in_range = (
            (start >= -eps)
            & (start <= 1.0 + eps)
            & (end >= -eps)
            & (end <= 1.0 + eps)
            & (start <= end + eps)
        )
        if not torch.all(in_range):
            raise ValueError(
                "Query intervals must follow descending raw time within [0, 1]."
            )
        start, end = start.clamp(0.0, 1.0), end.clamp(0.0, 1.0)
        point_coeffs = self._horizon_weights(start)
        if self.num_horizon_basis == 1:
            return point_coeffs

        spacing = 1.0 / (self.num_horizon_basis - 1)
        centers = torch.linspace(
            0.0, 1.0, self.num_horizon_basis, device=start.device, dtype=start.dtype
        )
        k = self.shift - 1.0

        def integrate_segment(left, right, slope, value_at_left):
            length = (right - left).clamp_min(0.0)
            z_left = 1.0 + k * (1.0 - left)
            z_right = z_left - k * length
            mass = self.shift * length / (z_left * z_right)
            beta = k * length / z_left
            # Exact weighted mean position within this segment; Taylor series
            # avoids catastrophic cancellation near beta=0 (including shift=1).
            small = beta.abs() < 1e-3
            safe_beta = torch.where(small, torch.full_like(beta, 0.5), beta)
            fraction = (
                safe_beta + (1.0 - safe_beta) * torch.log1p(-safe_beta)
            ) / safe_beta.square()
            fraction = torch.where(
                small,
                0.5 + beta / 6.0 + beta.square() / 12.0 + beta.pow(3) / 20.0,
                fraction,
            )
            return mass * (value_at_left + slope * length * fraction)

        # Integrate each linear half of each triangular basis against the sigma measure.
        left = torch.maximum(start[..., None], centers - spacing)
        right = torch.minimum(end[..., None], centers)
        rising = integrate_segment(
            left, right, 1.0 / spacing, 1.0 + (left - centers) / spacing
        )
        left = torch.maximum(start[..., None], centers)
        right = torch.minimum(end[..., None], centers + spacing)
        falling = integrate_segment(
            left, right, -1.0 / spacing, 1.0 - (left - centers) / spacing
        )

        interval = end - start
        z_start = 1.0 + k * (1.0 - start)
        z_end = 1.0 + k * (1.0 - end)
        delta = self.shift * interval / (z_start * z_end)
        safe_delta = torch.where(delta == 0, torch.ones_like(delta), delta)
        avg_coeffs = (rising + falling) / safe_delta[..., None]
        return torch.where(
            (interval < 1e-6)[..., None], point_coeffs.double(), avg_coeffs
        ).float()

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor | None = None,
        r_timestep: torch.Tensor | None = None,
        query_timesteps: torch.Tensor | None = None,
        query_r_timesteps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if timestep is None or r_timestep is None:
            raise ValueError(
                "AnyFlow2CurvatureHead requires both timestep and r_timestep."
            )

        # Normalize 1-D [B] timesteps (FastVideo inference default) to [B, 1]
        if timestep.ndim == 1:
            timestep = timestep[:, None]
        if r_timestep.ndim == 1:
            r_timestep = r_timestep[:, None]
        if timestep.ndim != 2 or r_timestep.ndim != 2:
            raise ValueError(
                f"Expected 1-D or 2-D timestep/r_timestep, got {timestep.ndim}-D and {r_timestep.ndim}-D."
            )

        if (query_timesteps is None) != (query_r_timesteps is None):
            raise ValueError(
                "query_timesteps and query_r_timesteps must either both be provided or both be None."
            )

        has_explicit_query = query_timesteps is not None
        if not has_explicit_query:
            query_timesteps = timestep[:, :, None]
            query_r_timesteps = r_timestep[:, :, None]
        else:
            assert query_timesteps is not None and query_r_timesteps is not None
            if query_timesteps.ndim != 3 or query_r_timesteps.ndim != 3:
                raise ValueError(
                    "query_timesteps and query_r_timesteps must both be 3-D [B, F, Q]."
                )

        query_timesteps, query_r_timesteps = torch.broadcast_tensors(
            query_timesteps, query_r_timesteps
        )
        coeffs = self._coefficients(query_timesteps, query_r_timesteps)
        basis_outputs = self.basis_proj(hidden_states)
        basis_outputs = basis_outputs.reshape(
            hidden_states.shape[0],
            hidden_states.shape[1],
            self.num_horizon_basis,
            -1,
        )

        if hidden_states.shape[1] % coeffs.shape[1] != 0:
            raise ValueError(
                f"Cannot expand {coeffs.shape[1]} query coefficients to "
                f"{hidden_states.shape[1]} hidden tokens."
            )
        coeffs = coeffs.repeat_interleave(
            hidden_states.shape[1] // coeffs.shape[1], dim=1
        )
        head_outputs = torch.einsum(
            "bnkd,bnqk->bqnd", basis_outputs, coeffs.to(basis_outputs.dtype)
        ).contiguous()
        if not has_explicit_query:
            head_outputs = head_outputs[:, 0]
        return head_outputs
