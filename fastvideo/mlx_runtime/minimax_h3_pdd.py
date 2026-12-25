# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

PDD_GRID_MAX_T = 0.999


def validate_finite_nonzero(value: np.ndarray, name: str) -> None:
    if not bool(np.all(np.isfinite(value) & (value != 0))):
        raise ValueError(f"{name} must be finite and non-zero")


def validate_pdd_steps(value: Any, name: str = "pdd_steps") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 2:
        raise ValueError(f"{name} must be an int >= 2, got {value!r}")
    return value


def shifted_noise_amount(base: np.ndarray, shift: float, *, max_t: float = PDD_GRID_MAX_T) -> np.ndarray:
    if shift == 1.0:
        return base
    return shift * base * max_t / (base * (shift - 1.0) + max_t)


def shifted_noise_delta(
    base_start: np.ndarray,
    base_end: np.ndarray,
    shift: float,
    *,
    max_t: float = PDD_GRID_MAX_T,
) -> np.ndarray:
    # Cancellation-free form of shifted_noise_amount(base_end) - shifted_noise_amount(base_start).
    if shift == 1.0:
        return base_end - base_start
    d0 = max_t + (shift - 1.0) * base_start
    d1 = max_t + (shift - 1.0) * base_end
    return shift * (max_t**2) * (base_end - base_start) / (d0 * d1)


@dataclass(frozen=True)
class PDDModalitySchedule:
    shift: float
    max_t: float = PDD_GRID_MAX_T

    def sigma(self, base: np.ndarray) -> np.ndarray:
        return shifted_noise_amount(base, self.shift, max_t=self.max_t)

    def integration_weights(self, fine_grid: np.ndarray) -> np.ndarray:
        return shifted_noise_delta(fine_grid[:-1], fine_grid[1:], self.shift, max_t=self.max_t)


def pdd_fine_grid(pdd_steps: int, *, max_t: float = PDD_GRID_MAX_T) -> np.ndarray:
    return np.minimum(np.linspace(max_t, 0.0, pdd_steps + 1, dtype=np.float64), max_t)


@dataclass(frozen=True)
class PDDSamplingPlan:
    fine_grid: np.ndarray
    indices: np.ndarray
    node_sigmas: dict[str, np.ndarray]
    integration_weights: dict[str, np.ndarray]

    @property
    def pdd_steps(self) -> int:
        return int(self.fine_grid.size) - 1

    @property
    def num_steps(self) -> int:
        return int(self.indices.size) - 1

    @property
    def block_sizes(self) -> list[int]:
        return (self.indices[1:] - self.indices[:-1]).tolist()

    def block(self, step: int) -> tuple[int, int]:
        return int(self.indices[step]), int(self.indices[step + 1])


def build_pdd_sampling_plan(
    step_indices: Sequence[int],
    schedules: Mapping[str, PDDModalitySchedule],
) -> PDDSamplingPlan:
    max_ts = {sched.max_t for sched in schedules.values()}
    if len(max_ts) != 1:
        raise ValueError(f"Every PDD modality schedule must share max_t, got {sorted(max_ts)}")
    grid = pdd_fine_grid(int(step_indices[-1]), max_t=next(iter(max_ts)))
    idx = np.asarray(list(step_indices), dtype=np.int64)
    iw: dict[str, np.ndarray] = {}
    sigmas: dict[str, np.ndarray] = {}
    for modality, sched in schedules.items():
        w = sched.integration_weights(grid)
        validate_finite_nonzero(w, f"PDD {modality} integration weight")
        iw[modality] = w
        sigmas[modality] = sched.sigma(grid[idx])
    return PDDSamplingPlan(fine_grid=grid, indices=idx, node_sigmas=sigmas, integration_weights=iw)


def resolved_grid_size(weight: np.ndarray, bias: np.ndarray | None, output_size: int) -> int | None:
    rows = int(bias.shape[0]) if bias is not None else int(weight.shape[0])
    if output_size <= 0 or rows % output_size != 0:
        raise ValueError(f"Output projection width {rows} is not a multiple of the expected {output_size}.")
    grid = rows // output_size
    return grid if grid > 1 else None


def fuse_block_params(
    weight: Any,
    bias: Any | None,
    *,
    grid_size: int,
    start: int,
    end: int,
    weights: np.ndarray,
) -> tuple[Any, Any | None]:
    import mlx.core as mx

    span = np.asarray(weights, dtype=np.float64)[start:end]
    if span.size == 0:
        raise ValueError(f"PDD head block [{start}, {end}) is empty.")
    norm_w = mx.array((span / span.sum()).astype(np.float32))[:, None]

    def _blend(param: Any) -> Any:
        merged = (norm_w * param.reshape(grid_size, -1)[start:end].astype(mx.float32)).sum(axis=0)
        if param.ndim == 2:
            merged = merged.reshape(-1, param.shape[1])
        return merged.astype(param.dtype)

    return _blend(weight), (None if bias is None else _blend(bias))


__all__ = [
    "PDD_GRID_MAX_T",
    "PDDModalitySchedule",
    "PDDSamplingPlan",
    "build_pdd_sampling_plan",
    "fuse_block_params",
    "pdd_fine_grid",
    "resolved_grid_size",
    "shifted_noise_amount",
    "shifted_noise_delta",
    "validate_finite_nonzero",
    "validate_pdd_steps",
]
