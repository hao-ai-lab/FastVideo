# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import contextlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from fastvideo.layers.linear import ReplicatedLinear, UnquantizedLinearMethod
from fastvideo.layers.quantization.base_config import QuantizationConfig
from fastvideo.logger import init_logger

logger = init_logger(__name__)

# "patch_major": (patch, grid, C); "channel_major": (grid, C, patch).
CHANNEL_LAYOUTS = ("patch_major", "channel_major")
PDD_GRID_MAX_T = 0.999


def _check_int_min(value: Any, minimum: int, name: str, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be {label}, got {value!r}")
    return value


def _check_shift(shift: float, max_t: float | None = None) -> None:
    if shift <= 0:
        raise ValueError(f"shift must be positive, got {shift}")
    if max_t is not None and not 0.0 < max_t <= 1.0:
        raise ValueError(f"max_t must satisfy 0 < max_t <= 1, got {max_t}")


def validate_finite_nonzero(value: torch.Tensor, name: str) -> None:
    if not bool(torch.all(torch.isfinite(value) & (value != 0))):
        raise ValueError(f"{name} must be finite and non-zero")


def validate_positive_int(value: Any, name: str) -> int:
    return _check_int_min(value, 1, name, "a positive int")


def validate_pdd_steps(value: Any, name: str = "pdd_steps") -> int:
    return _check_int_min(value, 2, name, "an int >= 2")


def shifted_noise_amount(base: torch.Tensor, shift: float, *, max_t: float = PDD_GRID_MAX_T) -> torch.Tensor:
    _check_shift(shift, max_t)
    return base if shift == 1.0 else (shift * max_t) * base / (base * (shift - 1.0) + max_t)


def shifted_noise_delta(base_start: torch.Tensor,
                        base_end: torch.Tensor,
                        shift: float,
                        *,
                        max_t: float = PDD_GRID_MAX_T) -> torch.Tensor:
    _check_shift(shift)
    if shift == 1.0:
        return base_end - base_start
    s1 = shift - 1.0
    return shift * (max_t**2) * (base_end - base_start) / ((max_t + s1 * base_start) * (max_t + s1 * base_end))


def unshifted_noise_amount(sigma: torch.Tensor, shift: float, *, max_t: float = PDD_GRID_MAX_T) -> torch.Tensor:
    return shifted_noise_amount(sigma, 1.0 / shift, max_t=max_t)


@dataclass(frozen=True)
class PDDModalitySchedule:
    shift: float
    max_t: float = PDD_GRID_MAX_T

    def __post_init__(self) -> None:
        _check_shift(self.shift, self.max_t)

    def sigma(self, base: torch.Tensor) -> torch.Tensor:
        return shifted_noise_amount(base, self.shift, max_t=self.max_t)

    def sigma_delta(self, base_start: torch.Tensor, base_end: torch.Tensor) -> torch.Tensor:
        return shifted_noise_delta(base_start, base_end, self.shift, max_t=self.max_t)

    def unwarp(self, sigma: torch.Tensor) -> torch.Tensor:
        return unshifted_noise_amount(sigma, self.shift, max_t=self.max_t)

    def integration_weights(self, fine_grid: torch.Tensor) -> torch.Tensor:
        return self.sigma_delta(fine_grid[:-1], fine_grid[1:])


def pdd_fine_grid(pdd_steps: int,
                  *,
                  max_t: float = PDD_GRID_MAX_T,
                  device: torch.device | str | None = None) -> torch.Tensor:
    steps = validate_pdd_steps(pdd_steps)
    return torch.linspace(max_t, 0.0, steps + 1, dtype=torch.float64, device=device).clamp(max=max_t)


def validate_grid_indices(selected: Any,
                          source_steps: int,
                          target_steps: int,
                          *,
                          device: torch.device | str | None = None) -> torch.Tensor:
    if isinstance(selected, str | bytes):
        raise TypeError("PDD grid indices must be a one-dimensional sequence of integers")
    idx = torch.as_tensor(selected if torch.is_tensor(selected) else list(selected), device=device)
    if idx.dtype == torch.bool or idx.is_floating_point() or idx.is_complex():
        raise TypeError(f"PDD grid indices must have an integer dtype, got {idx.dtype}")
    idx = idx.to(dtype=torch.long)
    if idx.shape != (target_steps + 1, ):
        raise ValueError(
            f"PDD grid indices for {target_steps} target steps must have shape ({target_steps + 1},), got {tuple(idx.shape)}"
        )
    if int(idx[0]) != 0 or int(idx[-1]) != source_steps:
        raise ValueError(f"PDD grid indices must start at 0 and end at {source_steps}, got {idx.tolist()}")
    if not bool((idx[:-1] < idx[1:]).all()):
        raise ValueError(f"PDD grid indices must be strictly increasing, got {idx.tolist()}")
    return idx


def pdd_student_step_indices(source_steps: int,
                             target_steps: int,
                             *,
                             configured_indices: Mapping[int, Sequence[int]] | None = None,
                             device: torch.device | str | None = None) -> torch.Tensor:
    src = validate_positive_int(source_steps, "source_steps")
    tgt = validate_positive_int(target_steps, "target_steps")
    if tgt > src:
        raise ValueError(f"Cannot select {tgt} steps from a {src}-step PDD grid")
    explicit = None if configured_indices is None else configured_indices.get(tgt)
    if explicit is not None:
        return validate_grid_indices(explicit, src, tgt, device=device)
    return torch.arange(tgt + 1, device=device, dtype=torch.long) * src // tgt


@dataclass(frozen=True)
class PDDSamplingPlan:
    fine_grid: torch.Tensor
    indices: torch.Tensor
    node_sigmas: dict[str, torch.Tensor]
    integration_weights: dict[str, torch.Tensor]

    @property
    def pdd_steps(self) -> int:
        return int(self.fine_grid.numel()) - 1

    @property
    def num_steps(self) -> int:
        return int(self.indices.numel()) - 1

    @property
    def block_sizes(self) -> list[int]:
        return (self.indices[1:] - self.indices[:-1]).tolist()

    def block(self, step: int) -> tuple[int, int]:
        if not 0 <= step < self.num_steps:
            raise ValueError(f"step must be in [0, {self.num_steps - 1}], got {step}")
        return int(self.indices[step]), int(self.indices[step + 1])


def build_pdd_sampling_plan(step_indices: Sequence[int],
                            schedules: Mapping[str, PDDModalitySchedule],
                            *,
                            device: torch.device | str | None = None) -> PDDSamplingPlan:
    max_ts = {sched.max_t for sched in schedules.values()}
    if len(max_ts) != 1:
        raise ValueError(f"Every PDD modality schedule must share max_t, got {sorted(max_ts)}")
    grid = pdd_fine_grid(int(step_indices[-1]), max_t=next(iter(max_ts)), device=device)
    nodes = torch.as_tensor(list(step_indices), dtype=torch.long, device=grid.device)
    weights, sigmas = {}, {}
    for modality, sched in schedules.items():
        w = sched.integration_weights(grid)
        validate_finite_nonzero(w, f"PDD {modality} integration weight")
        weights[modality] = w
        sigmas[modality] = sched.sigma(grid[nodes])
    return PDDSamplingPlan(fine_grid=grid, indices=nodes, node_sigmas=sigmas, integration_weights=weights)


class PDDReplicatedLinear(ReplicatedLinear):

    def __init__(self,
                 input_size: int,
                 output_size: int,
                 *,
                 grid_size: int,
                 channel_layout: str = "channel_major",
                 patch_size: int = 1,
                 teacher_scale: torch.Tensor | Sequence[float] | None = None,
                 bias: bool = True,
                 skip_bias_add: bool = False,
                 params_dtype: torch.dtype | None = None,
                 quant_config: QuantizationConfig | None = None,
                 prefix: str = "") -> None:
        n_heads = validate_pdd_steps(grid_size, "grid_size")
        if channel_layout not in CHANNEL_LAYOUTS:
            raise ValueError(f"channel_layout must be one of {CHANNEL_LAYOUTS}, got {channel_layout!r}")
        p_sz = validate_positive_int(patch_size, "patch_size")
        if channel_layout == "patch_major" and output_size % p_sz != 0:
            raise ValueError(f"output_size={output_size} is not divisible by patch_size={p_sz}")

        super().__init__(input_size,
                         output_size * n_heads,
                         bias=bias,
                         skip_bias_add=skip_bias_add,
                         params_dtype=params_dtype,
                         quant_config=quant_config,
                         prefix=prefix)
        if not isinstance(self.quant_method, UnquantizedLinearMethod):
            raise NotImplementedError("PDDReplicatedLinear supports only unquantized weights")

        self.head_output_size = int(output_size)
        self.grid_size = n_heads
        self.channel_layout = channel_layout
        self.patch_size = p_sz if channel_layout == "patch_major" else 1

        # Plain tuple stays meta-device-safe and excluded from state_dict.
        if teacher_scale is None:
            self._teacher_scale: tuple[float, ...] | None = None
        else:
            scale_t = torch.as_tensor(teacher_scale, device="cpu", dtype=torch.float64).detach()
            if scale_t.shape != (self.grid_size, ):
                raise ValueError(f"teacher_scale must have shape [{self.grid_size}], got {tuple(scale_t.shape)}")
            validate_finite_nonzero(scale_t, "teacher_scale")
            self._teacher_scale = tuple(scale_t.tolist())

        self._fusion_state: tuple[int, int, torch.Tensor, torch.dtype] | None = None

    def repeat_teacher_parameter(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.shape[0] != self.head_output_size:
            raise ValueError(
                f"Expected a single-head parameter with {self.head_output_size} output rows, got {tuple(tensor.shape)}")
        grouped = tensor.unflatten(0, (self.patch_size, -1)).unsqueeze(1)
        repeated = grouped.expand(-1, self.grid_size, *grouped.shape[2:])
        if self._teacher_scale is not None:
            factors = torch.tensor(self._teacher_scale, device=tensor.device, dtype=tensor.dtype)
            repeated = repeated * factors.reshape(1, self.grid_size, *((1, ) * (repeated.ndim - 2)))
        return repeated.reshape(-1, *tensor.shape[1:])

    def expand_loaded_tensor(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        rows = tensor.shape[0]
        if rows == self.output_size:
            return tensor
        if rows == self.head_output_size:
            logger.info("Repeating %s grid_size=%s times (%s)", name, self.grid_size, self.channel_layout)
            return self.repeat_teacher_parameter(tensor)
        raise ValueError(
            f"Cannot load {name!r} of shape {tuple(tensor.shape)} into a PDD head with {self.head_output_size} teacher rows x {self.grid_size} heads"
        )

    @contextlib.contextmanager
    def fuse(self, start: int, end: int, weights: torch.Tensor,
             precision_decoding: torch.dtype) -> Iterator[PDDReplicatedLinear]:
        if isinstance(start, bool) or isinstance(
                end,
                bool) or not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= self.grid_size):
            raise ValueError(
                f"PDD fusion requires 0 <= start < end <= grid_size, got start={start}, end={end}, grid_size={self.grid_size}"
            )
        if weights.ndim != 1 or weights.shape[0] != self.grid_size:
            raise ValueError(f"fusion weights must have shape [grid_size], got {tuple(weights.shape)}")
        if not weights.is_floating_point():
            raise TypeError(f"fusion weights must be floating point, got {weights.dtype}")
        prior = self._fusion_state
        self._fusion_state = (start, end, weights, precision_decoding)
        try:
            yield self
        finally:
            self._fusion_state = prior

    def _head_view(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.channel_layout == "patch_major":
            return tensor.unflatten(0, (self.patch_size, self.grid_size, -1)).movedim(1, 0).flatten(1, 2)
        return tensor.unflatten(0, (self.grid_size, -1))

    def _fused_params(self, start: int, end: int, weights: torch.Tensor,
                      precision_decoding: torch.dtype) -> tuple[torch.Tensor, torch.Tensor | None]:
        seg = weights[start:end].to(device=self.weight.device)
        total = seg.sum()
        validate_finite_nonzero(total, "PDD fusion block total weight")
        coeffs = (seg / total).to(dtype=precision_decoding)

        def _combine(param: torch.Tensor) -> torch.Tensor:
            return torch.einsum("n,n...->...", coeffs,
                                self._head_view(param)[start:end].to(dtype=precision_decoding)).to(dtype=param.dtype)

        return _combine(self.weight), (None if self.bias is None else _combine(self.bias))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:  # type: ignore[override]
        state = self._fusion_state
        if state is None:
            return super().forward(x)
        fused_w, fused_b = self._fused_params(*state)
        return F.linear(x, fused_w, None if self.skip_bias_add else fused_b), (fused_b if self.skip_bias_add else None)


@contextlib.contextmanager
def fuse_pdd_heads(linears: Mapping[str, PDDReplicatedLinear], start: int, end: int,
                   integration_weights: Mapping[str, torch.Tensor], precision_decoding: torch.dtype) -> Iterator[None]:
    missing = sorted(set(linears) - set(integration_weights))
    if missing:
        raise ValueError(f"PDD fusion needs integration weights for every head, missing {missing}")
    with contextlib.ExitStack() as stack:
        for name, linear in linears.items():
            stack.enter_context(linear.fuse(start, end, integration_weights[name], precision_decoding))
        yield


__all__ = [
    "CHANNEL_LAYOUTS",
    "PDD_GRID_MAX_T",
    "PDDModalitySchedule",
    "PDDReplicatedLinear",
    "PDDSamplingPlan",
    "build_pdd_sampling_plan",
    "fuse_pdd_heads",
    "pdd_fine_grid",
    "pdd_student_step_indices",
    "shifted_noise_amount",
    "shifted_noise_delta",
    "unshifted_noise_amount",
    "validate_finite_nonzero",
    "validate_grid_indices",
    "validate_pdd_steps",
    "validate_positive_int",
]
