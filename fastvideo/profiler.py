# SPDX-License-Identifier: Apache-2.0
"""Utilities for managing the PyTorch profiler within FastVideo.

The profiler is shared across the process; a light-weight controller gates collection
based on named *regions*, enabled via the ``FASTVIDEO_TORCH_PROFILE_REGIONS``
comma-separated list. The ``profiler_region_`` prefix is optional there::

    FASTVIDEO_TORCH_PROFILE_REGIONS=model_loading,training_train python ...

To add a region, register it in this module with :func:`register_profiler_region` and wrap
the target code in :func:`profiler_region`::

    with profiler_region("inference_denoising"):
        run_denoising_loop()
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import json
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import torch

import fastvideo.envs as envs
from fastvideo.logger import init_logger

logger = init_logger(__name__)

_GLOBAL_CONTROLLER: TorchProfilerController | None = None


@contextlib.contextmanager
def nvtx_range(name: str):
    """Emit one optional NVTX range for an external CUDA profiler.

    ``FASTVIDEO_NVTX_PROFILE=1`` enables the marker. The context manager stays
    a no-op without CUDA so call sites can remain shared with CPU tests.
    """
    if not (envs.FASTVIDEO_NVTX_PROFILE.get() and torch.cuda.is_available()):
        yield
        return

    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


@dataclass(frozen=True)
class ProfilerRegion:
    name: str
    description: str

    def __post_init__(self) -> None:
        if not self.name or self.name.strip() != self.name:
            raise ValueError(f"Profiler region name must be non-empty without surrounding whitespace: {self.name!r}")
        if not self.name.islower():
            raise ValueError(f"Profiler region name must be lower-case: {self.name!r}")


_REGISTERED_REGIONS: dict[str, ProfilerRegion] = {}


def _normalize_token(token: str) -> str:
    return token.strip().lower()


def register_profiler_region(name: str, description: str) -> None:
    """Register a profiler region so configuration can validate inputs."""
    canonical = _normalize_token(name)
    if canonical in _REGISTERED_REGIONS:
        raise ValueError(f"Profiler region {name!r} is already registered")
    _REGISTERED_REGIONS[canonical] = ProfilerRegion(name=canonical, description=description)


def resolve_profiler_region(name: str) -> ProfilerRegion | None:
    """Return the registered region for ``name``, with or without the ``profiler_region_`` prefix."""
    canonical = _normalize_token(name)
    region = _REGISTERED_REGIONS.get(canonical)
    if region is None and not canonical.startswith("profiler_region_"):
        region = _REGISTERED_REGIONS.get(f"profiler_region_{canonical}")
    return region


def list_profiler_regions() -> list[ProfilerRegion]:
    """Return all registered profiler regions sorted by canonical name."""
    return [_REGISTERED_REGIONS[name] for name in sorted(_REGISTERED_REGIONS)]


_DEFAULT_ACTIVITIES: tuple[torch.profiler.ProfilerActivity, ...] = (
    torch.profiler.ProfilerActivity.CPU,
    torch.profiler.ProfilerActivity.CUDA,
)


def get_global_controller() -> TorchProfilerController | None:
    return _GLOBAL_CONTROLLER


def set_global_controller(controller: TorchProfilerController | None) -> None:
    global _GLOBAL_CONTROLLER
    _GLOBAL_CONTROLLER = controller


for _name, _description in {
        "profiler_region_model_loading": "Module/model loading during pipeline initialization.",
        "profiler_region_inference_denoising": "The main inference denoising loop.",
        "profiler_region_training_save_checkpoint": "Training save checkpoint operations.",
        "profiler_region_training_validation": "Validation loop during training.",
        "profiler_region_training_train_one_step": "Single optimizer step including forward/backward passes.",
        "profiler_region_training_train": "High-level step orchestration in the training loop.",
        "profiler_region_distillation_teacher_forward": "Teacher model forward pass in distillation pipelines.",
        "profiler_region_distillation_student_forward": "Student model forward pass in distillation pipelines.",
        "profiler_region_distillation_loss": "Distillation loss computation and aggregation.",
        "profiler_region_distillation_update": "Parameter updates specific to distillation workflows.",
}.items():
    register_profiler_region(_name, _description)
del _name, _description


def get_or_create_profiler(trace_dir: str | None) -> TorchProfilerController:
    """Create or reuse the process-wide torch profiler controller."""
    existing = get_global_controller()
    if existing is not None:
        if trace_dir:
            logger.info("Reusing existing global torch profiler controller")
        return existing

    if not trace_dir:
        logger.info("Torch profiler disabled; returning no-op controller")
        return TorchProfilerController(None, _DEFAULT_ACTIVITIES, disabled=True)

    logger.info("Profiling enabled. Traces will be saved to: %s", trace_dir)
    options = {
        "record_shapes": envs.FASTVIDEO_TORCH_PROFILER_RECORD_SHAPES.get(),
        "profile_memory": envs.FASTVIDEO_TORCH_PROFILER_WITH_PROFILE_MEMORY.get(),
        "with_stack": envs.FASTVIDEO_TORCH_PROFILER_WITH_STACK.get(),
        "with_flops": envs.FASTVIDEO_TORCH_PROFILER_WITH_FLOPS.get(),
    }
    logger.info("Profiler config: record_shapes=%s, profile_memory=%s, with_stack=%s, with_flops=%s", *options.values())
    logger.info("FASTVIDEO_TORCH_PROFILE_REGIONS=%s", envs.FASTVIDEO_TORCH_PROFILE_REGIONS.get())

    profiler = torch.profiler.profile(
        activities=_DEFAULT_ACTIVITIES,
        **options,
        # No schedule: nothing in the codebase calls profiler.step(), so a
        # wait/warmup schedule never advances and the profiler records nothing.
        # Region toggling gates collection; the single trace exports at stop().
        on_trace_ready=torch.profiler.tensorboard_trace_handler(trace_dir, use_gzip=True),
    )
    controller = TorchProfilerController(profiler, _DEFAULT_ACTIVITIES)
    controller._trace_dir = trace_dir
    controller.start()
    # The trace only exports at stop(); inference paths have no shutdown hook
    # that calls it, so register one. stop() is idempotent.
    atexit.register(controller.stop)
    logger.info("Torch profiler started")
    return controller


@dataclass
class TorchProfilerConfig:
    """The canonical region names for which :class:`TorchProfilerController` enables collection."""

    regions: dict[str, bool]

    @classmethod
    def from_env(cls) -> TorchProfilerConfig:
        """Build a configuration from ``FASTVIDEO_TORCH_PROFILE_REGIONS``."""
        requested_regions = {
            token.strip()
            for token in envs.FASTVIDEO_TORCH_PROFILE_REGIONS.get().split(",") if token.strip()
        }
        available_names = ", ".join(region.name for region in list_profiler_regions())
        if not requested_regions:
            raise ValueError("FASTVIDEO_TORCH_PROFILE_REGIONS must list at least one region; "
                             f"available regions: {available_names}")

        regions: dict[str, bool] = {}
        for token in requested_regions:
            resolved = resolve_profiler_region(token)
            if resolved is None:
                logger.warning("Unknown profiler region '%s'; available regions: %s", token, available_names)
                continue
            regions[resolved.name] = True

        if not regions:
            raise ValueError("FASTVIDEO_TORCH_PROFILE_REGIONS did not match any known regions; "
                             f"requested={sorted(requested_regions)}, available={available_names}")
        return cls(regions=regions)

    def __str__(self) -> str:
        return f"TorchProfilerConfig(regions={self.regions})"


class TorchProfilerController:
    """Toggles torch profiler collection for named regions.

    ``profiler`` is the shared :class:`torch.profiler.profile` instance, or ``None`` if profiling is
    disabled. ``config`` defaults to :meth:`TorchProfilerConfig.from_env`.
    """

    def __init__(
        self,
        profiler: Any,
        activities: Iterable[torch.profiler.ProfilerActivity],
        config: TorchProfilerConfig | None = None,
        disabled: bool = False,
    ) -> None:
        activities = tuple(activities)
        if get_global_controller() is not None and not disabled:
            raise RuntimeError("TorchProfilerController already initialized globally. Use get_global_controller().")
        if disabled:
            self._profiler = None
            return

        self._profiler = profiler
        self._activities = activities
        self._config = config or TorchProfilerConfig.from_env()
        # torch.profiler collects from start(); reflect that so the initial
        # _set_collection(False) in start() actually toggles it off instead of
        # short-circuiting (which captured everything before the first region).
        self._collection_enabled = True
        self._active_region_depth = 0
        self._trace_dir: str | None = None
        logger.info("PROFILER: TorchProfilerController initialized with config: %s", self._config)
        set_global_controller(self)

    @property
    def is_enabled(self) -> bool:
        """Return ``True`` when the underlying profiler is collecting."""
        return self._profiler is not None and self._collection_enabled

    def is_region_enabled(self, region: str) -> bool:
        """Return ``True`` if ``region`` should be collected."""
        if self._profiler is None:
            return False
        resolved = resolve_profiler_region(region)
        return resolved is not None and self._config.regions.get(resolved.name, False)

    def _set_collection(self, enabled: bool) -> None:
        if self._profiler is None or self._collection_enabled == enabled:
            return
        event = ("fastvideo.profiler.enable_collection" if enabled else "fastvideo.profiler.disable_collection")
        with torch.profiler.record_function(event):
            self._profiler.toggle_collection_dynamic(enabled, self._activities)
        self._collection_enabled = enabled

    _warned_unregistered: set[str] = set()

    @contextlib.contextmanager
    def region(self, region: str):
        """Context manager that enables profiling for ``region`` if configured."""
        if self._profiler is None:
            yield
            return

        if resolve_profiler_region(region) is None:
            # a typo here would otherwise silently profile nothing, forever
            if region not in self._warned_unregistered:
                self._warned_unregistered.add(region)
                logger.warning("PROFILER: region %r is not registered (typo?); available: %s", region,
                               ", ".join(r.name for r in list_profiler_regions()))
            yield
            return

        if not self.is_region_enabled(region):
            yield
            return

        # NVTX range so the same region names are visible in nsys timelines
        nvtx = torch.cuda.is_available()
        if nvtx:
            torch.cuda.nvtx.range_push(f"fastvideo.region::{region}")
        self._active_region_depth += 1
        if self._active_region_depth == 1:
            logger.info("PROFILER: Setting collection to True (depth=%s) for region %s", self._active_region_depth,
                        region)
            self._set_collection(True)
        try:
            # record_function opens after collection is enabled so the region
            # marker itself lands in the trace.
            with torch.profiler.record_function(f"fastvideo.region::{region}"):
                yield
        finally:
            self._active_region_depth -= 1
            logger.info("PROFILER: Decreasing active region depth to %s", self._active_region_depth)
            if self._active_region_depth == 0:
                logger.info("PROFILER: Setting collection to False upon exiting region %s", region)
                self._set_collection(False)
            if nvtx:
                torch.cuda.nvtx.range_pop()

    def start(self) -> None:
        """Start the profiler and pause collection until a region is entered."""
        logger.info("PROFILER: Starting profiler...")
        if self._profiler is None:
            return
        self._profiler.start()
        logger.info("PROFILER: Profiler started")
        logger.info("PROFILER: Setting collection to False")
        self._set_collection(False)
        logger.info("PROFILER: Profiler started with collection disabled")

    def _write_summary(self) -> None:
        """Write a compact per-rank op summary (key_averages table and JSON) next to the multi-GB trace."""
        if self._profiler is None or not self._trace_dir:
            return
        try:
            rank = os.environ.get("RANK", "0")
            averages = self._profiler.key_averages(group_by_input_shape=True)
            stem = os.path.join(self._trace_dir, f"summary_rank{rank}")
            with open(f"{stem}.txt", "w") as fh:
                fh.write(averages.table(sort_by="self_device_time_total", row_limit=60))
            rows = [{
                "name": e.key,
                "shapes": str(e.input_shapes),
                "self_device_us": e.self_device_time_total,
                "device_us": e.device_time_total,
                "count": e.count,
            } for e in averages]
            with open(f"{stem}.json", "w") as fh:
                json.dump(rows, fh)
            if rank == "0":
                logger.info("PROFILER: summary written to %s.txt", stem)
        except Exception:  # noqa: BLE001 -- summaries must never break shutdown
            logger.exception("PROFILER: summary generation failed")

    def stop(self) -> None:
        """Stop the profiler, write the summary and clear state."""
        if self._profiler is None:
            return
        logger.info("PROFILER: Stopping profiler...")
        self._profiler.stop()
        self._write_summary()
        self._profiler = None  # makes stop() idempotent (atexit may re-enter)
        logger.info("PROFILER: Profiler stopped")
        self._active_region_depth = 0
        set_global_controller(None)

    @property
    def has_profiler(self) -> bool:
        return self._profiler is not None

    @property
    def activities(self) -> tuple[torch.profiler.ProfilerActivity, ...]:
        return tuple(self._activities)


@contextlib.contextmanager
def profiler_region(region: str):
    """Module-level region context manager bound to the global controller.

    A no-op when no profiler is configured.
    """
    controller = get_global_controller()
    if controller is None:
        yield
        return
    with controller.region(region):
        yield


def profile_region(region: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Wrap a bound method so it runs inside a profiler region if available."""

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:

        @functools.wraps(fn)
        def wrapped(self, *args, **kwargs):
            controller = getattr(self, "profiler_controller", None)
            if controller is None or not controller.has_profiler:
                return fn(self, *args, **kwargs)
            with controller.region(region):
                return fn(self, *args, **kwargs)

        return wrapped

    return decorator
