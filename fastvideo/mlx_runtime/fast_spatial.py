# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from fastvideo.logger import init_logger
from fastvideo.mlx_runtime.frame_upsample import (
    DEFAULT_PIXEL_UPSAMPLE_MODE,
    PIXEL_UPSAMPLE_MODES,
    upsample_frames,
)
from fastvideo.mlx_runtime.refine import RefinePlan, plan_refine_resolutions

logger = init_logger(__name__)

DEFAULT_FAST_SPATIAL_SHARPEN = 0.4


@dataclass(frozen=True)
class FastSpatialPlan:
    plan: RefinePlan
    upsample_mode: str
    sharpen: float = DEFAULT_FAST_SPATIAL_SHARPEN

    @property
    def enabled(self) -> bool:
        return self.plan.spatial_scale > 1

    @property
    def scale(self) -> int:
        return self.plan.spatial_scale

    @property
    def target_height(self) -> int:
        return self.plan.target_height

    @property
    def target_width(self) -> int:
        return self.plan.target_width

    @property
    def stage1_height(self) -> int:
        return self.plan.stage1_height

    @property
    def stage1_width(self) -> int:
        return self.plan.stage1_width


def plan_fast_spatial(
    *,
    height: int,
    width: int,
    num_frames: int,
    spatial_scale: int = 2,
    vae_spatial_compression: int = 8,
    vae_temporal_compression: int = 4,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    upsample_mode: str = DEFAULT_PIXEL_UPSAMPLE_MODE,
    sharpen: float = DEFAULT_FAST_SPATIAL_SHARPEN,
    enabled: bool = True,
) -> FastSpatialPlan:
    if upsample_mode not in PIXEL_UPSAMPLE_MODES:
        raise ValueError(
            f"Unsupported upsample mode: {upsample_mode!r} (expected one of {', '.join(PIXEL_UPSAMPLE_MODES)})"
        )
    if sharpen < 0.0:
        raise ValueError(f"sharpen must be >= 0, got {sharpen}")
    refine_plan = plan_refine_resolutions(
        height=height,
        width=width,
        num_frames=num_frames,
        spatial_scale=spatial_scale,
        vae_spatial_compression=vae_spatial_compression,
        vae_temporal_compression=vae_temporal_compression,
        patch_size=patch_size,
        enabled=enabled,
        mode_label="fast-spatial",
    )
    if refine_plan.spatial_scale > 1:
        logger.info(
            "[MLX fast-spatial] denoise+decode %dx%d -> upsample %dx to %dx%d (%s, sharpen=%.2f)",
            refine_plan.stage1_width,
            refine_plan.stage1_height,
            refine_plan.spatial_scale,
            refine_plan.target_width,
            refine_plan.target_height,
            upsample_mode,
            sharpen,
        )
    return FastSpatialPlan(plan=refine_plan, upsample_mode=upsample_mode, sharpen=sharpen)


def apply_fast_spatial_upsample(
    frames: Iterable[np.ndarray],
    spatial: FastSpatialPlan,
) -> list[np.ndarray]:
    if not spatial.enabled:
        return list(frames)
    return upsample_frames(
        frames,
        width=spatial.target_width,
        height=spatial.target_height,
        mode=spatial.upsample_mode,
        sharpen=spatial.sharpen,
    )


def resolve_spatial_mode(
    *,
    refine: bool,
    fast_spatial: bool,
) -> str:
    if refine:
        return "refine"
    return "fast_spatial" if fast_spatial else "off"


__all__ = [
    "DEFAULT_FAST_SPATIAL_SHARPEN",
    "FastSpatialPlan",
    "apply_fast_spatial_upsample",
    "plan_fast_spatial",
    "resolve_spatial_mode",
]
