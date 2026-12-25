# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any


@dataclass
class LTX2RefinePresetOverride:
    enabled: bool | None = None
    add_noise: bool | None = None


@dataclass
class LTX2RefineStageOverride:
    num_inference_steps: int | None = None
    guidance_scale: float | None = None
    image_crf: int | None = None
    video_position_offset_sec: float | None = None


def refine_override_to_dict(override: LTX2RefinePresetOverride | LTX2RefineStageOverride) -> dict[str, Any]:
    return {name: val for name, val in asdict(override).items() if val is not None}


def refine_preset_override_fields() -> frozenset[str]:
    return frozenset(f.name for f in fields(LTX2RefinePresetOverride))


def refine_stage_override_fields() -> frozenset[str]:
    return frozenset(f.name for f in fields(LTX2RefineStageOverride))


__all__ = [
    "LTX2RefinePresetOverride",
    "LTX2RefineStageOverride",
    "refine_override_to_dict",
    "refine_preset_override_fields",
    "refine_stage_override_fields",
]
