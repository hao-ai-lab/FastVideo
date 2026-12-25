# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from fastvideo.api.errors import ConfigValidationError


@dataclass(frozen=True)
class PresetStageSpec:
    name: str
    kind: str
    description: str = ""
    allowed_overrides: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class InferencePreset:
    name: str
    version: int
    model_family: str
    description: str = ""
    workload_type: str | None = None
    stage_schemas: tuple[PresetStageSpec, ...] = ()
    defaults: dict[str, Any] = field(default_factory=dict)
    stage_defaults: dict[str, dict[str, Any]] = field(default_factory=dict)


_PRESET_REGISTRY: dict[tuple[str, str, int], InferencePreset] = {}


def _registered_summary(model_family: str) -> str:
    names = sorted({p.name for (fam, _, _), p in _PRESET_REGISTRY.items() if fam == model_family})
    return ", ".join(repr(n) for n in names) if names else "(none)"


def register_preset(preset: InferencePreset) -> None:
    key = (preset.model_family, preset.name, preset.version)
    if key in _PRESET_REGISTRY:
        raise ValueError(
            f"Duplicate preset registration: model_family={key[0]!r}, "
            f"name={key[1]!r}, version={key[2]!r}"
        )
    _PRESET_REGISTRY[key] = preset


def get_preset(
    name: str,
    model_family: str,
    version: int | None = None,
) -> InferencePreset:
    if version is not None:
        hit = _PRESET_REGISTRY.get((model_family, name, version))
        if hit is not None:
            return hit
        raise ConfigValidationError(
            "pipeline.preset",
            f"unknown preset {name!r} version {version!r} for model family {model_family!r}; "
            f"registered: {_registered_summary(model_family)}",
        )
    matches = [p for (fam, pname, _), p in _PRESET_REGISTRY.items() if fam == model_family and pname == name]
    if not matches:
        raise ConfigValidationError(
            "pipeline.preset",
            f"unknown preset {name!r} for model family {model_family!r}; "
            f"registered: {_registered_summary(model_family)}",
        )
    return max(matches, key=lambda item: item.version)


def get_presets_for_family(model_family: str) -> list[InferencePreset]:
    return [p for (fam, _, _), p in _PRESET_REGISTRY.items() if fam == model_family]


def get_all_preset_names() -> list[str]:
    return sorted({p.name for p in _PRESET_REGISTRY.values()})


def validate_stage_names(preset: InferencePreset, stage_overrides: Mapping[str, Any]) -> None:
    known = {spec.name for spec in preset.stage_schemas}
    for name in stage_overrides:
        if name not in known:
            raise ConfigValidationError(
                f"stage_overrides.{name}",
                f"unknown stage for preset {preset.name!r}; valid stages: {sorted(known)}",
            )


def validate_stage_overrides(preset: InferencePreset, stage_overrides: Mapping[str, Any]) -> None:
    validate_stage_names(preset, stage_overrides)
    specs = {spec.name: spec for spec in preset.stage_schemas}
    for stage_name, overrides in stage_overrides.items():
        if not isinstance(overrides, Mapping):
            raise ConfigValidationError(f"stage_overrides.{stage_name}", "must be a mapping")
        allowed = specs[stage_name].allowed_overrides
        if not allowed:
            if overrides:
                raise ConfigValidationError(
                    f"stage_overrides.{stage_name}",
                    f"stage {stage_name!r} does not accept overrides",
                )
            continue
        for key in overrides:
            if key not in allowed:
                raise ConfigValidationError(
                    f"stage_overrides.{stage_name}.{key}",
                    f"not an allowed override for stage {stage_name!r}; allowed: {sorted(allowed)}",
                )


def validate_preset_selection(
    preset_name: str | None,
    model_family: str,
    *,
    preset_version: int | None = None,
    stage_overrides: Mapping[str, Any] | None = None,
) -> InferencePreset | None:
    if preset_name is None:
        return None
    preset = get_preset(preset_name, model_family, version=preset_version)
    if stage_overrides:
        validate_stage_overrides(preset, stage_overrides)
    return preset


__all__ = [
    "InferencePreset",
    "PresetStageSpec",
    "get_all_preset_names",
    "get_preset",
    "get_presets_for_family",
    "register_preset",
    "validate_preset_selection",
    "validate_stage_names",
    "validate_stage_overrides",
]
