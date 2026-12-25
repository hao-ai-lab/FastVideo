# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import dataclasses
import functools
import json
import types
from pathlib import Path
from collections.abc import Mapping
from typing import Any, Literal, TypeVar, Union, get_args, get_origin, get_type_hints

import yaml

from fastvideo.api.errors import ConfigValidationError
from fastvideo.api.overrides import apply_overrides, normalize_overrides
from fastvideo.api.request_metadata import (
    bind_generation_request_raw,
    bind_run_config_raw,
    bind_serve_config_raw,
)
from fastvideo.api.schema import GenerationRequest, RunConfig, ServeConfig

T = TypeVar("T")
_UNION_ORIGINS = {types.UnionType, Union}


def parse_config(config_type: type[T], raw: Mapping[str, Any] | T) -> T:
    """Parse a nested mapping into a typed inference config object."""
    if isinstance(raw, config_type):
        return raw
    if not isinstance(raw, Mapping):
        raise ConfigValidationError("", f"expected mapping for {config_type.__name__}")
    parsed = _parse_dataclass(config_type, raw, "")
    if config_type is GenerationRequest:
        return bind_generation_request_raw(parsed, raw)
    if config_type is RunConfig:
        return bind_run_config_raw(parsed, raw)
    if config_type is ServeConfig:
        return bind_serve_config_raw(parsed, raw)
    return parsed


def config_to_dict(config: Any) -> Any:
    """Serialize a typed config object into plain Python containers."""
    if dataclasses.is_dataclass(config) and not isinstance(config, type):
        return {field.name: config_to_dict(getattr(config, field.name)) for field in dataclasses.fields(config)}
    if isinstance(config, list):
        return [config_to_dict(item) for item in config]
    if isinstance(config, dict):
        return {key: config_to_dict(value) for key, value in config.items()}
    return config


def load_config(
    config_type: type[T],
    path: str | Path,
    overrides: list[str] | Mapping[str, Any] | None = None,
) -> T:
    """Load a typed config object from YAML or JSON."""
    raw = load_raw_config(path)
    normalized_overrides = normalize_overrides(overrides)
    if normalized_overrides:
        raw = apply_overrides(raw, normalized_overrides)
    return parse_config(config_type, raw)


def load_run_config(
    path: str | Path,
    overrides: list[str] | Mapping[str, Any] | None = None,
) -> RunConfig:
    return load_config(RunConfig, path, overrides)


def load_serve_config(
    path: str | Path,
    overrides: list[str] | Mapping[str, Any] | None = None,
) -> ServeConfig:
    return load_config(ServeConfig, path, overrides)


def load_raw_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open(encoding="utf-8") as handle:
        suffix = config_path.suffix.lower()
        if suffix in {".yaml", ".yml"}:
            raw = yaml.safe_load(handle)
        elif suffix == ".json":
            raw = json.load(handle)
        else:
            raise ValueError(f"Unsupported config file format: {config_path}")

    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ConfigValidationError("", f"{config_path} must contain a top-level mapping")
    return dict(raw)


def _parse_dataclass(config_type: type[T], raw: Mapping[str, Any], path: str) -> T:
    if not isinstance(raw, Mapping):
        raise ConfigValidationError(path, f"expected mapping for {config_type.__name__}")

    type_hints, fields_by_name = _get_dataclass_spec(config_type)  # type: ignore[arg-type]
    for key in raw:
        if not isinstance(key, str):
            raise ConfigValidationError(path, "expected mapping keys to be strings")
        if key not in fields_by_name:
            raise ConfigValidationError(_join_path(path, key), "unknown field")

    values: dict[str, Any] = {}
    for name, field in fields_by_name.items():
        if name in raw:
            values[name] = _parse_value(type_hints[name], raw[name], _join_path(path, name))
        elif field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING:
            raise ConfigValidationError(_join_path(path, name), "missing required field")
    return config_type(**values)


def _parse_value(annotation: Any, value: Any, path: str) -> Any:
    if annotation is Any:
        return value

    origin, args = get_origin(annotation), get_args(annotation)
    if origin in _UNION_ORIGINS:
        return _parse_union(args, value, path)
    if origin is Literal:
        if value not in args:
            raise ConfigValidationError(path, f"expected one of {sorted(args)!r}")
        return value
    if origin is list:
        if not isinstance(value, list):
            raise ConfigValidationError(path, "expected list")
        item_type = args[0] if args else Any
        return [_parse_value(item_type, item, f"{path}[{index}]") for index, item in enumerate(value)]
    if origin is dict:
        return _parse_dict(args, value, path)
    if origin is tuple:
        return _parse_tuple(args, value, path)
    if isinstance(annotation, type) and dataclasses.is_dataclass(annotation):
        return _parse_dataclass(annotation, value, path)

    if annotation is bool:
        valid = type(value) is bool
    elif annotation in (int, float):
        valid = isinstance(value, int | annotation) and not isinstance(value, bool)
    else:
        valid = not isinstance(annotation, type) or isinstance(value, annotation)
    if not valid:
        raise ConfigValidationError(path, f"expected {annotation.__name__}")
    return float(value) if annotation is float else value


def _parse_union(args: tuple[Any, ...], value: Any, path: str) -> Any:
    candidates = [candidate for candidate in args if candidate is not type(None)]
    if value is None and len(candidates) != len(args):
        return None
    if len(candidates) == 1:
        return _parse_value(candidates[0], value, path)

    errors: list[str] = []
    for candidate in candidates:
        try:
            return _parse_value(candidate, value, path)
        except ConfigValidationError as exc:
            errors.append(exc.message)
    raise ConfigValidationError(path, errors[0])


def _parse_dict(args: tuple[Any, ...], value: Any, path: str) -> dict[Any, Any]:
    if not isinstance(value, Mapping):
        raise ConfigValidationError(path, "expected mapping")

    key_type, value_type = (args + (Any, Any))[:2]
    parsed: dict[Any, Any] = {}
    for key, item in value.items():
        if key_type is str and not isinstance(key, str):
            raise ConfigValidationError(path, "expected string dictionary keys")
        if key_type is int and (not isinstance(key, int) or isinstance(key, bool)):
            raise ConfigValidationError(path, "expected integer dictionary keys")
        parsed[key] = _parse_value(value_type, item, _join_path(path, str(key)))
    return parsed


def _parse_tuple(args: tuple[Any, ...], value: Any, path: str) -> tuple[Any, ...]:
    if not isinstance(value, list | tuple):
        raise ConfigValidationError(path, "expected tuple")
    if len(args) == 2 and args[1] is Ellipsis:
        args = (args[0], ) * len(value)
    if len(value) != len(args):
        raise ConfigValidationError(path, f"expected tuple of length {len(args)}")
    return tuple(
        _parse_value(item_type, item, f"{path}[{index}]")
        for index, (item_type, item) in enumerate(zip(args, value, strict=True)))


@functools.cache
def _get_dataclass_spec(config_type: type[Any]) -> tuple[dict[str, Any], dict[str, dataclasses.Field[Any]]]:
    return get_type_hints(config_type), {field.name: field for field in dataclasses.fields(config_type)}


def _join_path(prefix: str, suffix: str) -> str:
    return f"{prefix}.{suffix}" if prefix else suffix


__all__ = [
    "config_to_dict",
    "load_config",
    "load_raw_config",
    "load_run_config",
    "load_serve_config",
    "parse_config",
]
