# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib
import inspect
import warnings
from typing import Any


def resolve_target(target: str) -> type:
    if not isinstance(target, str) or not target.strip():
        raise ValueError(f"_target_ must be a non-empty dotted path string, got {target!r}")
    dotted = target.strip()
    mod_path, sep, attr = dotted.rpartition(".")
    if not sep or not mod_path or not attr:
        raise ValueError(f"_target_ must contain at least one dot (module.ClassName), got {dotted!r}")
    try:
        mod = importlib.import_module(mod_path)
    except ModuleNotFoundError as err:
        raise ImportError(f"Cannot import module {mod_path!r} (from _target_={dotted!r})") from err
    if not hasattr(mod, attr):
        raise ImportError(f"Module {mod_path!r} has no attribute {attr!r} (from _target_={dotted!r})")
    return getattr(mod, attr)


def instantiate(cfg: dict[str, Any], **extra: Any) -> Any:
    if not isinstance(cfg, dict):
        raise TypeError(f"instantiate() expects a dict with '_target_', got {type(cfg).__name__}")
    if cfg.get("_target_") is None:
        raise KeyError("Config dict is missing '_target_' key")

    target_spec = str(cfg["_target_"])
    cls = resolve_target(target_spec)
    init_kwargs = {k: v for k, v in cfg.items() if k != "_target_"}
    init_kwargs.update(extra)

    params = inspect.signature(cls.__init__).parameters
    accepts_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    if not accepts_kwargs:
        allowed = {
            name
            for name, p in params.items()
            if name != "self"
            and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        dropped = sorted(k for k in init_kwargs if k not in allowed)
        if dropped:
            warnings.warn(
                f"instantiate({target_spec}): dropping unrecognized kwargs {dropped}",
                stacklevel=2,
            )
            for k in dropped:
                init_kwargs.pop(k)

    return cls(**init_kwargs)
