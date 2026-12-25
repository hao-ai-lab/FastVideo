# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib
import inspect
import warnings
from typing import Any


def resolve_target(target: str) -> type:
    """Import and return the class (or callable) at the dotted path *target*."""
    if not isinstance(target, str) or not target.strip():
        raise ValueError(f"_target_ must be a non-empty dotted path string, got {target!r}")
    dotted = target.strip()
    mod_path, sep, attr = dotted.rpartition(".")
    if not sep:
        raise ValueError(f"_target_ must contain at least one dot (module.ClassName), got {dotted!r}")
    try:
        mod = importlib.import_module(mod_path)
    except ModuleNotFoundError as err:
        raise ImportError(f"Cannot import module {mod_path!r} (from _target_={dotted!r})") from err
    try:
        return getattr(mod, attr)
    except AttributeError as err:
        raise ImportError(f"Module {mod_path!r} has no attribute {attr!r} (from _target_={dotted!r})") from err


def instantiate(cfg: dict[str, Any], **extra: Any) -> Any:
    """Instantiate ``cfg["_target_"]`` with the remaining *cfg* keys plus *extra*.

    Keys that do not match an ``__init__`` parameter are dropped with a warning
    rather than raising: this keeps YAML configs forward-compatible when a
    class drops a parameter in a later version.
    """
    if not isinstance(cfg, dict):
        raise TypeError(f"instantiate() expects a dict with '_target_', got {type(cfg).__name__}")
    target_spec = cfg.get("_target_")
    if target_spec is None:
        raise KeyError("Config dict is missing '_target_' key")

    cls = resolve_target(str(target_spec))
    init_kwargs: dict[str, Any] = {k: v for k, v in cfg.items() if k != "_target_"}
    init_kwargs.update(extra)

    params = inspect.signature(cls.__init__).parameters  # type: ignore[misc]
    accepts_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    if not accepts_kwargs:
        allowed = {
            name
            for name, p in params.items()
            if name != "self" and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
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
