# SPDX-License-Identifier: Apache-2.0
"""Deferred loading and release of heavy pipeline modules.

Peak memory becomes the largest component instead of the sum of all of them: ``LazyModule`` stands in for a component,
loads it on first use, and drops it on ``release``. The pipeline decides when to release.
"""

from __future__ import annotations

import functools
import gc
import inspect
from collections.abc import Callable
from typing import Any, TypeGuard

import torch

from fastvideo.logger import init_logger

logger = init_logger(__name__)


def _cuda_allocated_gib() -> float | None:
    return torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else None


class LazyModule:
    """A stand-in for a pipeline component that loads on first use.

    Every attribute access, call, and ``isinstance`` check forwards to the real
    component, materializing it if needed. ``release`` drops the reference and
    frees the allocator cache; a later access re-runs the loader, so releasing
    early is a latency cost, never a correctness one.
    """

    # The ``_lazy_`` prefix keeps the slots from shadowing the component's own attributes.
    __slots__ = ("_lazy_name", "_lazy_loader", "_lazy_materialize_transform", "_lazy_module", "_lazy_release_callbacks")

    def __init__(self, name: str, loader: Callable[[], Any]) -> None:
        object.__setattr__(self, "_lazy_name", name)
        object.__setattr__(self, "_lazy_loader", loader)
        object.__setattr__(self, "_lazy_materialize_transform", None)
        object.__setattr__(self, "_lazy_module", None)
        object.__setattr__(self, "_lazy_release_callbacks", [])

    @property
    def lazy_name(self) -> str:
        return object.__getattribute__(self, "_lazy_name")

    @property
    def is_materialized(self) -> bool:
        return object.__getattribute__(self, "_lazy_module") is not None

    def materialize(self) -> Any:
        """Return the real component, loading it if this is the first use."""
        module = object.__getattribute__(self, "_lazy_module")
        if module is not None:
            return module

        name = object.__getattribute__(self, "_lazy_name")
        logger.info("Loading deferred module %s", name)
        module = object.__getattribute__(self, "_lazy_loader")()
        if module is None:
            raise ValueError(f"Deferred loader for module {name} returned None")

        transform = object.__getattribute__(self, "_lazy_materialize_transform")
        if transform is not None:
            # Publish the loaded instance first: a transform may read attributes back through this proxy (the
            # constructor LoRA adapter reads ``param_names_mapping``), which would otherwise re-enter ``materialize``.
            object.__setattr__(self, "_lazy_module", module)
            try:
                module = transform(module)
                if module is None:
                    raise ValueError(f"Materialize transform for module {name} returned None")
            except BaseException:
                object.__setattr__(self, "_lazy_module", None)
                raise
        object.__setattr__(self, "_lazy_module", module)

        allocated = _cuda_allocated_gib()
        if allocated is not None:
            logger.info("Loaded deferred module %s, cuda allocated now %.2f GiB", name, allocated)
        return module

    def set_materialize_transform(self, transform: Callable[[Any], Any]) -> None:
        """Apply ``transform`` to this and every future loaded instance, after any transform already registered.

        Registering does not itself load a deferred component. A transform may return a wrapper, as ``torch.compile``
        does.
        """
        inner = object.__getattribute__(self, "_lazy_materialize_transform")
        module = object.__getattribute__(self, "_lazy_module")
        # A resident instance already ran ``inner``; only apply the new outer.
        transformed = transform(module) if module is not None else None
        if module is not None and transformed is None:
            raise ValueError(f"Materialize transform for module {self.lazy_name} returned None")

        stored = transform if inner is None else lambda loaded: transform(inner(loaded))
        object.__setattr__(self, "_lazy_materialize_transform", stored)
        if module is not None:
            object.__setattr__(self, "_lazy_module", transformed)

    def add_release_callback(self, callback: Callable[[], None]) -> None:
        """Run ``callback`` each time the real component is dropped."""
        object.__getattribute__(self, "_lazy_release_callbacks").append(callback)

    def release(self) -> bool:
        """Drop the real component. Returns True if something was released."""
        module = object.__getattribute__(self, "_lazy_module")
        if module is None:
            return False

        name = object.__getattribute__(self, "_lazy_name")
        before = _cuda_allocated_gib()
        object.__setattr__(self, "_lazy_module", None)
        del module
        for callback in list(object.__getattribute__(self, "_lazy_release_callbacks")):
            callback()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        after = _cuda_allocated_gib()
        if before is not None and after is not None:
            logger.info("Released deferred module %s, cuda allocated %.2f -> %.2f GiB, freed %.2f GiB", name, before,
                        after, before - after)
        else:
            logger.info("Released deferred module %s", name)
        return True

    def __getattr__(self, item: str) -> Any:
        # __slots__ and the methods above are found by normal lookup, so
        # reaching here means the attribute belongs to the real component.
        attr = getattr(self.materialize(), item)
        if inspect.ismethod(attr) or inspect.isbuiltin(attr):
            return self._preserve_identity(attr)
        return attr

    def _preserve_identity(self, method: Any) -> Any:
        """Return the proxy, not the component, from self-returning methods.

        Callers write ``self.vae = self.vae.to(device)`` all over the stages; handing back the real component there
        would replace the proxy with a strong reference the pipeline cannot release.
        """

        @functools.wraps(method)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            result = method(*args, **kwargs)
            return self if result is object.__getattribute__(self, "_lazy_module") else result

        return wrapper

    def __setattr__(self, item: str, value: Any) -> None:
        setattr(self.materialize(), item, value)

    def __delattr__(self, item: str) -> None:
        delattr(self.materialize(), item)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.materialize()(*args, **kwargs)

    @property  # type: ignore[misc]
    def __class__(self) -> type:  # type: ignore[override]
        # Forwarding keeps `isinstance(module, FSDPModule)` and friends honest, at the cost that an isinstance
        # check materializes.
        return type(self.materialize())

    def __repr__(self) -> str:
        # Deliberately does not materialize: logging a pipeline must not trigger a multi-gigabyte load.
        return f"<LazyModule {self.lazy_name} ({'materialized' if self.is_materialized else 'deferred'})>"


def is_lazy_module(obj: Any) -> TypeGuard[LazyModule]:
    """Type test that does not materialize, unlike ``isinstance``."""
    return type(obj) is LazyModule
