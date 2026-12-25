# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from collections import Counter
from contextvars import ContextVar
from functools import partial, wraps
from typing import Any

import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper

from fastvideo.logger import init_logger

logger = init_logger(__name__)


def canonicalize_singleton_batch(x: Any) -> Any:
    if isinstance(x, torch.Tensor) and x.ndim >= 2 and x.shape[0] == 1:
        expected = (x.shape[1] * x.stride(1), *x.stride()[1:])
        if x.stride() != expected:
            return x.as_strided(x.shape, expected)
    return x


class _CheckpointPhase:
    def __init__(self, active: ContextVar, modes: dict, replay: bool) -> None:
        self.active = active
        self.modes = modes
        self.replay = replay
        self.tokens: list[Any] = []

    def __enter__(self) -> None:
        self.tokens.append(self.active.set((self.modes, self.replay)))

    def __exit__(self, *exc: Any) -> None:
        self.active.reset(self.tokens.pop())


class CheckpointCompileCache:
    def __init__(self) -> None:
        self.calls: Counter = Counter()
        self.active: ContextVar = ContextVar("h3_compile_checkpoint", default=None)
        self.originals: list[tuple[Any, str, Any, Any]] = []

    def checkpoint_contexts(self) -> tuple[_CheckpointPhase, _CheckpointPhase]:
        modes: dict[object, bool] = {}
        return _CheckpointPhase(self.active, modes, False), _CheckpointPhase(self.active, modes, True)

    def install_checkpoints(self, transformer: Any) -> None:
        for mod in transformer.modules():
            if not isinstance(mod, CheckpointWrapper):
                continue
            orig_fn = mod.checkpoint_fn
            if "context_fn" in orig_fn.keywords:
                raise ValueError("Compile cache recovery requires an unmodified checkpoint context")
            patched = partial(orig_fn, context_fn=self.checkpoint_contexts)
            self.originals.append((mod, "checkpoint_fn", orig_fn, patched))
            mod.checkpoint_fn = patched

    def wrap(self, eager: Any, compiled: Any, compile_kwargs: dict[str, Any], fqn: str) -> Any:
        replay_fn = torch.compile(eager, **{**compile_kwargs, "recompile_limit": sys.maxsize})
        token = object()

        @wraps(eager)
        def forward(*args: Any, **kwargs: Any) -> Any:
            if args:
                args = (canonicalize_singleton_batch(args[0]), *args[1:])
            elif "hidden_states" in kwargs:
                kwargs = {**kwargs, "hidden_states": canonicalize_singleton_batch(kwargs["hidden_states"])}

            state = self.active.get()
            modes, is_replay = ({}, False) if state is None else state
            if is_replay:
                if token not in modes:
                    raise RuntimeError(f"Checkpoint replay has no compile execution receipt for {fqn}")
                if modes[token]:
                    self.calls["eager_replays"] += 1
                    return eager(*args, **kwargs)
                self.calls["compiled_replays"] += 1
                with torch._dynamo.config.patch(accumulated_recompile_limit=sys.maxsize):
                    return replay_fn(*args, **kwargs)

            modes[token] = False
            try:
                self.calls["compiled_attempts"] += 1
                return compiled(*args, **kwargs)
            except torch._dynamo.exc.FailOnRecompileLimitHit:
                modes[token] = True
                self.calls["eager_fallbacks"] += 1
                if self.calls["eager_fallbacks"] == 1:
                    logger.warning(
                        "H3 compile cache exhausted at %s; new uncached layouts execute eagerly. "
                        "Cached graphs and native attention remain active; checkpoint replay retains "
                        "its original execution mode. recompile_limit=%s accumulated_recompile_limit=%s",
                        fqn,
                        compile_kwargs.get("recompile_limit"),
                        torch._dynamo.config.accumulated_recompile_limit,
                    )
                return eager(*args, **kwargs)

        return forward

    def install_dense(self, transformer: Any, compile_kwargs: dict[str, Any], role: str) -> int:
        installed_count = 0
        for name, mod in transformer.named_modules():
            fn = vars(mod).get("forward")
            orig = getattr(fn, "_torchdynamo_orig_callable", None)
            if orig is None:
                continue
            wrapped = self.wrap(orig, fn, compile_kwargs, f"{role}.{name}")
            self.originals.append((mod, "forward", fn, wrapped))
            mod.forward = wrapped
            installed_count += 1
        return installed_count

    def close(self) -> None:
        remaining: list[tuple[Any, str, Any, Any]] = []
        errors: list[BaseException] = []
        for entry in reversed(self.originals):
            mod, attr, orig, installed = entry
            try:
                if getattr(mod, attr) is installed:
                    setattr(mod, attr, orig)
            except BaseException as exc:
                remaining.append(entry)
                errors.append(exc)
        self.originals = list(reversed(remaining))
        if errors:
            first = errors[0]
            vars(first)["_fastvideo_checkpoint_compile_cache"] = self
            vars(first).setdefault("_fastvideo_compile_cleanup_errors", []).extend(errors[1:])
            raise first
        logger.info("H3 compile cache recovery counters: %s", dict(self.calls))
