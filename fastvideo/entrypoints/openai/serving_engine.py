# SPDX-License-Identifier: Apache-2.0
"""Shared asynchronous execution substrate for OpenAI-compatible routes."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any, Protocol, TypeVar

from fastvideo.api.schema import GenerationRequest
from fastvideo.entrypoints.openai.lora import LoraRuntime, LoraSelection
from fastvideo.entrypoints.openai.protocol import VideoGenerationRequest

_T = TypeVar("_T")


class ServingGenerator(Protocol):

    def generate(self, request: GenerationRequest) -> Any:
        ...

    def shutdown(self) -> None:
        ...


class OpenAIServingEngine:
    """Own generator lifecycle and serialize access to its mutable pipeline.

    FastVideo pipelines contain request-mutated sampling state and some LoRA
    implementations merge weights in place, so running two Python threads
    through one pipeline is unsafe even if the HTTP layer accepts requests
    concurrently.
    """

    def __init__(self,
                 generator: ServingGenerator,
                 video_request_validator: Callable[[VideoGenerationRequest], None] | None = None,
                 lora_runtime: LoraRuntime | None = None,
                 model_manager=None) -> None:
        self._generator = generator
        self._lora_runtime = lora_runtime
        self._video_request_validator = video_request_validator
        self._generation_lock = asyncio.Lock()
        self._closed = False
        self._unhealthy_reason: str | None = None
        self.model_manager = model_manager

    @property
    def generator(self) -> ServingGenerator:
        return self._generator

    @property
    def lora_runtime(self) -> LoraRuntime | None:
        return self._lora_runtime

    def validate_video_request(self, request: VideoGenerationRequest) -> None:
        if self._video_request_validator is not None:
            self._video_request_validator(request)

    @property
    def closed(self) -> bool:
        return self._closed

    def health_status(self) -> tuple[bool, str | None]:
        """Probe executor liveness once and return ``(healthy, reason)``.

        The executor probe may make a synchronous control-plane call, so callers
        on the event loop must run it in a worker thread.
        """
        dead = "one or more generation workers are not alive"
        if self._closed or self._unhealthy_reason is not None:
            return False, self._unhealthy_reason or dead
        executor = getattr(self._generator, "executor", None)
        return (True, None) if executor is None or executor.healthy else (False, dead)

    @property
    def healthy(self) -> bool:
        return self.health_status()[0]

    @property
    def unhealthy_reason(self) -> str | None:
        return self.health_status()[1]

    async def generate(
        self,
        request: GenerationRequest,
        *,
        on_start: Callable[[], Awaitable[None]] | None = None,
        lora: LoraSelection | None = None,
    ) -> Any:

        def generate_selected():
            if self.model_manager is not None:
                from fastvideo.entrypoints.openai.state import request_model_profile

                profile = request_model_profile.get()
                if profile is None:
                    raise ValueError("A catalog generation requires a selected model/task")
                self.model_manager.activate(profile)
            return self._generator.generate(request)

        return await self.run_serialized(generate_selected, on_start=on_start, lora=lora)

    @property
    def busy(self) -> bool:
        """Whether generation or a model lifecycle operation holds the worker."""
        return self._generation_lock.locked()

    @asynccontextmanager
    async def _exclusive(self) -> AsyncIterator[None]:
        """Hold the generation lock; refuse once shutdown has begun, also after waiting for the lock."""
        if self._closed:
            raise RuntimeError("FastVideo serving engine is shutting down")
        async with self._generation_lock:
            if self._closed:
                raise RuntimeError("FastVideo serving engine is shutting down")
            yield

    async def run_serialized(
        self,
        function: Callable[..., _T],
        *args: Any,
        on_start: Callable[[], Awaitable[None]] | None = None,
        lora: LoraSelection | None = None,
        **kwargs: Any,
    ) -> _T:
        """Run a synchronous pipeline operation under the serving lock.

        With a LoRA allow-list, the adapter change runs in the same locked call as ``function``; ``lora=None``
        renders the base model.
        """
        async with self._exclusive():
            if on_start is not None:
                await on_start()
            call = function if self._lora_runtime is None else self._with_lora(function, lora)
            try:
                return await self._wait_for_worker(asyncio.create_task(asyncio.to_thread(call, *args, **kwargs)))
            except (BrokenPipeError, EOFError) as error:
                self._unhealthy_reason = str(error)
                raise

    def _with_lora(self, function: Callable[..., _T], selection: LoraSelection | None) -> Callable[..., _T]:
        runtime = self._lora_runtime
        assert runtime is not None

        def call(*args: Any, **kwargs: Any) -> _T:
            runtime.apply(self._generator, selection)
            try:
                return function(*args, **kwargs)
            except (BrokenPipeError, EOFError):
                raise
            except Exception:
                runtime.invalidate()
                raise

        return call

    async def run_async_serialized(self, function: Callable[[], Awaitable[_T]]) -> _T:
        """Run an async operation under the same pipeline lock."""
        async with self._exclusive():
            return await self._wait_for_worker(asyncio.ensure_future(function()))

    @staticmethod
    async def _wait_for_worker(worker: asyncio.Future[_T]) -> _T:
        """Return the worker's result; a cancelled caller still waits for the worker to exit.

        Python cannot stop a running worker thread. Keep the lock until the
        pipeline call really exits, despite repeated cancellation, so it cannot
        expose mutable model state to a second request.
        """
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            while not worker.done():
                try:
                    await asyncio.shield(worker)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            if not worker.cancelled():
                worker.exception()
            raise

    async def shutdown(self) -> None:
        self._closed = True
        async with self._generation_lock:
            await asyncio.to_thread(self._generator.shutdown)


__all__ = ["OpenAIServingEngine"]
