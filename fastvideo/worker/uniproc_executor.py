# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import atexit
import gc
import logging
import logging.handlers
from collections.abc import Callable
from queue import Queue
from typing import Any

import torch

from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.pipelines import ForwardBatch
from fastvideo.utils import get_distributed_init_method, get_loopback_ip, get_open_port
from fastvideo.worker.executor import Executor
from fastvideo.worker.worker_base import WorkerWrapperBase

logger = init_logger(__name__)


def _make_queue_log_handler(log_queue: Queue) -> logging.Handler:
    return logging.handlers.QueueHandler(log_queue)


class UniprocExecutor(Executor):
    def _init_executor(self) -> None:
        if self.fastvideo_args.num_gpus != 1:
            raise ValueError(f"UniprocExecutor only supports num_gpus=1. Got num_gpus={self.fastvideo_args.num_gpus}.")

        self.world_size = 1
        self.shutting_down = False
        self._log_queue_handler: logging.Handler | None = None

        master_port = get_open_port(self.fastvideo_args.master_port)
        init_method = get_distributed_init_method(get_loopback_ip(), master_port)
        logger.info("Initializing UniprocExecutor with master port: %s", master_port)

        self.driver_worker = WorkerWrapperBase(fastvideo_args=self.fastvideo_args, rpc_rank=0)
        self.driver_worker.init_worker(
            [
                {
                    "fastvideo_args": self.fastvideo_args,
                    "local_rank": 0,
                    "rank": 0,
                    "distributed_init_method": init_method,
                }
            ]
        )
        self.driver_worker.init_device()

        if self._log_queue is not None:
            self.set_log_queue(self._log_queue)
        atexit.register(self.shutdown)

    def _pipeline_stages(self) -> list[Any]:
        worker = getattr(self, "driver_worker", None)
        pipeline = getattr(getattr(worker, "worker", None), "pipeline", None)
        return list(getattr(pipeline, "stages", None) or ())

    def _clear_interrupt(self) -> None:
        for stage in self._pipeline_stages():
            stage.interrupt = False

    def begin_generation(self) -> None:
        self._generation_open = True
        self._clear_interrupt()

    def interrupt(self) -> None:
        # Ignore cancellation requests arriving outside an active generation window.
        if not getattr(self, "_generation_open", False):
            return
        for stage in self._pipeline_stages():
            stage.interrupt = True

    def execute_forward(self, forward_batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        self._generation_open = True
        try:
            responses: list[ForwardBatch] = self.collective_rpc(
                "execute_forward",
                kwargs={"forward_batch": forward_batch, "fastvideo_args": fastvideo_args},
            )
            cancelled = any(getattr(stage, "interrupt", False) for stage in self._pipeline_stages())
        finally:
            self._generation_open = False
            self._clear_interrupt()

        if cancelled:
            raise RuntimeError("generation cancelled by interrupt()")

        output_batch = responses[0]
        extra = output_batch.extra or {}
        if torch.cuda.is_available():
            extra["peak_memory_mb"] = torch.cuda.max_memory_allocated() / (1024 * 1024)
        output_batch.extra = extra
        return output_batch

    def execute_streaming_reset(self, forward_batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> dict[str, Any]:
        self.begin_generation()
        responses: list[dict[str, Any]] = self.collective_rpc(
            "execute_streaming_reset",
            kwargs={"forward_batch": forward_batch, "fastvideo_args": fastvideo_args},
        )
        return responses[0]

    def execute_streaming_step(self, keyboard_action=None, mouse_action=None) -> ForwardBatch:
        self._generation_open = True
        try:
            responses: list[ForwardBatch] = self.collective_rpc(
                "execute_streaming_step",
                kwargs={"keyboard_action": keyboard_action, "mouse_action": mouse_action},
            )
            cancelled = any(getattr(stage, "interrupt", False) for stage in self._pipeline_stages())
        finally:
            self._clear_interrupt()

        if cancelled:
            raise RuntimeError("streaming step cancelled by interrupt()")
        return responses[0]

    async def execute_streaming_step_async(self, keyboard_action=None, mouse_action=None) -> ForwardBatch:
        return await asyncio.to_thread(self.execute_streaming_step, keyboard_action, mouse_action)

    def execute_streaming_clear(self) -> dict[str, Any]:
        try:
            responses: list[dict[str, Any]] = self.collective_rpc("execute_streaming_clear")
        finally:
            self._generation_open = False
            self._clear_interrupt()
        return responses[0]

    def set_lora_adapter(
        self,
        lora_nickname: str,
        lora_path: str | None = None,
        strength: float = 1.0,
        accumulate: bool = False,
    ) -> None:
        self._check_lora_rpc(
            "set_lora_adapter",
            "lora_adapter_set",
            lambda i, _: f"Worker {i} failed to set LoRA adapter to {lora_path}",
            kwargs={
                "lora_nickname": lora_nickname,
                "lora_path": lora_path,
                "strength": strength,
                "accumulate": accumulate,
            },
        )

    def unmerge_lora_weights(self) -> None:
        self._check_lora_rpc(
            "unmerge_lora_weights",
            "lora_adapter_unmerged",
            lambda i, _: f"Worker {i} failed to unmerge LoRA weights",
            kwargs={},
        )

    def merge_lora_weights(self) -> None:
        self._check_lora_rpc(
            "merge_lora_weights",
            "lora_adapter_merged",
            lambda i, _: f"Worker {i} failed to merge LoRA weights",
            kwargs={},
        )

    def _clear_log_queue_handler(self) -> None:
        handler = getattr(self, "_log_queue_handler", None)
        if handler is not None:
            logging.getLogger("fastvideo").removeHandler(handler)
            self._log_queue_handler = None

    def set_log_queue(self, log_queue: Queue | None) -> None:
        self._clear_log_queue_handler()
        self._log_queue = log_queue
        if log_queue is None:
            return
        self._log_queue_handler = _make_queue_log_handler(log_queue)
        logging.getLogger("fastvideo").addHandler(self._log_queue_handler)

    def clear_log_queue(self) -> None:
        self._clear_log_queue_handler()
        self._log_queue = None

    def collective_rpc(
        self,
        method: str | Callable,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
    ) -> list[Any]:
        del timeout
        return [self.driver_worker.execute_method(method, *args, **(kwargs or {}))]

    def shutdown(self) -> None:
        if getattr(self, "shutting_down", False):
            return
        self.shutting_down = True
        logger.info("Shutting down UniprocExecutor...")
        self._clear_log_queue_handler()
        wrapper = getattr(self, "driver_worker", None)
        if wrapper is not None:
            try:
                wrapper.shutdown()
            except Exception as exc:
                logger.error("Error during UniprocExecutor shutdown: %s", exc)
            self.driver_worker = None
        logger.info("UniprocExecutor shutdown complete")

    def detach_model(self, components: tuple[str, ...]) -> dict[str, Any]:
        if getattr(self, "_generation_open", False):
            raise RuntimeError("Cannot detach a model during generation")
        worker = self.driver_worker.worker
        if worker is None:
            raise RuntimeError("Single-device worker has shut down")
        pipeline = getattr(worker, "pipeline", None)
        retained = {name: pipeline.modules[name] for name in components if name in pipeline.modules} if pipeline else {}
        worker.pipeline = None
        del pipeline
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return retained

    def attach_model(self, fastvideo_args: FastVideoArgs, components: dict[str, Any]) -> None:
        if fastvideo_args.num_gpus != 1 or fastvideo_args.tp_size != 1 or fastvideo_args.sp_size != 1:
            raise ValueError("Model replacement supports one device with tp_size=sp_size=1")
        worker = self.driver_worker.worker
        if worker is None or getattr(worker, "pipeline", None) is not None:
            raise RuntimeError("Detach the old model before attaching its replacement")
        from fastvideo.pipelines import build_pipeline

        fastvideo_args.finalize_device_offload_policy(0)
        worker.pipeline = build_pipeline(fastvideo_args, loaded_modules=components)
        worker.fastvideo_args = fastvideo_args
        self.driver_worker.fastvideo_args = fastvideo_args
        setattr(self, "fastvideo_args", fastvideo_args)  # noqa: B010

    def __del__(self):
        self.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        del exc_type, exc_val, exc_tb
        self.shutdown()
