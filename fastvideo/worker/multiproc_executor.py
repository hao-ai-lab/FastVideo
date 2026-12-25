# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import atexit
import contextlib
import copy
from collections.abc import Callable
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
import faulthandler
import logging
import logging.handlers
import multiprocessing as mp
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from multiprocessing.queues import Queue
import os
import queue
import signal
import sys
import time
from typing import Any, cast

import psutil
import torch

import fastvideo.envs as envs
from fastvideo.distributed.parallel_state import get_dp_group, get_tp_group
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch, PipelineLoggingInfo
from fastvideo.utils import (
    decorate_logs,
    force_spawn,
    get_distributed_init_method,
    get_exception_traceback,
    get_loopback_ip,
    get_mp_context,
    get_open_port,
    kill_itself_when_parent_died,
)
from fastvideo.worker.executor import Executor
from fastvideo.worker.worker_base import WorkerWrapperBase

logger = init_logger(__name__)

_RPC_ERROR_KEY = "__fastvideo_rpc_error__"
_WORKER_GRACEFUL_SHUTDOWN_TIMEOUT_S = 30.0
_WORKER_TERMINATE_TIMEOUT_S = 2.0
_WORKER_KILL_JOIN_TIMEOUT_S = 1.0


def _shutdown_torch_compile_workers() -> None:
    """Close an already-initialized Inductor pool before interpreter exit.

    PyTorch registers the same cleanup as an ``atexit`` callback. Running it
    while the FastVideo worker is still in its graceful shutdown phase avoids
    having the parent send SIGTERM while that callback is waiting for the
    compiler subprocess. Do not import Inductor here: eager workers should not
    initialize compiler state just because they are exiting.
    """
    async_compile = sys.modules.get("torch._inductor.async_compile")
    shutdown_fn = getattr(async_compile, "shutdown_compile_workers", None) if async_compile is not None else None
    if not callable(shutdown_fn):
        return
    try:
        shutdown_fn()
    except Exception:
        # Compiler cleanup must not prevent the worker process from exiting.
        # PyTorch's atexit callback can make one final best-effort attempt.
        logger.exception("Failed to shut down torch.compile workers cleanly")


def _wait_for_processes_to_exit(processes: list[BaseProcess], timeout: float) -> bool:
    """Join processes against one shared deadline and report if all exited."""
    deadline = time.monotonic() + timeout
    for proc in processes:
        if proc.is_alive():
            proc.join(timeout=max(0.0, deadline - time.monotonic()))
    return all(not proc.is_alive() for proc in processes)


def _copy_mps_tensors_to_cpu(value: Any) -> Any:
    """Copy nested MPS results to CPU without changing the worker's tensors."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu() if value.device.type == "mps" else value
    if isinstance(value, PipelineLoggingInfo):
        cloned = copy.copy(value)
        cloned.stages = _copy_mps_tensors_to_cpu(value.stages)
        return cloned
    if is_dataclass(value) and not isinstance(value, type):
        cloned = copy.copy(value)
        for f in fields(value):
            object.__setattr__(cloned, f.name, _copy_mps_tensors_to_cpu(getattr(value, f.name)))
        return cloned
    if isinstance(value, dict):
        mapping = value.copy()
        mapping.update((k, _copy_mps_tensors_to_cpu(v)) for k, v in value.items())
        return mapping
    if isinstance(value, list):
        return [_copy_mps_tensors_to_cpu(v) for v in value]
    if isinstance(value, tuple):
        converted = tuple(_copy_mps_tensors_to_cpu(v) for v in value)
        return type(value)(*converted) if hasattr(value, "_fields") else converted
    return value


def _raise_for_rpc_errors(method: str | Callable, responses: list[Any]) -> None:
    failures = [
        f"worker {rank}: {resp.get('error', 'unknown error')}" for rank, resp in enumerate(responses)
        if isinstance(resp, dict) and resp.get(_RPC_ERROR_KEY)
    ]
    if failures:
        raise RuntimeError(f"RPC {method!r} failed: " + "; ".join(failures))


class _WorkerSignalExit(SystemExit):

    def __init__(self, signum: int) -> None:
        # Keep the original argument-less SystemExit semantics while retaining
        # the signal identity for diagnostics.
        super().__init__()
        self.signum = signum


def _make_queue_log_handler(log_queue: Queue) -> logging.Handler:
    return logging.handlers.QueueHandler(log_queue)


class StreamingTaskType(str, Enum):
    """Inherits from str to allow string comparison for backward compatibility."""

    RESET = "reset"
    STEP = "step"
    CLEAR = "clear"
    EXIT = "exit"


@dataclass
class StreamingTask:
    task_type: StreamingTaskType
    keyboard_action: torch.Tensor | None = None
    mouse_action: torch.Tensor | None = None
    batch: ForwardBatch | None = None
    fastvideo_args: FastVideoArgs | None = None


@dataclass
class StreamingResult:
    task_type: StreamingTaskType
    output_batch: ForwardBatch | None = None
    error: Exception | None = None


def _prepare_worker_output_for_parent(result: Any, fastvideo_args: FastVideoArgs | None) -> Any:
    if (fastvideo_args is not None and getattr(fastvideo_args, "output_type", None) == "latent"
            and isinstance(result, torch.Tensor) and result.is_cuda):
        return result.detach().cpu()
    return result


class MultiprocExecutor(Executor):

    def _init_executor(self) -> None:
        self.world_size = self.fastvideo_args.num_gpus
        self.shutting_down = False
        set_multiproc_executor_envs()

        master_port = get_open_port(self.fastvideo_args.master_port)
        init_method = get_distributed_init_method(get_loopback_ip(), master_port)
        logger.info("Use master port: %s", master_port)

        ctx = get_mp_context()
        if self.fastvideo_args.enable_streaming_ipc_queues:
            self._streaming_input_queue: Queue | None = ctx.Queue()
            self._streaming_output_queue: Queue | None = ctx.Queue()
        else:
            self._streaming_input_queue = None
            self._streaming_output_queue = None
        self._streaming_enabled = False

        unready: list[UnreadyWorkerProcHandle] = []
        started = False
        try:
            for rank in range(self.world_size):
                unready.append(
                    WorkerMultiprocProc.make_worker_process(
                        fastvideo_args=self.fastvideo_args,
                        local_rank=rank,
                        rank=rank,
                        distributed_init_method=init_method,
                        streaming_input_queue=self._streaming_input_queue,
                        streaming_output_queue=self._streaming_output_queue,
                        log_queue=self._log_queue,
                    ))
            # Workers must be created before wait_for_ready to avoid
            # deadlock, since worker.init_device() does a device sync.
            self.workers = WorkerMultiprocProc.wait_for_ready(unready)
            started = True
        finally:
            if not started:
                self._ensure_worker_termination([handle.proc for handle in unready])

        atexit.register(self.shutdown)

    def execute_forward(self, forward_batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        responses = self.collective_rpc(
            "execute_forward",
            kwargs={
                "forward_batch": forward_batch,
                "fastvideo_args": fastvideo_args
            },
        )
        head = responses[0]
        output = head["output_batch"]
        logging_info = head["logging_info"] if envs.FASTVIDEO_STAGE_LOGGING.get() else None
        return ForwardBatch(
            data_type=forward_batch.data_type,
            output=output,
            logging_info=logging_info,
            extra=head.get("extra", {}),
            trajectory_latents=head.get("trajectory_latents"),
            trajectory_timesteps=head.get("trajectory_timesteps"),
        )

    def execute_streaming_reset(self, forward_batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> dict[str, Any]:
        return self.collective_rpc(
            "execute_streaming_reset",
            kwargs={
                "forward_batch": forward_batch,
                "fastvideo_args": fastvideo_args
            },
        )[0]

    def execute_streaming_step(self, keyboard_action: Any, mouse_action: Any) -> ForwardBatch:
        return self.collective_rpc(
            "execute_streaming_step",
            kwargs={
                "keyboard_action": keyboard_action,
                "mouse_action": mouse_action
            },
        )[0]

    async def execute_streaming_step_async(self, keyboard_action: Any, mouse_action: Any) -> ForwardBatch:
        responses = await self.collective_rpc_async(
            "execute_streaming_step",
            kwargs={
                "keyboard_action": keyboard_action,
                "mouse_action": mouse_action
            },
        )
        return responses[0]

    def execute_streaming_clear(self) -> dict[str, Any]:
        return self.collective_rpc("execute_streaming_clear")[0]

    def enable_streaming(self) -> None:
        if self._streaming_enabled:
            return
        if self._streaming_input_queue is None or self._streaming_output_queue is None:
            raise RuntimeError("Streaming IPC queues are not initialized. Set "
                               "FastVideoArgs.enable_streaming_ipc_queues=True before starting workers.")
        self.collective_rpc("start_streaming_queue_loop")
        self._streaming_enabled = True

    def disable_streaming(self) -> None:
        if not self._streaming_enabled:
            return
        if self._streaming_input_queue is not None:
            self._streaming_input_queue.put(StreamingTask(task_type=StreamingTaskType.EXIT))
        self._streaming_enabled = False
        self._streaming_input_queue = None
        self._streaming_output_queue = None

    def submit_reset(self, forward_batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> None:
        if not self._streaming_enabled:
            self.enable_streaming()
        self._streaming_input_queue.put(
            StreamingTask(task_type=StreamingTaskType.RESET, batch=forward_batch, fastvideo_args=fastvideo_args))

    def submit_step(self, keyboard_action: torch.Tensor | None, mouse_action: torch.Tensor | None) -> None:
        if not self._streaming_enabled:
            raise RuntimeError("Streaming mode not enabled. Call enable_streaming() first.")
        self._streaming_input_queue.put(
            StreamingTask(
                task_type=StreamingTaskType.STEP,
                keyboard_action=keyboard_action,
                mouse_action=mouse_action,
            ))

    def submit_clear(self) -> None:
        if self._streaming_enabled and self._streaming_input_queue is not None:
            self._streaming_input_queue.put(StreamingTask(task_type=StreamingTaskType.CLEAR))

    def get_result(self, timeout: float | None = None) -> StreamingResult | None:
        if not self._streaming_enabled or self._streaming_output_queue is None:
            return None
        try:
            if timeout == 0:
                return self._streaming_output_queue.get_nowait()
            return self._streaming_output_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def wait_result(self) -> StreamingResult:
        if not self._streaming_enabled or self._streaming_output_queue is None:
            raise RuntimeError("Streaming mode not enabled.")
        return self._streaming_output_queue.get()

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

    def set_log_queue(self, log_queue: Queue | None) -> None:
        self.collective_rpc("set_log_queue", kwargs={"log_queue": log_queue})

    def clear_log_queue(self) -> None:
        self.collective_rpc("clear_log_queue")

    def collective_rpc(
            self,
            method: str | Callable,
            timeout: float | None = None,
            args: tuple = (),
            kwargs: dict | None = None,
    ) -> list[Any]:
        del timeout
        payload = {"method": method, "args": args, "kwargs": kwargs or {}}
        try:
            for worker in self.workers:
                worker.pipe.send(payload)
            responses = [worker.pipe.recv() for worker in self.workers]
            _raise_for_rpc_errors(method, responses)
            return responses
        except TimeoutError as exc:
            raise TimeoutError(f"RPC call to {method} timed out.") from exc
        except KeyboardInterrupt:
            # if we catch a KeyboardInterrupt, user wants to stop the execution.
            # we need to send a signal to all workers to stop.
            logger.info("Received KeyboardInterrupt, sending SIGINT to all workers")
            for worker in self.workers:
                if worker.proc.pid is not None:
                    os.kill(worker.proc.pid, signal.SIGINT)
            raise

    async def collective_rpc_async(
            self,
            method: str | Callable,
            timeout: float | None = None,
            args: tuple = (),
            kwargs: dict | None = None,
    ) -> list[Any]:
        del timeout
        payload = {"method": method, "args": args, "kwargs": kwargs or {}}
        loop = asyncio.get_running_loop()
        for worker in self.workers:
            worker.pipe.send(payload)

        async def recv_from_worker(worker: WorkerProcHandle) -> Any:
            return await loop.run_in_executor(None, worker.pipe.recv)

        responses = list(await asyncio.gather(*[recv_from_worker(worker) for worker in self.workers]))
        _raise_for_rpc_errors(method, responses)
        return responses

    @property
    def healthy(self) -> bool:
        """Check process liveness even while a worker is executing a forward pass."""
        workers = getattr(self, "workers", None)
        return bool(workers) and all(w.proc.is_alive() for w in workers)

    def shutdown(self) -> None:
        if getattr(self, "shutting_down", False):
            return
        logger.info("Shutting down MultiprocExecutor...")
        workers = getattr(self, "workers", None)
        if not workers:
            logger.info("No workers to shut down.")
            return

        self.shutting_down = True
        try:
            for w in workers:
                with contextlib.suppress(Exception):
                    w.pipe.send({"method": "shutdown", "args": (), "kwargs": {}})

            procs = [w.proc for w in workers]
            # torch.compile keeps an Inductor subprocess pool alive. Let the
            # worker close that pool before escalating to SIGTERM; five seconds
            # is too short on low-priority or memory-constrained hosts.
            if not _wait_for_processes_to_exit(procs, _WORKER_GRACEFUL_SHUTDOWN_TIMEOUT_S):
                logger.warning(
                    "Workers did not exit within %.1f seconds; sending SIGTERM",
                    _WORKER_GRACEFUL_SHUTDOWN_TIMEOUT_S,
                )
                for proc in procs:
                    if proc.is_alive():
                        proc.terminate()

            _wait_for_processes_to_exit(procs, _WORKER_TERMINATE_TIMEOUT_S)
            for proc in procs:
                if proc.is_alive():
                    proc.kill()
                proc.join(timeout=_WORKER_KILL_JOIN_TIMEOUT_S)
        except Exception as exc:
            logger.error("Error during shutdown: %s", exc)
            for w in workers:
                with contextlib.suppress(Exception):
                    if w.proc.is_alive():
                        w.proc.kill()

        for w in workers:
            with contextlib.suppress(Exception):
                w.pipe.close()
        self.workers = []
        logger.info("MultiprocExecutor shutdown complete")

    @staticmethod
    def _ensure_worker_termination(worker_procs: list[BaseProcess]):

        def _wait_dead(procs: list[BaseProcess], timeout: float) -> bool:
            if not time:
                # If we are in late stage shutdown, the interpreter may replace
                # `time` with `None`.
                return all(not p.is_alive() for p in procs)
            deadline = time.time() + timeout
            while time.time() < deadline:
                if all(not p.is_alive() for p in procs):
                    return True
                time.sleep(0.1)
            return False

        alive = [p for p in worker_procs if p.is_alive()]
        for p in alive:
            p.terminate()
        if not _wait_dead(alive, 4):
            for p in alive:
                if p.is_alive():
                    p.kill()

    def __del__(self):
        self.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        del exc_type, exc_val, exc_tb
        self.shutdown()


@dataclass
class UnreadyWorkerProcHandle:
    proc: BaseProcess
    rank: int
    pipe: Connection
    ready_pipe: Connection


@dataclass
class WorkerProcHandle:
    proc: BaseProcess
    rank: int
    pipe: Connection

    @classmethod
    def from_unready_handle(cls, unready_handle: UnreadyWorkerProcHandle) -> WorkerProcHandle:
        return cls(proc=unready_handle.proc, rank=unready_handle.rank, pipe=unready_handle.pipe)


class WorkerMultiprocProc:
    READY_STR = "READY"
    _log_queue_handler: logging.Handler | None = None

    def __init__(
        self,
        fastvideo_args: FastVideoArgs,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        pipe: Connection,
        streaming_input_queue: Queue | None = None,
        streaming_output_queue: Queue | None = None,
        _initial_log_handler: logging.Handler | None = None,
        **kwargs: Any,
    ):
        del kwargs
        self.rank = rank
        self.pipe = pipe
        self.streaming_input_queue = streaming_input_queue
        self.streaming_output_queue = streaming_output_queue
        self._initial_log_handler = _initial_log_handler
        self._shutdown_started = False
        self._shutdown_complete = False
        self._shutdown_response: dict[str, Any] | None = None

        wrapper = WorkerWrapperBase(fastvideo_args=fastvideo_args, rpc_rank=rank)
        all_kwargs: list[dict[str, Any]] = [{} for _ in range(fastvideo_args.num_gpus)]
        all_kwargs[rank] = {
            "fastvideo_args": fastvideo_args,
            "local_rank": local_rank,
            "rank": rank,
            "distributed_init_method": distributed_init_method,
        }
        wrapper.init_worker(all_kwargs)
        self.worker = wrapper
        self.worker.init_device()
        self.setup_proc_title_and_log_prefix()

    @staticmethod
    def make_worker_process(
        fastvideo_args: FastVideoArgs,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        streaming_input_queue: Queue | None = None,
        streaming_output_queue: Queue | None = None,
        log_queue: Queue | None = None,
    ) -> UnreadyWorkerProcHandle:
        ctx = get_mp_context()
        parent_pipe, child_pipe = ctx.Pipe(duplex=True)
        ready_reader, ready_writer = ctx.Pipe(duplex=False)

        proc = ctx.Process(
            target=WorkerMultiprocProc.worker_main,
            kwargs={
                "fastvideo_args": fastvideo_args,
                "local_rank": local_rank,
                "rank": rank,
                "distributed_init_method": distributed_init_method,
                "pipe": child_pipe,
                "ready_pipe": ready_writer,
                "streaming_input_queue": streaming_input_queue,
                "streaming_output_queue": streaming_output_queue,
                "log_queue": log_queue,
            },
            name=f"FVWorkerProc-{rank}",
            daemon=True,
        )
        proc.start()
        child_pipe.close()
        return UnreadyWorkerProcHandle(proc, rank, parent_pipe, ready_reader)

    @staticmethod
    def worker_main(*args, **kwargs):
        log_queue = kwargs.pop("log_queue", None)
        # Add log handler before model loading so we capture fsdp_load, cuda, etc.
        if log_queue is not None:
            handler = _make_queue_log_handler(log_queue)
            logging.getLogger("fastvideo").addHandler(handler)
            kwargs["_initial_log_handler"] = handler

        # SystemExit exception is only raised once to allow this and worker
        # processes to terminate without error
        shutdown_requested = False

        def _on_signal(signum, frame):
            del frame
            nonlocal shutdown_requested
            if not shutdown_requested:
                shutdown_requested = True
                raise _WorkerSignalExit(signum)

        worker: WorkerMultiprocProc | None = None
        ready_pipe = kwargs.pop("ready_pipe")
        rank = kwargs.get("rank")
        parent_proc = None

        try:
            # Keep all setup after handler installation inside this guarded
            # region. The parent may terminate peer workers as soon as one
            # worker fails, including while another peer is still starting.
            # Either SIGTERM or SIGINT will terminate the worker.
            signal.signal(signal.SIGTERM, _on_signal)
            signal.signal(signal.SIGINT, _on_signal)
            kill_itself_when_parent_died()
            faulthandler.enable()
            parent_proc = psutil.Process().parent()

            worker = WorkerMultiprocProc(*args, **kwargs)
            ready_pipe.send({"status": WorkerMultiprocProc.READY_STR})
            ready_pipe.close()
            ready_pipe = None

            worker.worker_busy_loop()
        except _WorkerSignalExit as exc:
            # Raised by the SIGTERM/SIGINT handler installed above, so it is a
            # BaseException and not an Exception: without this clause it walks
            # straight past the handler below and the worker dies having reported
            # nothing at all. The parent then sees only a closed pipe and raises
            # "See stack trace for root cause" with no stack trace attached.
            #
            # Log with the traceback rather than a bare message. A signal handler
            # runs on top of whatever the process was executing, so the frames
            # here are the frames that were interrupted, which is the only clue
            # to what the worker was doing when it was told to stop.
            sig_name = signal.Signals(exc.signum).name
            if exc.signum == signal.SIGINT:
                logger.exception(
                    "Worker %d received %s (%d) while running. This normally means the user interrupted "
                    "the parent process. The stack below is where execution was interrupted, not the cause.",
                    rank,
                    sig_name,
                    exc.signum,
                )
            else:
                logger.exception(
                    "Worker %d received %s (%d) while running. This can come from an external process, "
                    "such as an out-of-memory daemon, or from the parent cleaning up workers, including "
                    "after another worker failed. The stack below is where execution was interrupted, not "
                    "the cause.",
                    rank,
                    sig_name,
                    exc.signum,
                )
            raise
        except Exception as exc:
            if ready_pipe is not None:
                logger.exception("WorkerMultiprocProc failed to start.")
                with contextlib.suppress(Exception):
                    ready_pipe.send({
                        "status": "ERROR",
                        "error": str(exc),
                        "traceback": get_exception_traceback(),
                        "rank": rank,
                    })
            else:
                logger.exception("WorkerMultiprocProc failed.")

            # The parent sends a SIGTERM to all worker processes if
            # any worker dies. Set this value so we don't re-throw
            # SystemExit() to avoid zmq exceptions in __del__.
            shutdown_requested = True
            logger.error("Worker %d hit an exception: %s", rank, get_exception_traceback())
            if parent_proc:
                parent_proc.send_signal(signal.SIGQUIT)
        finally:
            if ready_pipe is not None:
                ready_pipe.close()
            if worker is not None:
                worker.shutdown()

    @staticmethod
    def wait_for_ready(unready_proc_handles: list[UnreadyWorkerProcHandle]) -> list[WorkerProcHandle]:
        crash_err = Exception("WorkerMultiprocProc initialization failed due to "
                              "an exception in a background process. "
                              "See stack trace for root cause.")
        pending = {h.ready_pipe: h for h in unready_proc_handles}
        ready_handles: list[WorkerProcHandle | None] = [None] * len(unready_proc_handles)
        errors: list[str] = []

        while pending:
            for pipe in mp.connection.wait(pending.keys()):
                assert isinstance(pipe, Connection)
                try:
                    handle = pending.pop(pipe)
                    resp: dict[str, Any] = pipe.recv()
                    status = resp["status"]
                    if status == "ERROR":
                        err_msg = resp.get("error", "Unknown error")
                        tb = resp.get("traceback", "")
                        rk = resp.get("rank", "unknown")
                        entry = f"Worker {rk} error: {err_msg}" + (f"\n{tb}" if tb else "")
                        errors.append(entry)
                        logger.error("Worker %s initialization failed: %s", rk, err_msg)
                    elif status == "READY":
                        ready_handles[handle.rank] = WorkerProcHandle.from_unready_handle(handle)
                    else:
                        errors.append(f"Worker returned unexpected status: {status}")
                except EOFError:
                    # Pipe closed without sending status - worker crashed
                    errors.append("Worker process crashed (pipe closed unexpectedly)")
                    crash_err.__suppress_context__ = True
                    raise crash_err from None
                finally:
                    pipe.close()

        if errors:
            details = "\n".join(f"  - {item}" for item in errors)
            raise Exception(
                f"WorkerMultiprocProc initialization failed due to exceptions in background processes:\n{details}"
            ) from None

        logger.info("%d workers ready", len(ready_handles))
        return cast(list[WorkerProcHandle], ready_handles)

    def shutdown(self) -> dict[str, Any]:
        if getattr(self, "_shutdown_complete", False):
            assert self._shutdown_response is not None
            return self._shutdown_response
        if getattr(self, "_shutdown_started", False):
            if self._shutdown_response is None:
                self._shutdown_response = {"status": "shutdown"}
            return self._shutdown_response

        self._shutdown_started = True
        response: dict[str, Any] = {"status": "shutdown"}
        succeeded = False
        try:
            response = self.worker.shutdown()
            succeeded = True
        except Exception:
            logger.exception("Worker %d failed to shut down", self.rank)
        finally:
            _shutdown_torch_compile_workers()
            if succeeded:
                self._shutdown_complete = True
            self._shutdown_response = response
        return response

    def worker_busy_loop(self) -> None:
        from fastvideo.platforms import current_platform

        while True:
            logger.info("Worker %d starting event loop...", self.rank)
            try:
                call = self.pipe.recv()
                method = call.get("method")
                args = call.get("args", ())
                kwargs = call.get("kwargs", {})

                if isinstance(method, str):
                    if method == "shutdown":
                        resp = self.shutdown()
                        with contextlib.suppress(Exception):
                            self.pipe.send(resp)
                        break
                    if method == "set_log_queue":
                        self._set_log_queue(kwargs.get("log_queue"))
                        self.pipe.send({"status": "ok"})
                        continue
                    if method == "clear_log_queue":
                        self._clear_log_queue()
                        self.pipe.send({"status": "ok"})
                        continue
                    if method == "start_streaming_queue_loop":
                        self.pipe.send({"status": "streaming_queue_loop_started"})
                        self.streaming_queue_loop()
                        continue
                    if method == "execute_forward":
                        out_batch = self.worker.execute_forward(kwargs["forward_batch"], kwargs["fastvideo_args"])
                        log_info = out_batch.logging_info if envs.FASTVIDEO_STAGE_LOGGING.get() else None
                        # Latent outputs are small and are commonly consumed by
                        # the parent process (for example, external TAEHV
                        # decoding). Keep them off CUDA IPC so consumer/WSL2
                        # drivers do not need to import a worker-owned CUDA
                        # memory handle.
                        result = _prepare_worker_output_for_parent(out_batch.output, kwargs["fastvideo_args"])
                        extra = out_batch.extra or {}
                        extra["peak_memory_mb"] = torch.cuda.max_memory_allocated() / (1024 * 1024)
                        payload = {
                            "output_batch": result,
                            "logging_info": log_info,
                            "extra": extra,
                            "trajectory_latents": out_batch.trajectory_latents,
                            "trajectory_timesteps": out_batch.trajectory_timesteps,
                        }
                        self.pipe.send(_copy_mps_tensors_to_cpu(payload) if current_platform.is_mps() else payload)
                        continue

                # Stay referenced until the next RPC: the parent may import CUDA tensors in it over IPC.
                result = self.worker.execute_method(method, *args, **kwargs)
                self.pipe.send(result)
            except EOFError:
                logger.info("Worker %d RPC pipe closed; exiting event loop", self.rank)
                break
            except KeyboardInterrupt:
                logger.error("Worker %d in loop received KeyboardInterrupt, aborting forward pass", self.rank)
                try:
                    self.pipe.send({"error": "Operation aborted by KeyboardInterrupt"})
                    logger.info("Worker %d sent error response after interrupt", self.rank)
                except Exception as exc:
                    logger.error("Worker %d failed to send error response: %s", self.rank, str(exc))
                continue
            except Exception as exc:
                logger.exception("Worker %d failed RPC without exiting", self.rank)
                try:
                    self.pipe.send({
                        _RPC_ERROR_KEY: True,
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": get_exception_traceback(),
                    })
                except Exception:
                    logger.exception("Worker %d could not return its RPC error", self.rank)
                    break

    def streaming_queue_loop(self) -> None:
        if self.streaming_input_queue is None or self.streaming_output_queue is None:
            logger.error("Worker %d: streaming queues not initialized", self.rank)
            return

        while True:
            try:
                task: StreamingTask = self.streaming_input_queue.get()
                if task.task_type == StreamingTaskType.EXIT:
                    break
                if task.task_type == StreamingTaskType.RESET:
                    try:
                        self.worker.execute_streaming_reset(task.batch, task.fastvideo_args)
                        self.streaming_output_queue.put(StreamingResult(task_type=StreamingTaskType.RESET))
                    except Exception as exc:
                        logger.error("Worker %d reset error: %s", self.rank, exc)
                        self.streaming_output_queue.put(StreamingResult(task_type=StreamingTaskType.RESET, error=exc))
                elif task.task_type == StreamingTaskType.STEP:
                    try:
                        out = self.worker.execute_streaming_step(task.keyboard_action, task.mouse_action)
                        self.streaming_output_queue.put(
                            StreamingResult(task_type=StreamingTaskType.STEP, output_batch=out))
                    except Exception as exc:
                        logger.error("Worker %d step error: %s", self.rank, exc)
                        self.streaming_output_queue.put(StreamingResult(task_type=StreamingTaskType.STEP, error=exc))
                elif task.task_type == StreamingTaskType.CLEAR:
                    self.worker.execute_streaming_clear()
                    self.streaming_output_queue.put(StreamingResult(task_type=StreamingTaskType.CLEAR))
            except Exception as exc:
                logger.error("Worker %d queue loop error: %s", self.rank, exc)
                self.streaming_output_queue.put(StreamingResult(task_type=StreamingTaskType.STEP, error=exc))

    def _set_log_queue(self, log_queue: Queue | None) -> None:
        self._clear_log_queue()
        if log_queue is None:
            return
        fv_logger = logging.getLogger("fastvideo")
        # Remove initial handler if present (from worker_main) to avoid duplicates
        if self._initial_log_handler is not None:
            fv_logger.removeHandler(self._initial_log_handler)
            self._initial_log_handler = None
        self._log_queue_handler = _make_queue_log_handler(log_queue)
        fv_logger.addHandler(self._log_queue_handler)

    def _clear_log_queue(self) -> None:
        if self._log_queue_handler is not None:
            logging.getLogger("fastvideo").removeHandler(self._log_queue_handler)
            self._log_queue_handler = None

    @staticmethod
    def setup_proc_title_and_log_prefix() -> None:
        dp_grp = get_dp_group()
        tp_grp = get_tp_group()
        label = "Worker"
        if dp_grp.world_size > 1:
            label += f"_DP{dp_grp.rank_in_group}"
        if tp_grp.world_size > 1:
            label += f"_TP{tp_grp.rank_in_group}"
        decorate_logs(label)


def set_multiproc_executor_envs() -> None:
    """Called by the parent process before worker processes are created."""
    force_spawn()
