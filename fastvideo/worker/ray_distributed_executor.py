# SPDX-License-Identifier: Apache-2.0
# Adapt from https://github.com/vllm-project/vllm/blob/releases/v0.11.0/vllm/executor/ray_distributed_executor.py

import asyncio
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
import os
from queue import Queue
from typing import TYPE_CHECKING, Any

import cloudpickle

import fastvideo.envs as envs
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.utils import (
    DEPRECATED_HF_TOKEN_ENV_VARS,
    HF_TOKEN_ENV_VARS,
    get_distributed_init_method,
    get_ip,
    get_loopback_ip,
    get_open_port,
)
from fastvideo.worker.executor import Executor
from fastvideo.worker.ray_env import get_env_vars_to_copy
from fastvideo.worker.ray_utils import RayWorkerWrapper, initialize_ray_cluster, ray

if ray is not None:
    from ray.actor import ActorHandle
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
else:
    ActorHandle = None

if TYPE_CHECKING:
    from ray.util.placement_group import PlacementGroup

logger = init_logger(__name__)

# Ray narrows each GPU actor's CUDA_VISIBLE_DEVICES to the actor's own GPU unless this is set.
RAY_NOSET_CUDA_VISIBLE_DEVICES = "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"


def should_use_gloo_loopback(worker_ips: list[str]) -> bool:
    """Loopback is only safe when every worker shares one host IP."""
    return len(set(worker_ips)) <= 1


def keep_raylet_cuda_devices(ray_remote_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return actor options under which Ray leaves CUDA_VISIBLE_DEVICES as the raylet's.

    Ray merges an actor's ``env_vars`` into the job's runtime environment, so
    only this one variable is added.
    """
    rt_env = dict(ray_remote_kwargs.get("runtime_env") or {})
    rt_env["env_vars"] = {**(rt_env.get("env_vars") or {}), RAY_NOSET_CUDA_VISIBLE_DEVICES: "1"}
    return {**ray_remote_kwargs, "runtime_env": rt_env}


def ray_worker_device_ordinal(node_gpu_ids: list[int], node_local_index: int, visible_devices: str | None) -> int:
    """Return the CUDA ordinal of the ``node_local_index``-th worker on a node.

    Ray reports GPU IDs as entries of the raylet's CUDA_VISIBLE_DEVICES, or as
    ordinals when that variable is unset.
    """
    gpu_id = node_gpu_ids[node_local_index]
    if not visible_devices:
        return gpu_id
    entries = [tok.strip() for tok in visible_devices.split(",")]
    gpu_str = str(gpu_id)
    if gpu_str not in entries:
        raise RuntimeError(
            f"Ray assigned GPU {gpu_id}, which is not in the worker's CUDA_VISIBLE_DEVICES={visible_devices!r}.")
    return entries.index(gpu_str)


@dataclass
class RayWorkerMetaData:
    """Ray may create workers in any order, so ranks are reassigned once all of them exist."""

    worker: ActorHandle
    created_rank: int
    adjusted_rank: int = -1
    ip: str = ""


class RayDistributedExecutor(Executor):
    """Ray-based distributed executor"""

    # Worker-specific, therefore NOT copied from the driver to the workers.
    WORKER_SPECIFIC_ENV_VARS = {"FASTVIDEO_HOST_IP", "LOCAL_RANK", "CUDA_VISIBLE_DEVICES"}
    # Per-node fabric names. spark_pair_env.sh / ibdev2netdev can differ across
    # boxes; pushing the driver's value overwrites the export set before ray start.
    WORKER_LOCAL_NIC_ENV_VARS = {"NCCL_SOCKET_IFNAME", "NCCL_IB_HCA", "GLOO_SOCKET_IFNAME"}
    # These non-vLLM env vars are copied from the driver to workers. Other NCCL_* knobs
    # present on the driver are added in ``_init_workers_ray``, except the per-node NIC trio above.
    ADDITIONAL_ENV_VARS = {
        *HF_TOKEN_ENV_VARS,
        *DEPRECATED_HF_TOKEN_ENV_VARS,
        "NCCL_IB_DISABLE",
        "NCCL_P2P_DISABLE",
        "NCCL_CUMEM_ENABLE",
        "NCCL_NVLS_ENABLE",
        "NCCL_DEBUG",
        "NCCL_DEBUG_SUBSYS",
        "LD_LIBRARY_PATH",
        # The driver resolves these into fastvideo_args, but code paths that
        # consult envs directly on the workers must agree with the driver.
        "FASTVIDEO_H3_ENCODER_SPLIT",
        "FASTVIDEO_H3_ENCODER_NODES",
    }

    def _init_executor(self) -> None:
        initialize_ray_cluster(self.fastvideo_args)
        if os.environ.get("RAY_USAGE_STATS_ENABLED", "0") != "1":
            envs.set_external("RAY_USAGE_STATS_ENABLED", "0")
        self._init_workers_ray(self.fastvideo_args.ray_placement_group)

    # child class could overwrite this to return actual env vars.
    def _get_env_vars_to_be_updated(self) -> list[dict[str, str]]:
        return self._env_vars_for_all_workers

    def _init_workers_ray(self, placement_group: "PlacementGroup", **ray_remote_kwargs):
        from fastvideo.platforms import current_platform

        per_worker_gpus = envs.FASTVIDEO_RAY_PER_WORKER_GPUS.get()
        # On NVIDIA GPUs every actor keeps its raylet's CUDA_VISIBLE_DEVICES.
        # Otherwise Ray narrows it to the actor's own GPU before the actor
        # imports fastvideo, and that import initializes CUDA (diffusers and
        # Triton query the device at import time). CUDA then keeps the one-GPU
        # view, a later CUDA_VISIBLE_DEVICES update has no effect, and
        # cuda:<local_rank> is an invalid ordinal for every worker but the first
        # on a multi-GPU node. Each worker addresses its GPU by position in the
        # inherited list instead (ray_worker_device_ordinal).
        keep_raylet = current_platform.is_cuda()
        if keep_raylet:
            ray_remote_kwargs = keep_raylet_cuda_devices(ray_remote_kwargs)

        self.workers: list[RayWorkerWrapper] = []
        dev_key = current_platform.ray_device_key
        bundle_ids = [idx for idx, b in enumerate(placement_group.bundle_specs)
                      if b.get(dev_key, 0)][:self.fastvideo_args.num_gpus]

        driver_ip = get_ip()
        metas: list[RayWorkerMetaData] = []
        for rank, bundle_id in enumerate(bundle_ids):
            strategy = PlacementGroupSchedulingStrategy(
                placement_group=placement_group,
                placement_group_capture_child_tasks=True,
                placement_group_bundle_index=bundle_id,
            )
            if dev_key == "GPU":  # NV+AMD GPUs, and Intel XPUs
                actor_cls = ray.remote(
                    num_cpus=0,
                    num_gpus=per_worker_gpus,
                    scheduling_strategy=strategy,
                    **ray_remote_kwargs,
                )(RayWorkerWrapper)
            else:
                actor_cls = ray.remote(
                    num_cpus=0,
                    num_gpus=0,
                    resources={dev_key: per_worker_gpus},
                    scheduling_strategy=strategy,
                    **ray_remote_kwargs,
                )(RayWorkerWrapper)
            actor = actor_cls.remote(fastvideo_args=self.fastvideo_args, rpc_rank=rank)
            metas.append(RayWorkerMetaData(worker=actor, created_rank=rank))

        worker_ips: list[str] = ray.get([m.worker.get_node_ip.remote() for m in metas])  # type: ignore[attr-defined]
        for meta, ip in zip(metas, worker_ips, strict=False):
            meta.ip = ip
        logger.debug("workers: %s", metas)

        ip_counts: dict[str, int] = defaultdict(int)
        for ip in worker_ips:
            ip_counts[ip] += 1

        # Driver-node workers first, then nodes with fewer workers, then smaller IPs.
        # This keeps the workers of one node contiguous.
        sorted_metas = sorted(metas, key=lambda m: (0 if m.ip == driver_ip else 1, ip_counts[m.ip], m.ip))
        for new_rank, meta in enumerate(sorted_metas):
            meta.adjusted_rank = new_rank

        self.workers = [m.worker for m in sorted_metas]
        self._run_ray_workers("adjust_rank", {m.created_rank: m.adjusted_rank for m in sorted_metas})

        if getattr(self.fastvideo_args, "h3_encoder_split", False):
            # Stamped before init_worker pickles the args to every worker.
            self._setup_h3_encoder_split([m.ip for m in sorted_metas])

        node_and_gpus = self._run_ray_workers("get_node_and_gpu_ids")
        node_workers: dict[str, list[int]] = defaultdict(list)
        node_gpus: dict[str, list[int]] = defaultdict(list)
        for rank, (node_id, gids) in enumerate(node_and_gpus):
            node_workers[node_id].append(rank)
            # gpu_ids can be strings or integers, and can be larger than 9, so string
            # sorting is not sufficient. See https://github.com/vllm-project/vllm/issues/5590
            node_gpus[node_id].extend(int(g) for g in gids)
        for node_id in node_gpus:
            node_gpus[node_id].sort()

        all_ips = set(worker_ips + [driver_ip])
        if len(node_workers) != len(all_ips):
            raise RuntimeError(f"Every node should have a unique IP address. Got {len(node_workers)}"
                               f" nodes with node ids {list(node_workers.keys())} and "
                               f"{len(all_ips)} unique IP addresses {all_ips}. Please check your"
                               " network configuration. If you set `FASTVIDEO_HOST_IP`"
                               " environment variable, make sure it is unique for each node.")

        if keep_raylet:
            # The inherited device list stays; each worker gets its ordinal in it.
            visible_by_worker = self._run_ray_workers("get_cuda_visible_devices")
            env_updates: list[dict[str, str]] = [{} for _ in node_and_gpus]
        else:
            visible_by_worker = []
            env_updates = [{
                current_platform.device_control_env_var: ",".join(map(str, node_gpus[nid]))
            } for nid, _ in node_and_gpus]

        extra_nccl = {k for k in os.environ if k.startswith("NCCL_") and k not in self.WORKER_LOCAL_NIC_ENV_VARS}
        copied_vars = get_env_vars_to_copy(
            exclude_vars=self.WORKER_SPECIFIC_ENV_VARS | self.WORKER_LOCAL_NIC_ENV_VARS,
            additional_vars=set(current_platform.additional_env_vars).union(self.ADDITIONAL_ENV_VARS, extra_nccl),
            destination="workers",
        )
        shared_env = {k: os.environ[k] for k in copied_vars if k in os.environ}
        for target in env_updates:
            target.update(shared_env)

        self._env_vars_for_all_workers = env_updates
        self._run_ray_workers("update_environment_variables", self._get_env_vars_to_be_updated())

        rendezvous_ip = get_loopback_ip() if should_use_gloo_loopback(worker_ips) else driver_ip
        init_method = get_distributed_init_method(rendezvous_ip, get_open_port())

        all_kwargs = []
        for rank, (node_id, _) in enumerate(node_and_gpus):
            local_idx = node_workers[node_id].index(rank)
            if keep_raylet:
                local_idx = ray_worker_device_ordinal(node_gpus[node_id], local_idx, visible_by_worker[rank])
            all_kwargs.append({
                "fastvideo_args": self.fastvideo_args,
                "local_rank": local_idx,
                "rank": rank,
                "distributed_init_method": init_method,
            })
        self._run_ray_workers("init_worker", all_kwargs)
        self._run_ray_workers("init_device")

        # Rank 0 of each TP group EXCEPT global rank 0; these broadcast to the rest (non_driver_workers).
        self.tp_driver_workers: list[RayWorkerWrapper] = []
        self.non_driver_workers: list[RayWorkerWrapper] = []
        for idx, worker in enumerate(self.workers):
            # The driver worker is rank 0 and not in self.workers.
            if (idx + 1) % self.fastvideo_args.tp_size == 0:
                self.tp_driver_workers.append(worker)
            else:
                self.non_driver_workers.append(worker)

    def _setup_h3_encoder_split(self, sorted_worker_ips: list[str]) -> None:
        """Reserve the leading encoder nodes' workers and stamp the count onto the args.

        ``sorted_worker_ips`` must keep the workers of one node contiguous: the
        first ``h3_encoder_nodes`` distinct IPs form the encoder group (ranks
        ``0..n-1``). Multi-GPU nodes contribute all of their workers.
        """
        args = self.fastvideo_args
        # ``_fold_h3_encoder_split_env`` already normalized 0/unset to 1.
        enc_nodes = int(args.h3_encoder_nodes)
        unique_ips = list(dict.fromkeys(sorted_worker_ips))
        if len(unique_ips) < enc_nodes + 1:
            raise RuntimeError(f"MiniMax-H3 encoder split needs at least {enc_nodes + 1} distinct nodes "
                               f"({enc_nodes} encoder + 1 denoise), got {len(unique_ips)}.")
        encoder_ips = set(unique_ips[:enc_nodes])
        enc_workers = sum(1 for ip in sorted_worker_ips if ip in encoder_ips)
        total_workers = len(sorted_worker_ips)
        if not 1 <= enc_workers < total_workers:
            raise RuntimeError(f"MiniMax-H3 encoder split resolved {enc_workers} encoder workers out of "
                               f"{total_workers}; need at least one denoise worker.")
        from fastvideo.fastvideo_args import h3_split_sp_error, probe_h3_attention_heads

        denoise_workers = total_workers - enc_workers
        heads = probe_h3_attention_heads(args.model_path)
        if heads and heads % denoise_workers:
            raise RuntimeError(h3_split_sp_error(heads, denoise_workers, total_workers, unit="workers"))
        args.h3_encoder_nodes = enc_nodes
        args.h3_encoder_workers = enc_workers
        logger.info(
            "MiniMax-H3 encoder split: ranks 0..%d on nodes %s run the Qwen3-VL conditioner only; ranks %d..%d "
            "run DiT/VAE with sp_size=%d",
            enc_workers - 1,
            sorted(encoder_ips),
            enc_workers,
            total_workers - 1,
            denoise_workers,
        )

    def execute_streaming_reset(self, forward_batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> dict[str, Any]:
        return self.collective_rpc(
            "execute_streaming_reset",
            kwargs={
                "forward_batch": forward_batch,
                "fastvideo_args": fastvideo_args
            },
        )[0]

    def execute_streaming_step(self, keyboard_action=None, mouse_action=None) -> ForwardBatch:
        return self.collective_rpc(
            "execute_streaming_step",
            kwargs={
                "keyboard_action": keyboard_action,
                "mouse_action": mouse_action
            },
        )[0]

    async def execute_streaming_step_async(self, keyboard_action=None, mouse_action=None) -> ForwardBatch:
        kwargs = {"keyboard_action": keyboard_action, "mouse_action": mouse_action}
        futures = [w.execute_method.remote("execute_streaming_step", **kwargs) for w in self.workers]
        responses = await asyncio.gather(*futures)
        return responses[0]

    def execute_streaming_clear(self) -> None:
        self.collective_rpc("execute_streaming_clear")

    def execute_forward(self, forward_batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        responses: list[ForwardBatch] = self.collective_rpc(
            "execute_forward",
            kwargs={
                "forward_batch": forward_batch,
                "fastvideo_args": fastvideo_args
            },
        )
        # Under the MiniMax-H3 encoder split the encoder ranks answer with a
        # stub batch; the decoded output lives on the first denoise rank.
        # The executor's own args carry h3_encoder_workers (stamped when the
        # workers were placed); fall back to the per-call args when absent.
        split_args = getattr(self, "fastvideo_args", fastvideo_args)
        src = int(split_args.h3_encoder_workers) if getattr(split_args, "h3_encoder_split", False) else 0
        chosen = responses[src]
        output = chosen.output.cpu()
        logging_info = chosen.logging_info if envs.FASTVIDEO_STAGE_LOGGING.get() else None
        return ForwardBatch(
            data_type=forward_batch.data_type,
            output=output,
            logging_info=logging_info,
            extra=chosen.extra,
            trajectory_latents=chosen.trajectory_latents,
            trajectory_timesteps=chosen.trajectory_timesteps,
        )

    def set_lora_adapter(
        self,
        lora_nickname: str,
        lora_path: str | None = None,
        strength: float = 1.0,
        accumulate: bool = False,
    ) -> None:
        responses = self.collective_rpc(
            "set_lora_adapter",
            kwargs={
                "lora_nickname": lora_nickname,
                "lora_path": lora_path,
                "strength": strength,
                "accumulate": accumulate,
            },
        )
        for i, response in enumerate(responses):
            if response["status"] != "lora_adapter_set":
                raise RuntimeError(f"Worker {i} failed to set LoRA adapter to {lora_path}")

    def unmerge_lora_weights(self) -> None:
        responses = self.collective_rpc("unmerge_lora_weights", kwargs={})
        for i, response in enumerate(responses):
            if response["status"] != "lora_adapter_unmerged":
                raise RuntimeError(f"Worker {i} failed to unmerge LoRA weights")

    def merge_lora_weights(self) -> None:
        responses = self.collective_rpc("merge_lora_weights", kwargs={})
        for i, response in enumerate(responses):
            if response["status"] != "lora_adapter_merged":
                raise RuntimeError(f"Worker {i} failed to merge LoRA weights")

    def set_log_queue(self, log_queue: Queue | None) -> None:
        """Keep the driver-side queue locally.

        ``multiprocessing.Queue`` is not picklable across Ray nodes, so worker
        logs stay in the Ray session log dir instead of being forwarded.
        """
        self._log_queue = log_queue

    def clear_log_queue(self) -> None:
        self._log_queue = None

    def collective_rpc(
            self,
            method: str | Callable,
            timeout: float | None = None,
            args: tuple = (),
            kwargs: dict | None = None,
    ) -> list[Any]:
        if timeout is not None:
            raise NotImplementedError("RayDistributedExecutor.collective_rpc does not support per-call timeouts; "
                                      "omit the timeout and rely on Ray's own task failure handling instead.")
        return self._run_ray_workers(method, *args, **(kwargs or {}))

    def _run_ray_workers(self, method: str | Callable, *args, **kwargs) -> Any:
        encoded = method if isinstance(method, str) else cloudpickle.dumps(method)
        refs = [w.execute_method.remote(encoded, *args, **kwargs) for w in self.workers]
        return ray.get(refs)

    @property
    def healthy(self) -> bool:
        """Read actor state without queuing an RPC behind an active generation."""
        if not self.workers:
            return False
        try:
            from ray._private.state import actors

            return all(actors(w._actor_id.hex()).get("State") == "ALIVE" for w in self.workers)
        except Exception as err:
            logger.warning("Could not inspect Ray generation workers: %s", err)
            return False

    def shutdown(self) -> None:
        logger.info("Shutting down Ray distributed executor. If you see error log "
                    "from logging.cc regarding SIGTERM received, please ignore because "
                    "this is the expected termination process in Ray.")
        import ray

        for worker in self.workers:
            ray.kill(worker)
        self.workers = []

    def __del__(self):
        self.shutdown()
