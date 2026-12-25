# SPDX-License-Identifier: Apache-2.0
# Adapt from https://github.com/vllm-project/vllm/blob/releases/v0.11.0/vllm/executor/ray_utils.py
from collections import defaultdict
import os
import time

from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.utils import get_ip
from fastvideo.worker.worker_base import WorkerWrapperBase

logger = init_logger(__name__)
PG_WAIT_TIMEOUT = 1800

try:
    import ray
    from ray.util import placement_group_table
    from ray.util.placement_group import PlacementGroup

    try:
        from ray._private.state import available_resources_per_node
    except ImportError:
        # Ray 2.9.x doesn't expose `available_resources_per_node`
        from ray._private.state import state as _state

        available_resources_per_node = _state._available_resources_per_node

    class RayWorkerWrapper(WorkerWrapperBase):
        """Ray wrapper for fastvideo.worker.Worker, allowing Worker to be
        lazily initialized after Ray sets CUDA_VISIBLE_DEVICES."""

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)

        def get_node_ip(self) -> str:
            return get_ip()

        def get_node_and_gpu_ids(self) -> tuple[str, list[int]]:
            from fastvideo.platforms import current_platform

            ctx = ray.get_runtime_context()
            node_id = ctx.get_node_id()
            dev_key = current_platform.ray_device_key
            if not dev_key:
                raise RuntimeError("current platform %s does not support ray.", current_platform.device_name)
            return node_id, ctx.get_accelerator_ids()[dev_key]

        def get_cuda_visible_devices(self) -> str | None:
            """Return the CUDA_VISIBLE_DEVICES this actor inherited from its raylet."""
            return os.environ.get("CUDA_VISIBLE_DEVICES")

        def override_env_vars(self, vars: dict[str, str]):
            os.environ.update(vars)

    ray_import_err = None
except ImportError as exc:
    ray = None
    ray_import_err = str(exc)


def assert_ray_available() -> None:
    if ray is None:
        raise ValueError(f"Failed to import Ray: {ray_import_err}.Please install Ray with `uv pip install ray`.")


def _verify_bundles(placement_group: "PlacementGroup", fastvideo_args: FastVideoArgs, device_str: str):
    assert ray.is_initialized(), "Ray is not initialized although distributed-executor-backend is ray."
    pg_info = placement_group_table(placement_group)
    bundles = pg_info["bundles"]
    by_node: dict[str, list[dict[str, float]]] = defaultdict(list)
    for idx, node_id in pg_info["bundles_to_node_id"].items():
        by_node[node_id].append(bundles[idx])

    driver_node = ray.get_runtime_context().get_node_id()
    if driver_node not in by_node:
        raise RuntimeError(f"driver node id {driver_node} is not included in a placement group {placement_group.id}. "
                           f"Node id -> bundles {by_node}. "
                           "You don't have enough GPUs available in a current node. Check "
                           "`ray status` and `ray list nodes` to see if you have available "
                           "GPUs in a node `{driver_node_id}` before starting an FastVideo engine.")

    for node_id, node_bundles in by_node.items():
        if len(node_bundles) < fastvideo_args.tp_size:
            logger.warning(
                "tensor_parallel_size=%d is bigger than a reserved number of %ss (%d %ss) in a node %s. "
                "Tensor parallel workers can be spread out to 2+ nodes which can degrade the performance "
                "unless you have fast interconnect across nodes, like Infiniband. To resolve this issue, "
                "make sure you have more than %d GPUs available at each node.",
                fastvideo_args.tp_size,
                device_str,
                len(node_bundles),
                device_str,
                node_id,
                fastvideo_args.tp_size,
            )


def _wait_until_pg_ready(current_placement_group: "PlacementGroup"):
    specs = current_placement_group.bundle_specs
    t0 = time.time()
    ready_ref = current_placement_group.ready()
    interval = 10
    while time.time() - t0 < PG_WAIT_TIMEOUT:
        done, _ = ray.wait([ready_ref], timeout=interval)
        if done:
            break
        interval *= 2
        logger.info(
            "Waiting for creating a placement group of specs for %d seconds. specs=%s. "
            "Check `ray status` and `ray list nodes` to see if you have enough resources, "
            "and make sure the IP addresses used by ray cluster are the same as FASTVIDEO_HOST_IP "
            "environment variable specified in each node if you are running on a multi-node.",
            int(time.time() - t0),
            specs,
        )

    try:
        ray.get(ready_ref, timeout=0)
    except ray.exceptions.GetTimeoutError:
        raise ValueError(
            f"Cannot provide a placement group of placement_group_specs={specs!r} within {PG_WAIT_TIMEOUT} seconds. "
            "See `ray status` and `ray list nodes` to make sure the cluster has enough resources.") from None


def initialize_ray_cluster(fastvideo_args: FastVideoArgs, ray_address: str | None = None):
    assert_ray_available()
    from fastvideo.platforms import current_platform

    if ray.is_initialized():
        logger.info("Ray is already initialized. Skipping Ray initialization.")
    elif current_platform.is_rocm() or current_platform.is_xpu():
        # Try to connect existing ray instance and create a new one if not found
        try:
            ray.init("auto")
        except ConnectionError:
            logger.warning(
                "No existing RAY instance detected. A new instance will be launched with current node resources.")
            ray.init(address=ray_address, num_gpus=fastvideo_args.num_gpus, runtime_env=fastvideo_args.ray_runtime_env)
    else:
        ray.init(address=ray_address, runtime_env=fastvideo_args.ray_runtime_env)

    device_str = current_platform.ray_device_key
    if not device_str:
        raise ValueError(f"current platform {current_platform.device_name} does not support ray.")

    pg = fastvideo_args.ray_placement_group or ray.util.get_current_placement_group()
    if pg:
        logger.info("Using the existing placement group")
        device_bundles = 0
        for bundle in pg.bundle_specs:
            count = bundle.get(device_str, 0)
            if count > 1:
                raise ValueError(f"Placement group bundle cannot have more than 1 {device_str}.")
            if count:
                device_bundles += 1
        if fastvideo_args.num_gpus > device_bundles:
            raise ValueError(
                f"The number of required {device_str}s exceeds the total number of available {device_str}s "
                f"in the placement group. Required number of devices: {fastvideo_args.num_gpus}. "
                f"Total number of devices: {device_bundles}.")
    else:
        logger.info("No current placement group found. Creating a new placement group.")
        cluster_devs = ray.cluster_resources().get(device_str, 0)
        # Only warn here: the user may still be creating the placement group
        # or waiting for the cluster to become ready.
        if fastvideo_args.num_gpus > cluster_devs:
            logger.warning(
                "The number of required %ss exceeds the total number of available %ss in the placement group.",
                device_str,
                device_str,
            )

        specs: list[dict[str, float]] = [{device_str: 1.0} for _ in range(fastvideo_args.num_gpus)]
        # FastVideo engine is also a worker to execute model with an accelerator,
        # so the current node must have at least one device.
        current_ip = get_ip()
        node_id = ray.get_runtime_context().get_node_id()
        node_res = available_resources_per_node()[node_id]
        if node_res.get(device_str, 0) < 1:
            raise ValueError(
                f"Current node has no {device_str} available. current_node_resource={node_res!r}. "
                f"FastVideo engine cannot start without {device_str}. Make sure you have at least 1 {device_str} "
                f"available in a node current_node_id={node_id!r} current_ip={current_ip!r}.")
        # This way, at least one bundle is required to be created in the current node.
        specs[0][f"node:{current_ip}"] = 0.001

        pg = ray.util.placement_group(specs, strategy="PACK")
        _wait_until_pg_ready(pg)

    assert pg is not None
    _verify_bundles(pg, fastvideo_args, device_str)
    fastvideo_args.ray_placement_group = pg


def is_in_ray_actor():
    try:
        import ray

        return ray.is_initialized() and ray.get_runtime_context().get_actor_id() is not None
    except ImportError:
        return False
