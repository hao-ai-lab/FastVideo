# SPDX-License-Identifier: Apache-2.0
# Adapted from: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/distributed/parallel_state.py

# Copyright 2023 The vLLM team.
# Adapted from
# https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/parallel_state.py
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
# Adapted from
"""FastVideo distributed state.
It takes over the control of the distributed environment from PyTorch.
The typical workflow is:

- call `init_distributed_environment` to initialize the distributed environment.
- call `initialize_model_parallel` or `ensure_model_parallel_initialized` to
 initialize the model parallel groups.

- any code dealing with the distributed stuff

- call `destroy_model_parallel` to destroy the model parallel groups.
- call `destroy_distributed_environment` to destroy the distributed environment.

If you only need to use the distributed environment without model parallelism,
 you can skip the model parallel initialization and destruction steps.
"""
import contextlib
import gc
import os
import pickle
import weakref
from collections import namedtuple
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from multiprocessing import shared_memory
from typing import Any, Optional
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed import Backend, ProcessGroup, ReduceOp

from fastvideo.distributed.device_communicators.base_device_communicator import (DeviceCommunicatorBase)
from fastvideo.distributed.device_communicators.cpu_communicator import (CpuCommunicator)
from fastvideo.distributed.utils import StatelessProcessGroup
from fastvideo.logger import init_logger

logger = init_logger(__name__)


@dataclass
class GraphCaptureContext:
    stream: torch.cuda.Stream | None


TensorMetadata = namedtuple("TensorMetadata", ["device", "dtype", "size"])


def _split_tensor_dict(tensor_dict: dict[str, torch.Tensor | Any]) -> tuple[list[tuple[str, Any]], list[torch.Tensor]]:
    """Split the tensor dictionary into two parts:
    1. A list of (key, value) pairs. If the value is a tensor, it is replaced
         by its metadata.
    2. A list of tensors.
    """
    metadata_list: list[tuple[str, Any]] = []
    tensor_list: list[torch.Tensor] = []
    for key, value in tensor_dict.items():
        if isinstance(value, torch.Tensor):
            # Note: we cannot use `value.device` here,
            # because it contains not only the device type but also the device
            # index (e.g. "cuda:0"). We only need the device type.
            # receiving side will set the device index.
            device = value.device.type
            metadata_list.append((key, TensorMetadata(device, value.dtype, value.size())))
            tensor_list.append(value)
        else:
            metadata_list.append((key, value))
    return metadata_list, tensor_list


_group_name_counter: dict[str, int] = {}


def _get_unique_name(name: str) -> str:
    """Get a unique name for the group.
    Example:
    _get_unique_name("tp") -> "tp:0"
    _get_unique_name("tp") -> "tp:1"
    """
    index = _group_name_counter.get(name, 0)
    _group_name_counter[name] = index + 1
    return f"{name}:{index}"


_groups: dict[str, Callable[[], Optional["GroupCoordinator"]]] = {}


def _register_group(group: "GroupCoordinator") -> None:
    _groups[group.unique_name] = weakref.ref(group)


def all_reduce(tensor: torch.Tensor, group_name: str) -> torch.Tensor:
    assert group_name in _groups, f"Group {group_name} is not found."
    group = _groups[group_name]()
    if group is None:
        raise ValueError(f"Group {group_name} is destroyed.")
    return group._all_reduce_out_place(tensor)


def all_reduce_fake(tensor: torch.Tensor, group_name: str) -> torch.Tensor:
    return torch.empty_like(tensor)


class GroupCoordinator:
    """
    PyTorch ProcessGroup wrapper for a group of processes.
    PyTorch ProcessGroup is bound to one specific communication backend,
        e.g. NCCL, Gloo, MPI, etc.
    GroupCoordinator takes charge of all the communication operations among
        the processes in the group. It manages both CPU and device
        communication.
    """

    # available attributes:
    rank: int  # global rank
    ranks: list[int]  # global ranks in the group
    world_size: int  # size of the group
    # difference between `local_rank` and `rank_in_group`:
    # if we have a group of size 4 across two nodes:
    # Process | Node | Rank | Local Rank | Rank in Group
    #   0     |   0  |  0   |     0      |       0
    #   1     |   0  |  1   |     1      |       1
    #   2     |   1  |  2   |     0      |       2
    #   3     |   1  |  3   |     1      |       3
    local_rank: int  # local rank used to assign devices
    rank_in_group: int  # rank inside the group
    cpu_group: ProcessGroup  # group for CPU communication
    device_group: ProcessGroup  # group for device communication
    timeout: timedelta | None  # timeout applied to this coordinator's process groups
    use_device_communicator: bool  # whether to use device communicator
    device_communicator: DeviceCommunicatorBase  # device communicator
    mq_broadcaster: Any | None  # shared memory broadcaster

    def __init__(
        self,
        group_ranks: list[list[int]],
        local_rank: int,
        torch_distributed_backend: str | Backend,
        use_device_communicator: bool,
        use_message_queue_broadcaster: bool = False,
        group_name: str | None = None,
        timeout: timedelta | None = None,
    ):
        self.unique_name = _get_unique_name(group_name or "anonymous")
        _register_group(self)

        self.rank = dist.get_rank()
        self.local_rank = local_rank
        self.timeout = timeout
        self.device_group = None
        self.cpu_group = None

        group_kwargs: dict[str, Any] = {} if timeout is None else {"timeout": timeout}
        for ranks in group_ranks:
            device_group = dist.new_group(ranks, backend=torch_distributed_backend, **group_kwargs)
            # a group with `gloo` backend, to allow direct coordination between
            # processes through the CPU.
            cpu_group = dist.new_group(ranks, backend="gloo", **group_kwargs)
            if self.rank in ranks:
                self.ranks = ranks
                self.world_size = len(ranks)
                self.rank_in_group = ranks.index(self.rank)
                self.device_group = device_group
                self.cpu_group = cpu_group
        try:
            assert self.cpu_group is not None
            assert self.device_group is not None
        except Exception as e:
            print(f"rank: {self.rank} group not found")
            raise e

        from fastvideo.platforms import current_platform

        # TODO: fix it for other platforms
        self.device = get_local_torch_device()

        self.use_device_communicator = use_device_communicator
        self.device_communicator: DeviceCommunicatorBase = None  # type: ignore
        if use_device_communicator and self.world_size > 1:
            communicator_kwargs: dict[str, Any] = {
                "cpu_group": self.cpu_group,
                "device": self.device,
                "device_group": self.device_group,
                "unique_name": self.unique_name,
            }
            if current_platform.is_cuda_alike():
                from fastvideo.distributed.device_communicators.cuda_communicator import (CudaCommunicator)
                self.device_communicator = CudaCommunicator(**communicator_kwargs)
            elif current_platform.is_npu():
                from fastvideo.distributed.device_communicators.npu_communicator import (NpuCommunicator)
                self.device_communicator = NpuCommunicator(**communicator_kwargs)
            else:
                # For MPS and CPU, use the CPU communicator
                self.device_communicator = CpuCommunicator(**communicator_kwargs)

        self.mq_broadcaster = None

        # TODO(will): check if this is needed
        # self.use_custom_op_call = current_platform.is_cuda_alike()
        self.use_custom_op_call = False

    @property
    def first_rank(self):
        """Return the global rank of the first process in the group"""
        return self.ranks[0]

    @property
    def last_rank(self):
        """Return the global rank of the last process in the group"""
        return self.ranks[-1]

    @property
    def is_first_rank(self):
        """Return whether the caller is the first process in the group"""
        return self.rank == self.first_rank

    @property
    def is_last_rank(self):
        """Return whether the caller is the last process in the group"""
        return self.rank == self.last_rank

    @property
    def next_rank(self):
        """Return the global rank of the process that follows the caller"""
        return self.ranks[(self.rank_in_group + 1) % self.world_size]

    @property
    def prev_rank(self):
        """Return the global rank of the process that precedes the caller"""
        return self.ranks[(self.rank_in_group - 1) % self.world_size]

    @contextmanager
    def graph_capture(self, graph_capture_context: GraphCaptureContext | None = None):
        # Platform-aware graph capture
        from fastvideo.platforms import current_platform

        if current_platform.is_cuda_alike():
            if graph_capture_context is None:
                graph_capture_context = GraphCaptureContext(torch.cuda.Stream())
            stream = graph_capture_context.stream

            # ensure all initialization operations complete before attempting to
            # capture the graph on another stream
            curr_stream = torch.cuda.current_stream()
            if curr_stream != stream:
                stream.wait_stream(curr_stream)

            with torch.cuda.stream(stream):
                yield graph_capture_context
        else:
            # For non-CUDA platforms (MPS, CPU), just yield a context without stream management
            yield GraphCaptureContext(None) if graph_capture_context is None else graph_capture_context

    def all_reduce(self, input_: torch.Tensor, op: dist.ReduceOp | None = ReduceOp.SUM) -> torch.Tensor:
        """
        User-facing all-reduce function before we actually call the
        all-reduce operation.

        We need this because Dynamo does not support passing an arbitrary
        object (`self` in this case) to a custom op. We need to pass the
         group name as a string, and then look up the group coordinator from
         the group name, dispatch the all-reduce operation to the group
         coordinator.

        In addition, PyTorch custom ops do not support mutation or returning
        a new tensor in the same op. So we always make the all-reduce operation
        out-of-place.
        """
        if self.world_size == 1:
            return input_

        if self.use_custom_op_call:
            return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
        return self._all_reduce_out_place(input_, op=op)

    def _all_reduce_out_place(self, input_: torch.Tensor, op: dist.ReduceOp | None = ReduceOp.SUM) -> torch.Tensor:
        return self.device_communicator.all_reduce(input_, op=op)

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if self.world_size == 1:
            return input_
        assert -input_.dim() <= dim < input_.dim(), (f"Invalid dim ({dim}) for input tensor with shape {input_.size()}")

        return self.device_communicator.all_gather(input_, dim)

    def shard(self, input_: torch.Tensor, dim: int = -1, *, scale_grad: bool) -> torch.Tensor:
        if self.world_size == 1:
            return input_
        assert -input_.dim() <= dim < input_.dim(), (f"Invalid dim ({dim}) for input tensor with shape {input_.size()}")
        return self.device_communicator.slice(input_, dim, scale_grad=scale_grad)

    def gather(self, input_: torch.Tensor, dst: int = 0, dim: int = -1) -> torch.Tensor | None:
        """
        NOTE: We assume that the input tensor is on the same device across
        all the ranks.
        NOTE: `dst` is the local rank of the destination rank.
        """
        if self.world_size == 1:
            return input_
        return self.device_communicator.gather(input_, dst, dim)

    def all_to_all_4D(self, input_: torch.Tensor, scatter_dim: int = 2, gather_dim: int = 1) -> torch.Tensor:
        if self.world_size == 1:
            return input_
        return self.device_communicator.all_to_all_4D(input_, scatter_dim, gather_dim)

    def broadcast(self, input_: torch.Tensor, src: int = 0):
        """Broadcast the input tensor.
        NOTE: `src` is the local rank of the source rank.
        """
        assert src < self.world_size, f"Invalid src rank ({src})"
        if self.world_size > 1:
            dist.broadcast(input_, src=self.ranks[src], group=self.device_group)
        return input_

    def broadcast_object(self, obj: Any | None = None, src: int = 0):
        """Broadcast the input object.
        NOTE: `src` is the local rank of the source rank.
        """
        assert src < self.world_size, f"Invalid src rank ({src})"
        if self.world_size == 1:
            return obj
        if self.mq_broadcaster is not None:
            assert src == 0, "Message queue broadcaster only supports src=0"
            return self.mq_broadcaster.broadcast_object(obj)
        is_source = self.rank_in_group == src
        obj_list = [obj if is_source else None]
        dist.broadcast_object_list(obj_list, src=self.ranks[src], group=self.cpu_group)
        return obj if is_source else obj_list[0]

    def broadcast_object_list(self, obj_list: list[Any], src: int = 0, group: ProcessGroup | None = None):
        """Broadcast the input object list.
        NOTE: `src` is the local rank of the source rank.
        """
        assert src < self.world_size, f"Invalid src rank ({src})"
        if self.world_size > 1:
            dist.broadcast_object_list(obj_list, src=self.ranks[src], group=self.device_group)
        return obj_list

    def send_object(self, obj: Any, dst: int) -> None:
        """Send the input object list to the destination rank.
        NOTE: `dst` is the local rank of the destination rank.
        """
        assert dst < self.world_size, f"Invalid dst rank ({dst})"
        assert dst != self.rank_in_group, ("Invalid destination rank. Destination rank is the same "
                                           "as the current rank.")

        # Serialize the object to a tensor; send its size, then its bytes.
        object_tensor = torch.frombuffer(pickle.dumps(obj), dtype=torch.uint8)
        size_tensor = torch.tensor([object_tensor.numel()], dtype=torch.long, device="cpu")
        dist.send(size_tensor, dst=self.ranks[dst], group=self.cpu_group)
        dist.send(object_tensor, dst=self.ranks[dst], group=self.cpu_group)

    def recv_object(self, src: int) -> Any:
        """Receive the input object list from the source rank.
        NOTE: `src` is the local rank of the source rank.
        """
        assert src < self.world_size, f"Invalid src rank ({src})"
        assert src != self.rank_in_group, ("Invalid source rank. Source rank is the same as the current rank.")

        size_tensor = torch.empty(1, dtype=torch.long, device="cpu")
        rank_size = dist.recv(size_tensor, src=self.ranks[src], group=self.cpu_group)
        object_tensor = torch.empty(int(size_tensor.item()), dtype=torch.uint8, device="cpu")
        rank_object = dist.recv(object_tensor, src=self.ranks[src], group=self.cpu_group)
        assert rank_object == rank_size, ("Received object sender rank does not match the size sender rank.")
        return pickle.loads(object_tensor.numpy().tobytes())

    def _group_for(self, tensor: torch.Tensor) -> ProcessGroup:
        """CPU tensors go through the CPU group, all others through the device group."""
        return self.cpu_group if tensor.is_cpu else self.device_group

    def broadcast_tensor_dict(self,
                              tensor_dict: dict[str, torch.Tensor | Any] | None = None,
                              src: int = 0,
                              group: ProcessGroup | None = None,
                              metadata_group: ProcessGroup | None = None) -> dict[str, torch.Tensor | Any] | None:
        """Broadcast the input tensor dictionary.
        NOTE: `src` is the local rank of the source rank.
        """
        if not dist.is_initialized() or self.world_size == 1:
            return tensor_dict
        assert src < self.world_size, f"Invalid src rank ({src})"

        # The metadata lives in CPU memory and is serialized on the CPU, so
        # `broadcast_object` uses the CPU group.
        if self.rank_in_group == src:
            assert isinstance(tensor_dict, dict), (f"Expecting a dictionary, got {type(tensor_dict)}")
            metadata_list, tensor_list = _split_tensor_dict(tensor_dict)
            self.broadcast_object(metadata_list, src=src)
        else:
            tensor_dict = {}
            tensor_list = []
            for key, value in self.broadcast_object(None, src=src):
                if isinstance(value, TensorMetadata):
                    value = torch.empty(value.size, dtype=value.dtype, device=value.device)
                    tensor_list.append(value)
                tensor_dict[key] = value

        async_handles = [
            dist.broadcast(tensor, src=self.ranks[src], group=self._group_for(tensor), async_op=True)
            for tensor in tensor_list if tensor.numel() > 0  # skip empty tensors
        ]
        for async_handle in async_handles:
            async_handle.wait()
        return tensor_dict

    def send_tensor_dict(
        self,
        tensor_dict: dict[str, torch.Tensor | Any],
        dst: int | None = None,
        all_gather_group: Optional["GroupCoordinator"] = None,
    ) -> dict[str, torch.Tensor | Any] | None:
        """Send the input tensor dictionary.
        NOTE: `dst` is the local rank of the source rank.
        """
        if not dist.is_initialized() or self.world_size == 1:
            return tensor_dict

        if dst is None:
            dst = (self.rank_in_group + 1) % self.world_size
        assert dst < self.world_size, f"Invalid dst rank ({dst})"

        assert isinstance(tensor_dict, dict), f"Expecting a dictionary, got {type(tensor_dict)}"
        metadata_list, tensor_list = _split_tensor_dict(tensor_dict)
        # The metadata lives in CPU memory and is serialized on the CPU, so
        # `send_object` uses the CPU group.
        self.send_object(metadata_list, dst=dst)
        for tensor in tensor_list:
            if tensor.numel() == 0:
                # Skip sending empty tensors.
                continue
            # send-allgather: send only a slice, then do allgather.
            if all_gather_group is not None and tensor.numel() % all_gather_group.world_size == 0:
                tensor = tensor.reshape(all_gather_group.world_size, -1)[all_gather_group.rank_in_group]
            dist.send(tensor, dst=self.ranks[dst], group=self._group_for(tensor))
        return None

    def recv_tensor_dict(
        self,
        src: int | None = None,
        all_gather_group: Optional["GroupCoordinator"] = None,
    ) -> dict[str, torch.Tensor | Any] | None:
        """Recv the input tensor dictionary.
        NOTE: `src` is the local rank of the source rank.
        """
        if not dist.is_initialized() or self.world_size == 1:
            return None

        if src is None:
            src = (self.rank_in_group - 1) % self.world_size
        assert src < self.world_size, f"Invalid src rank ({src})"

        tensor_dict: dict[str, Any] = {}
        for key, value in self.recv_object(src=src):
            if isinstance(value, TensorMetadata):
                tensor = torch.empty(value.size, dtype=value.dtype, device=value.device)
                # Skip receiving empty tensors.
                if tensor.numel() > 0:
                    # send-allgather: receive only a slice, then do allgather.
                    if all_gather_group is not None and tensor.numel() % all_gather_group.world_size == 0:
                        tensor = tensor.reshape(all_gather_group.world_size, -1)[all_gather_group.rank_in_group]
                        dist.recv(tensor, src=self.ranks[src], group=self._group_for(tensor))
                        tensor = all_gather_group.all_gather(tensor, dim=0).reshape(value.size)
                    else:
                        dist.recv(tensor, src=self.ranks[src], group=self._group_for(tensor))
                value = tensor
            tensor_dict[key] = value
        return tensor_dict

    def barrier(self) -> None:
        """Barrier synchronization among the group.
        NOTE: don't use `device_group` here! `barrier` in NCCL is
        terrible because it is internally a broadcast operation with
        secretly created GPU tensors. It is easy to mess up the current
        device. Use the CPU group instead.
        """
        dist.barrier(group=self.cpu_group)

    def send(self, tensor: torch.Tensor, dst: int | None = None) -> None:
        """Sends a tensor to the destination rank in a non-blocking way.
        NOTE: `dst` is the local rank of the destination rank.
        """
        self.device_communicator.send(tensor, dst)

    def recv(self, size: torch.Size, dtype: torch.dtype, src: int | None = None) -> torch.Tensor:
        """Receives a tensor from the source rank.
        NOTE: `src` is the local rank of the source rank.
        """
        return self.device_communicator.recv(size, dtype, src)

    def destroy(self) -> None:
        # First: communicator teardown can be collective, so it needs the
        # process groups alive.
        if self.device_communicator is not None:
            self.device_communicator.destroy()
        if self.device_group is not None:
            dist.destroy_process_group(self.device_group)
            self.device_group = None
        if self.cpu_group is not None:
            dist.destroy_process_group(self.cpu_group)
            self.cpu_group = None
        self.mq_broadcaster = None


_WORLD: GroupCoordinator | None = None
_NODE: GroupCoordinator | None = None


def _consecutive_rank_groups(world_size: int, group_size: int) -> list[list[int]]:
    return [list(range(i * group_size, (i + 1) * group_size)) for i in range(world_size // group_size)]


def _explicit_rank_groups(group_ranks: list[list[int]], world_size: int, name: str) -> list[list[int]]:
    """Copy an explicit layout (MiniMax-H3 encoder split) after checking that every rank
    appears exactly once; GroupCoordinator rejects ranks without a group."""
    flat = [rank for ranks in group_ranks for rank in ranks]
    assert sorted(flat) == list(
        range(world_size)), (f"{name} must cover world ranks 0..{world_size - 1} exactly once, got {group_ranks}")
    return [list(ranks) for ranks in group_ranks]


def get_world_group() -> GroupCoordinator:
    assert _WORLD is not None, ("world group is not initialized")
    return _WORLD


def init_world_group(
    ranks: list[int],
    local_rank: int,
    backend: str,
    timeout: timedelta | None = None,
) -> GroupCoordinator:
    return GroupCoordinator(
        group_ranks=[ranks],
        local_rank=local_rank,
        torch_distributed_backend=backend,
        use_device_communicator=True,
        group_name="world",
        timeout=timeout,
    )


def get_node_group() -> GroupCoordinator:
    assert _NODE is not None, ("node group is not initialized")
    return _NODE


def init_node_group(local_rank: int, backend: str):
    cpu_group = get_world_group().cpu_group
    node_ranks = get_same_node_ranks(cpu_group)
    node_size = len(node_ranks)
    # NOTE: assumes all nodes have the same number of GPUs.
    # Heterogeneous clusters are not supported.
    world_size = dist.get_world_size()
    assert world_size % node_size == 0, (f"World size ({world_size}) must be divisible by "
                                         f"node size ({node_size}) — heterogeneous clusters "
                                         f"are not supported.")
    global _NODE
    _NODE = init_model_parallel_group(_consecutive_rank_groups(world_size, node_size), local_rank, backend)


def init_model_parallel_group(
    group_ranks: list[list[int]],
    local_rank: int,
    backend: str,
    use_message_queue_broadcaster: bool = False,
    group_name: str | None = None,
    timeout: timedelta | None = None,
) -> GroupCoordinator:
    if timeout is None and _WORLD is not None:
        timeout = _WORLD.timeout

    return GroupCoordinator(
        group_ranks=group_ranks,
        local_rank=local_rank,
        torch_distributed_backend=backend,
        use_device_communicator=True,
        use_message_queue_broadcaster=use_message_queue_broadcaster,
        group_name=group_name,
        timeout=timeout,
    )


_TP: GroupCoordinator | None = None


def get_tp_group() -> GroupCoordinator:
    assert _TP is not None, ("tensor model parallel group is not initialized")
    return _TP


_ENABLE_CUSTOM_ALL_REDUCE = True


def set_custom_all_reduce(enable: bool):
    global _ENABLE_CUSTOM_ALL_REDUCE
    _ENABLE_CUSTOM_ALL_REDUCE = enable


def init_distributed_environment(
    world_size: int = 1,
    rank: int = 0,
    distributed_init_method: str = "env://",
    local_rank: int = 0,
    backend: str = "nccl",
    device_id: torch.device | None = None,
    timeout: timedelta | None = None,
):
    # The platform decides the backend; the ``backend`` argument is ignored.
    from fastvideo.platforms import current_platform
    if current_platform.is_cuda_alike():
        backend = "nccl"
        logger.info("Using nccl backend for CUDA platform")
    elif current_platform.is_npu():
        backend = "hccl"
        logger.info("Using hccl backend for NPU platform")
    else:
        backend = "gloo"
        logger.info("Using gloo backend for %s platform", current_platform.device_name)

    logger.debug("world_size=%d rank=%d local_rank=%d "
                 "distributed_init_method=%s backend=%s", world_size, rank, local_rank, distributed_init_method,
                 backend)
    if not dist.is_initialized():
        assert distributed_init_method is not None, ("distributed_init_method must be provided when initializing "
                                                     "distributed environment")

        init_kwargs: dict[str, Any] = {} if timeout is None else {"timeout": timeout}
        dist.init_process_group(backend=backend,
                                init_method=distributed_init_method,
                                world_size=world_size,
                                rank=rank,
                                **init_kwargs)
    # set the local rank
    # local_rank is not available in torch ProcessGroup,
    # see https://github.com/pytorch/pytorch/issues/122816
    if local_rank == -1:
        # local rank not set, this usually happens in single-node
        # setting, where we can use rank as local rank
        local_rank = int(os.environ.get("LOCAL_RANK", "0")) if distributed_init_method == "env://" else rank
    global _WORLD
    if _WORLD is None:
        _WORLD = init_world_group(list(range(dist.get_world_size())), local_rank, backend, timeout=timeout)
    else:
        assert _WORLD.world_size == dist.get_world_size(), (
            "world group already initialized with a different world size")
    # Init a group for each node
    if _NODE is None:
        init_node_group(local_rank, backend)


_SP: GroupCoordinator | None = None


def get_sp_group() -> GroupCoordinator:
    assert _SP is not None, ("sequence model parallel group is not initialized")
    return _SP


_DP: GroupCoordinator | None = None


def get_dp_group() -> GroupCoordinator:
    assert _DP is not None, ("data parallel group is not initialized")
    return _DP


def initialize_model_parallel(
    tensor_model_parallel_size: int = 1,
    sequence_model_parallel_size: int = 1,
    data_parallel_size: int = 1,
    backend: str | None = None,
    sp_group_ranks: list[list[int]] | None = None,
    dp_group_ranks: list[list[int]] | None = None,
) -> None:
    """
    Initialize model parallel groups.

    Arguments:
        tensor_model_parallel_size: number of GPUs used for tensor model
            parallelism (used for language encoder).
        sequence_model_parallel_size: number of GPUs used for sequence model
            parallelism (used for DiT).
        sp_group_ranks: explicit SP group layout, overriding the default
            consecutive-rank groups (MiniMax-H3 encoder split: encoder ranks
            hold singletons and the denoise ranks form one group). Every rank
            must still belong to exactly one group.
        dp_group_ranks: explicit DP group layout, same contract.
    """
    global _TP, _SP, _DP
    assert _WORLD is not None, "world group is not initialized, please call init_distributed_environment first"
    world_size: int = get_world_size()
    local_rank = get_world_group().local_rank
    backend = backend or dist.get_backend(get_world_group().device_group)
    assert world_size >= tensor_model_parallel_size, f"world_size({world_size}) must be greater than or equal to tensor_model_parallel_size({tensor_model_parallel_size})"
    group_ranks = _consecutive_rank_groups(world_size, tensor_model_parallel_size)
    assert _TP is None, ("tensor model parallel group is already initialized")
    # message queue broadcaster is only used in tensor model parallel group
    _TP = init_model_parallel_group(group_ranks,
                                    local_rank,
                                    backend,
                                    use_message_queue_broadcaster=True,
                                    group_name="tp")

    # Since SP is incompatible with TP and PP, its default groups are consecutive ranks.
    group_ranks = _consecutive_rank_groups(world_size, sequence_model_parallel_size)
    assert _SP is None, ("sequence model parallel group is already initialized")
    if sp_group_ranks is not None:
        group_ranks = _explicit_rank_groups(sp_group_ranks, world_size, "sp_group_ranks")
    _SP = init_model_parallel_group(group_ranks, local_rank, backend, group_name="sp")

    # The default data parallel groups stride over the SP groups.
    assert _DP is None, ("data parallel group is already initialized")
    if dp_group_ranks is not None:
        group_ranks = _explicit_rank_groups(dp_group_ranks, world_size, "dp_group_ranks")
    else:
        group_ranks = [
            list(range(i, world_size, sequence_model_parallel_size)) for i in range(sequence_model_parallel_size)
        ]
    _DP = init_model_parallel_group(group_ranks, local_rank, backend, group_name="dp")


def get_sp_world_size() -> int:
    return get_sp_group().world_size


def get_sp_parallel_rank() -> int:
    return get_sp_group().rank_in_group


def get_world_size() -> int:
    return get_world_group().world_size


def get_world_rank() -> int:
    return get_world_group().rank


def get_dp_world_size() -> int:
    return get_dp_group().world_size


def get_dp_rank() -> int:
    return get_dp_group().rank_in_group


def get_local_torch_device() -> torch.device:
    """Return the torch device for the current rank."""
    from fastvideo.platforms import current_platform
    if current_platform.is_npu():
        return torch.device(f"npu:{int(os.environ.get('LOCAL_RANK', '0'))}")
    if current_platform.is_cuda_alike() or current_platform.is_cuda():
        return torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}")
    return torch.device("mps")


def maybe_init_distributed_environment_and_model_parallel(tp_size: int,
                                                          sp_size: int,
                                                          distributed_init_method: str = "env://",
                                                          timeout: timedelta | None = None,
                                                          sp_group_ranks: list[list[int]] | None = None,
                                                          dp_group_ranks: list[list[int]] | None = None):
    if _WORLD is not None and model_parallel_is_initialized():
        # make sure the tp and sp sizes are correct
        assert get_tp_world_size(
        ) == tp_size, f"You are trying to initialize model parallel groups with size {tp_size}, but they are already initialized with size {get_tp_world_size()}"
        assert get_sp_world_size(
        ) == sp_size, f"You are trying to initialize model parallel groups with size {sp_size}, but they are already initialized with size {get_sp_world_size()}"
        return
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    device = get_local_torch_device()
    logger.info("Initializing distributed environment with world_size=%d, device=%s",
                world_size,
                device,
                local_main_process_only=False)

    init_distributed_environment(world_size=world_size,
                                 rank=rank,
                                 local_rank=local_rank,
                                 distributed_init_method=distributed_init_method,
                                 device_id=device,
                                 timeout=timeout)
    initialize_model_parallel(tensor_model_parallel_size=tp_size,
                              sequence_model_parallel_size=sp_size,
                              sp_group_ranks=sp_group_ranks,
                              dp_group_ranks=dp_group_ranks)

    # set device if we're on a CUDA/NPU platform
    from fastvideo.platforms import current_platform
    if current_platform.is_cuda_alike() or current_platform.is_npu():
        device = torch.device(f"{current_platform.device_type}:{local_rank}")
        current_platform.get_torch_device().set_device(device)


def model_parallel_is_initialized() -> bool:
    """Check if tensor, sequence parallel groups are initialized."""
    return _TP is not None and _SP is not None and _DP is not None


_TP_STATE_PATCHED = False


@contextmanager
def patch_tensor_parallel_group(tp_group: GroupCoordinator):
    """Patch the tp group temporarily until this function ends.

    This method is for draft workers of speculative decoding to run draft model
    with different tp degree from that of target model workers.
    """
    global _TP, _TP_STATE_PATCHED
    assert not _TP_STATE_PATCHED, "Should not call when it's already patched"

    _TP_STATE_PATCHED = True
    old_tp_group = get_tp_group()
    _TP = tp_group
    try:
        yield
    finally:
        # restore the original state
        _TP_STATE_PATCHED = False
        _TP = old_tp_group


def get_tp_world_size() -> int:
    return get_tp_group().world_size


def get_tp_rank() -> int:
    return get_tp_group().rank_in_group


def destroy_model_parallel() -> None:
    """Set the groups to none and destroy them."""
    global _TP, _SP, _DP, _NODE
    if _TP:
        _TP.destroy()
    _TP = None
    if _SP:
        _SP.destroy()
    _SP = None
    if _DP:
        _DP.destroy()
    _DP = None
    if _NODE:
        _NODE.destroy()
    _NODE = None


def destroy_distributed_environment() -> None:
    global _WORLD
    if _WORLD:
        _WORLD.destroy()
    _WORLD = None
    if dist.is_initialized():
        dist.destroy_process_group()


def cleanup_dist_env_and_memory(shutdown_ray: bool = False):
    destroy_model_parallel()
    destroy_distributed_environment()
    with contextlib.suppress(AssertionError):
        dist.destroy_process_group()
    if shutdown_ray:
        import ray  # Lazy import Ray
        ray.shutdown()
    # Actually free GPU memory, as the name promises. FSDP-wrapped modules sit
    # in reference cycles (module <-> FSDP state <-> hooks), so dropping the
    # last user reference does not free their parameters until a gc pass runs.
    # Without this, back-to-back model-load tests in one pytest session OOM.
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_same_node_ranks(pg: ProcessGroup | StatelessProcessGroup, source_rank: int = 0) -> list[int]:
    """Return the global ranks that share ``source_rank``'s node.

    This is a collective operation that tests if processes are attached to the
    same memory system (shared access to shared memory). ``source_rank`` is a
    rank inside ``pg``.
    """
    if isinstance(pg, ProcessGroup):
        assert dist.get_backend(pg) != dist.Backend.NCCL, (
            "get_same_node_ranks should be tested with a non-NCCL group.")
        # ``rank`` is local to the group, ``ranks`` are global
        rank = dist.get_rank(group=pg)
        world_size = dist.get_world_size(group=pg)
        ranks = dist.get_process_group_ranks(pg)
    else:
        rank = pg.rank
        world_size = pg.world_size
        ranks = list(range(world_size))

    def broadcast_name(name: str | None) -> Any:
        if not isinstance(pg, ProcessGroup):
            return pg.broadcast_obj(name, src=source_rank)
        names = [name]
        dist.broadcast_object_list(names, src=ranks[source_rank], group=pg)
        return names[0]

    # local tensor in each process to store the result
    is_in_the_same_node = torch.zeros(world_size, dtype=torch.int32)

    magic_message = b"magic_message"
    shm = None

    try:
        with contextlib.suppress(OSError):
            if rank == source_rank:
                # create a shared memory segment
                shm = shared_memory.SharedMemory(create=True, size=128)
                shm.buf[:len(magic_message)] = magic_message
                broadcast_name(shm.name)
                is_in_the_same_node[rank] = 1
            else:
                # try to open the shared memory segment
                name = broadcast_name(None)
                # fix to https://stackoverflow.com/q/62748654/9191338
                # Python incorrectly tracks shared memory even if it is not
                # created by the process. The following patch is a workaround.
                with patch("multiprocessing.resource_tracker.register", lambda *args, **kwargs: None):
                    shm = shared_memory.SharedMemory(name=name)
                if shm.buf[:len(magic_message)] == magic_message:
                    is_in_the_same_node[rank] = 1
    except Exception as e:
        logger.error("Error ignored in get_same_node_ranks: %s", e)
    finally:
        if shm:
            shm.close()

    if isinstance(pg, ProcessGroup):
        dist.barrier(group=pg)
    else:
        pg.barrier()

    # clean up the shared memory segment
    with contextlib.suppress(OSError):
        if rank == source_rank and shm:
            shm.unlink()

    if isinstance(pg, ProcessGroup):
        dist.all_reduce(is_in_the_same_node, group=pg)
        aggregated_data = is_in_the_same_node
    else:
        aggregated_data = torch.zeros_like(is_in_the_same_node)
        for i in range(world_size):
            aggregated_data += pg.broadcast_obj(is_in_the_same_node, src=i)

    return [ranks[i] for i, x in enumerate(aggregated_data.tolist()) if x == 1]


def is_the_same_node_as(pg: ProcessGroup | StatelessProcessGroup, source_rank: int = 0) -> list[int]:
    """Deprecated alias for ``get_same_node_ranks``.

    NOTE: PR #572 changed the return value from ``list[bool]`` (a per-rank
    boolean mask) to ``list[int]`` (global rank IDs that share the same node as
    ``source_rank``). Callers that treated the result as a boolean mask must
    update.
    """
    return get_same_node_ranks(pg, source_rank)


def _initialize_parallel_group(kind: str, size_name: str, size: int, backend: str | None, group_name_suffix: str,
                               use_message_queue_broadcaster: bool) -> GroupCoordinator:
    assert dist.is_initialized()
    world_size: int = dist.get_world_size()
    backend = backend or dist.get_backend(get_world_group().device_group)
    assert world_size % size == 0, f"World size ({world_size}) must be divisible by {size_name} ({size})"
    return init_model_parallel_group(_consecutive_rank_groups(world_size, size),
                                     get_world_group().local_rank,
                                     backend,
                                     use_message_queue_broadcaster=use_message_queue_broadcaster,
                                     group_name=f"{kind}_{group_name_suffix}" if group_name_suffix else kind)


def initialize_tensor_parallel_group(tensor_model_parallel_size: int = 1,
                                     backend: str | None = None,
                                     group_name_suffix: str = "") -> GroupCoordinator:
    """Initialize a tensor parallel group for a specific model.

    It allows different models to use different tensor parallelism
    configurations: run a model under ``patch_tensor_parallel_group(group)`` to
    use the returned group.

    Arguments:
        tensor_model_parallel_size: number of GPUs used for tensor model parallelism.
        backend: communication backend to use.
        group_name_suffix: optional suffix to make the group name unique.
    """
    return _initialize_parallel_group("tp", "tensor_model_parallel_size", tensor_model_parallel_size, backend,
                                      group_name_suffix, True)


def initialize_sequence_parallel_group(sequence_model_parallel_size: int = 1,
                                       backend: str | None = None,
                                       group_name_suffix: str = "") -> GroupCoordinator:
    """Initialize a sequence parallel group for a specific model.

    It allows different models to use different sequence parallelism
    configurations.

    Arguments:
        sequence_model_parallel_size: number of GPUs used for sequence model parallelism.
        backend: communication backend to use.
        group_name_suffix: optional suffix to make the group name unique.
    """
    return _initialize_parallel_group("sp", "sequence_model_parallel_size", sequence_model_parallel_size, backend,
                                      group_name_suffix, False)
