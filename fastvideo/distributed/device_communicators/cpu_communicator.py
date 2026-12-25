# SPDX-License-Identifier: Apache-2.0
# Adapted from: https://github.com/vllm-project/vllm/blob/main/vllm/distributed/device_communicators/cpu_communicator.py
import os

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup, ReduceOp

from fastvideo.distributed.device_communicators.base_device_communicator import DeviceCommunicatorBase
from fastvideo.platforms.interface import CpuArchEnum


class CpuCommunicator(DeviceCommunicatorBase):

    def __init__(
        self,
        cpu_group: ProcessGroup,
        device: torch.device | None = None,
        device_group: ProcessGroup | None = None,
        unique_name: str = "",
    ):
        super().__init__(cpu_group, device, device_group, unique_name)
        self.dist_module = dist

        from fastvideo.platforms import current_platform

        if (current_platform.get_cpu_architecture() == CpuArchEnum.X86 and hasattr(torch.ops._C, "init_shm_manager")
                and unique_name.startswith("tp")):
            self.dist_module = _CPUSHMDistributed(self)  # type: ignore[assignment]

    def all_reduce(self, input_: torch.Tensor, op: dist.ReduceOp | None = ReduceOp.SUM) -> torch.Tensor:
        self.dist_module.all_reduce(input_, group=self.device_group, op=op)
        return input_

    def gather(self, input_: torch.Tensor, dst: int = 0, dim: int = -1) -> torch.Tensor | None:
        """
        NOTE: We assume that the input tensor is on the same device across
        all the ranks.
        NOTE: `dst` is the local rank of the destination rank.
        """
        ndim = input_.dim()
        assert -ndim <= dim < ndim, f"Invalid dim ({dim}) for input tensor with shape {input_.size()}"
        axis = dim + ndim if dim < 0 else dim
        is_dst = self.rank_in_group == dst
        bufs = [torch.empty_like(input_) for _ in range(self.world_size)] if is_dst else None
        self.dist_module.gather(input_, bufs, dst=self.ranks[dst], group=self.device_group)
        return torch.cat(bufs, dim=axis) if is_dst and bufs is not None else None

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        axis = dim + input_.dim() if dim < 0 else dim
        shape = input_.size()
        # NOTE: we have to use concat-style all-gather here,
        # stack-style all-gather has compatibility issues with
        # torch.compile . see https://github.com/pytorch/pytorch/issues/138795
        gathered = torch.empty((shape[0] * self.world_size, *shape[1:]), dtype=input_.dtype, device=input_.device)
        self.dist_module.all_gather_into_tensor(gathered, input_, group=self.device_group)
        target_shape = (*shape[:axis], self.world_size * shape[axis], *shape[axis + 1:])
        return gathered.reshape((self.world_size, *shape)).movedim(0, axis).reshape(target_shape)


class _CPUSHMDistributed:

    def __init__(self, communicator: CpuCommunicator):
        self.communicator = communicator
        ranks_tag = "-".join(str(r) for r in communicator.ranks)
        self.group_name = f"{os.environ['VLLM_DIST_IDENT']}-{communicator.unique_name}-[{ranks_tag}]-cpushm"
        self.handle = self._init_cpu_shm()

    def _init_cpu_shm(self) -> int:
        handle = torch.ops._C.init_shm_manager(self.group_name, self.communicator.world_size, self.communicator.rank)
        dist.barrier(self.communicator.device_group)
        torch.ops._C.join_shm_manager(handle, self.group_name)
        dist.barrier(self.communicator.device_group)
        return int(handle)

    def all_reduce(self, input: torch.Tensor, group: ProcessGroup | None = None) -> None:
        torch.ops._C.shm_allreduce(self.handle, input)

    def gather(
        self,
        input: torch.Tensor,
        gather_list: list[torch.Tensor] | None,
        dst: int = -1,
        group: ProcessGroup | None = None,
    ) -> None:
        # Note: different from the torch gather, here we use local dst rank.
        torch.ops._C.shm_gather(self.handle, input, gather_list, dist.get_group_rank(group, dst))

    def all_gather_into_tensor(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        group: ProcessGroup | None = None,
    ) -> None:
        torch.ops._C.shm_all_gather(self.handle, input, output)
