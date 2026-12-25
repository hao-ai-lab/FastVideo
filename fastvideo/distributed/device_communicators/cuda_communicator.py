# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/distributed/device_communicators/cuda_communicator.py
import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from fastvideo.distributed.device_communicators.base_device_communicator import DeviceCommunicatorBase
from fastvideo.distributed.device_communicators.ulysses_a2a import maybe_create_helper


class CudaCommunicator(DeviceCommunicatorBase):

    def __init__(
        self,
        cpu_group: ProcessGroup,
        device: torch.device | None = None,
        device_group: ProcessGroup | None = None,
        unique_name: str = "",
    ):
        super().__init__(cpu_group, device, device_group, unique_name)

        from fastvideo.distributed.device_communicators.pynccl import PyNcclCommunicator

        self.pynccl_comm: PyNcclCommunicator | None = (PyNcclCommunicator(group=self.cpu_group, device=self.device)
                                                       if self.world_size > 1 else None)
        # Capability is agreed once; the persistent window arms on first use.
        self.ulysses_a2a = maybe_create_helper(self.cpu_group, self.device_group, self.world_size, self.device,
                                               self.pynccl_comm)

    def all_reduce(self, input_: torch.Tensor, op: dist.ReduceOp | None = None):
        comm = self.pynccl_comm
        assert comm is not None
        result = comm.all_reduce(input_, op=op)
        if result is None:
            # fall back to the default all-reduce using PyTorch.
            # this usually happens during testing.
            # when we run the model, allreduce only happens for the TP
            # group, where we always have either custom allreduce or pynccl.
            result = input_.clone()
            dist.all_reduce(result, group=self.device_group, op=op)
        return result

    def all_to_all_4D(self, input_: torch.Tensor, scatter_dim: int = 2, gather_dim: int = 1) -> torch.Tensor:
        if self.ulysses_a2a is not None:
            fused = self.ulysses_a2a.try_all_to_all_4D(input_, scatter_dim, gather_dim)
            if fused is not None:
                return fused
        return super().all_to_all_4D(input_, scatter_dim, gather_dim)

    def send(self, tensor: torch.Tensor, dst: int | None = None) -> None:
        """NOTE: `dst` is the local rank of the destination rank."""
        target = (self.rank_in_group + 1) % self.world_size if dst is None else dst
        comm = self.pynccl_comm
        if comm is not None and not comm.disabled:
            comm.send(tensor, target)
        else:
            dist.send(tensor, self.ranks[target], self.device_group)

    def recv(self, size: torch.Size, dtype: torch.dtype, src: int | None = None) -> torch.Tensor:
        """NOTE: `src` is the local rank of the source rank."""
        source = (self.rank_in_group - 1) % self.world_size if src is None else src
        buf = torch.empty(size, dtype=dtype, device=self.device)
        comm = self.pynccl_comm
        if comm is not None and not comm.disabled:
            comm.recv(buf, source)
        else:
            dist.recv(buf, self.ranks[source], self.device_group)
        return buf

    def destroy(self) -> None:
        if self.ulysses_a2a is not None:
            # Close before clearing pynccl_comm because teardown uses the NCCL communicator.
            self.ulysses_a2a.close()
            self.ulysses_a2a = None
        self.pynccl_comm = None
