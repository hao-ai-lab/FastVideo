import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from fastvideo.distributed.device_communicators.base_device_communicator import DeviceCommunicatorBase


class NpuCommunicator(DeviceCommunicatorBase):

    def __init__(
        self,
        cpu_group: ProcessGroup,
        device: torch.device | None = None,
        device_group: ProcessGroup | None = None,
        unique_name: str = "",
    ):
        super().__init__(cpu_group, device, device_group, unique_name)

        from fastvideo.distributed.device_communicators.pyhccl import PyHcclCommunicator

        self.pyhccl_comm: PyHcclCommunicator | None = (PyHcclCommunicator(group=self.cpu_group, device=self.device)
                                                       if self.world_size > 1 else None)

    def all_reduce(self, input_: torch.Tensor, op: dist.ReduceOp | None = None):
        comm = self.pyhccl_comm
        assert comm is not None, "pyhccl_comm should not be None"
        result = comm.all_reduce(input_, op=op)
        if result is None:
            result = input_.clone()
            dist.all_reduce(result, group=self.device_group, op=op)
        return result

    def send(self, tensor: torch.Tensor, dst: int | None = None) -> None:
        target = (self.rank_in_group + 1) % self.world_size if dst is None else dst
        comm = self.pyhccl_comm
        if comm is not None and not comm.disabled:
            comm.send(tensor, target)  # type: ignore[attr-defined]
        else:
            dist.send(tensor, self.ranks[target], self.device_group)

    def recv(self, size: torch.Size, dtype: torch.dtype, src: int | None = None) -> torch.Tensor:
        source = (self.rank_in_group - 1) % self.world_size if src is None else src
        buf = torch.empty(size, dtype=dtype, device=self.device)
        comm = self.pyhccl_comm
        if comm is not None and not comm.disabled:
            comm.recv(buf, source)  # type: ignore[attr-defined]
        else:
            dist.recv(buf, self.ranks[source], self.device_group)
        return buf

    def destroy(self) -> None:
        self.pyhccl_comm = None
