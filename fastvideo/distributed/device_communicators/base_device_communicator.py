# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/distributed/device_communicators/base_device_communicator.py
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed import ProcessGroup, ReduceOp


class DistributedAutograd:
    """Differentiable collectives, one ``torch.autograd.Function`` each."""

    class AllReduce(torch.autograd.Function):

        @staticmethod
        def forward(ctx: Any, group: ProcessGroup, input_: Tensor, op: dist.ReduceOp | None = None) -> Tensor:
            ctx.group = group
            ctx.op = op
            buf = input_.clone()
            dist.all_reduce(buf, group=group, op=op)
            return buf

        @staticmethod
        def backward(ctx: Any, grad_output: Tensor) -> tuple[None, Tensor, None]:
            grad = grad_output.clone()
            dist.all_reduce(grad, group=ctx.group, op=ctx.op)
            return None, grad, None

    class AllGather(torch.autograd.Function):

        @staticmethod
        def forward(ctx: Any, group: ProcessGroup, input_: Tensor, world_size: int, dim: int) -> Tensor:
            ctx.group = group
            ctx.world_size = world_size
            ctx.dim = dim
            ctx.input_shape = input_.shape

            # NCCL all_gather_into_tensor requires contiguous tensors.
            src = input_.contiguous()
            shape = src.shape
            gathered = torch.empty((shape[0] * world_size, *shape[1:]), dtype=src.dtype, device=src.device)
            dist.all_gather_into_tensor(gathered, src, group=group)
            merged_shape = (*shape[:dim], world_size * shape[dim], *shape[dim + 1:])
            return gathered.reshape((world_size, *shape)).movedim(0, dim).reshape(merged_shape)

        @staticmethod
        def backward(ctx: Any, grad_output: Tensor) -> tuple[None, Tensor, None, None]:
            d = ctx.dim
            w = ctx.world_size
            chunk = grad_output.size(d) // w
            split_shape = (*grad_output.shape[:d], w, chunk, *grad_output.shape[d + 1:])
            sharded = grad_output.reshape(split_shape).movedim(d, 0).contiguous()
            grad_in = torch.empty(ctx.input_shape, dtype=grad_output.dtype, device=grad_output.device)
            dist.reduce_scatter_tensor(grad_in, sharded, group=ctx.group)
            return None, grad_in, None, None

    class Slice(torch.autograd.Function):
        """Select this rank's chunk along ``dim``; backward all-gathers the local gradients."""

        @staticmethod
        def forward(ctx: Any, group: ProcessGroup, input_: Tensor, world_size: int, dim: int,
                    scale_grad: bool) -> Tensor:
            ctx.group = group
            ctx.world_size = world_size
            ctx.dim = dim
            ctx.scale_grad = scale_grad
            ctx.rank = dist.get_rank(group)
            if world_size == 1:
                return input_.contiguous()
            width = input_.size(dim) // world_size
            return input_.narrow(dim, ctx.rank * width, width).contiguous()

        @staticmethod
        def backward(ctx: Any, grad_output: Tensor) -> tuple[None, Tensor, None, None, None]:
            if ctx.world_size == 1:
                return None, grad_output, None, None, None
            local = grad_output.movedim(ctx.dim, 0).contiguous()
            full_shape = (local.shape[0] * ctx.world_size, *local.shape[1:])
            full = torch.empty(full_shape, dtype=local.dtype, device=local.device)
            dist.all_gather_into_tensor(full, local, group=ctx.group)
            if ctx.scale_grad:
                full = full / ctx.world_size
            return None, full.movedim(0, ctx.dim), None, None, None

    class AllToAll4D(torch.autograd.Function):
        """(scatter 2, gather 1) redistributes attention heads, (scatter 1, gather 2) the sequence."""

        @staticmethod
        def forward(
            ctx: Any,
            group: ProcessGroup,
            input_: Tensor,
            world_size: int,
            scatter_dim: int,
            gather_dim: int,
        ) -> Tensor:
            ctx.group = group
            ctx.world_size = world_size
            ctx.scatter_dim = scatter_dim
            ctx.gather_dim = gather_dim
            if world_size == 1:
                return input_
            assert input_.dim() == 4, f"input must be 4D tensor, got {input_.dim()} and shape {input_.shape}"

            if (scatter_dim, gather_dim) == (2, 1):
                bs, s_local, hn, hd = input_.shape
                h_local = hn // world_size
                send = input_.transpose(0, 2).contiguous()
                recv = torch.empty_like(send)
                dist.all_to_all_single(recv, send, group=group)
                return torch.cat(recv.split(h_local), dim=1).transpose(0, 2).contiguous()

            if (scatter_dim, gather_dim) == (1, 2):
                bs, seqlen, h_local, hd = input_.shape
                s_local = seqlen // world_size
                send = (input_.transpose(0, 2).contiguous().reshape(h_local, world_size, s_local, bs, hd).transpose(
                    0, 1).reshape(h_local * world_size, s_local, bs, hd).contiguous())
                recv = torch.empty_like(send)
                dist.all_to_all_single(recv, send, group=group)
                return recv.transpose(0, 2).contiguous()

            raise RuntimeError(f"Invalid scatter_dim={scatter_dim}, gather_dim={gather_dim}. "
                               "Only (scatter_dim=2, gather_dim=1) and (scatter_dim=1, gather_dim=2) are supported.")

        @staticmethod
        def backward(ctx: Any, grad_output: Tensor) -> tuple[None, Tensor, None, None, None]:
            if ctx.world_size == 1:
                return None, grad_output, None, None, None
            grad = DistributedAutograd.AllToAll4D.apply(ctx.group, grad_output, ctx.world_size, ctx.gather_dim,
                                                        ctx.scatter_dim)
            return None, grad, None, None, None


class DeviceCommunicatorBase:
    """Device-specific communicator with autograd support.

    It can use the `cpu_group` to initialize the communicator.
    If the device has PyTorch integration (PyTorch can recognize its
    communication backend), the `device_group` will also be given.
    """

    def __init__(
        self,
        cpu_group: ProcessGroup,
        device: torch.device | None = None,
        device_group: ProcessGroup | None = None,
        unique_name: str = "",
    ):
        self.device = device or torch.device("cpu")
        self.cpu_group = cpu_group
        self.device_group = device_group
        self.unique_name = unique_name
        self.rank = dist.get_rank(cpu_group)
        self.world_size = dist.get_world_size(cpu_group)
        self.ranks = dist.get_process_group_ranks(cpu_group)
        self.global_rank = dist.get_rank()
        self.global_world_size = dist.get_world_size()
        self.rank_in_group = dist.get_group_rank(self.cpu_group, self.global_rank)

    def all_reduce(self, input_: torch.Tensor, op: dist.ReduceOp | None = ReduceOp.SUM) -> torch.Tensor:
        return DistributedAutograd.AllReduce.apply(self.device_group, input_, op)

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        axis = dim + input_.dim() if dim < 0 else dim
        return DistributedAutograd.AllGather.apply(self.device_group, input_, self.world_size, axis)

    def slice(self, input_: torch.Tensor, dim: int = -1, *, scale_grad: bool) -> torch.Tensor:
        axis = dim + input_.dim() if dim < 0 else dim
        return DistributedAutograd.Slice.apply(self.device_group, input_, self.world_size, axis, scale_grad)

    def all_to_all_4D(self, input_: torch.Tensor, scatter_dim: int = 2, gather_dim: int = 1) -> torch.Tensor:
        return DistributedAutograd.AllToAll4D.apply(self.device_group, input_, self.world_size, scatter_dim, gather_dim)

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
        dist.gather(input_, bufs, dst=self.ranks[dst], group=self.device_group)
        return torch.cat(bufs, dim=axis) if is_dst and bufs is not None else None

    def send(self, tensor: torch.Tensor, dst: int | None = None) -> None:
        """NOTE: `dst` is the local rank of the destination rank."""
        target = (self.rank_in_group + 1) % self.world_size if dst is None else dst
        dist.send(tensor, self.ranks[target], self.device_group)

    def recv(self, size: torch.Size, dtype: torch.dtype, src: int | None = None) -> torch.Tensor:
        """NOTE: `src` is the local rank of the source rank."""
        source = (self.rank_in_group - 1) % self.world_size if src is None else src
        buf = torch.empty(size, dtype=dtype, device=self.device)
        dist.recv(buf, self.ranks[source], self.device_group)
        return buf

    def destroy(self) -> None:
        pass
