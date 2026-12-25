# SPDX-License-Identifier: Apache-2.0
import math
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F


@dataclass
class PendingTensor:
    output: torch.Tensor
    source: torch.Tensor
    work: dist.Work
    logical_shape: torch.Size | None = None

    def wait(self) -> torch.Tensor:
        self.work.wait()
        if self.logical_shape is None:
            return self.output
        per_peer = math.prod(self.logical_shape) // self.output.shape[0]
        return self.output[:, :per_peer].contiguous().view(self.logical_shape)


def all_to_all_tensor_async(
    source: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    align_bytes: int = 1,
) -> PendingTensor:
    logical: torch.Size | None = None
    payload = source
    if align_bytes > 1:
        elem_bytes = payload.element_size()
        if align_bytes % elem_bytes != 0:
            raise ValueError("Collective alignment must be a multiple of the element size")
        world = dist.get_world_size(group)
        if payload.numel() % world != 0:
            raise ValueError("Equal all-to-all slices require a tensor divisible by the group size")
        per_peer = payload.numel() // world
        stride = align_bytes // elem_bytes
        pad = (-per_peer) % stride
        if pad:
            logical = payload.shape
            payload = F.pad(payload.reshape(world, per_peer), (0, pad))
    recv = torch.empty_like(payload)
    work = dist.all_to_all_single(recv, payload, group=group, async_op=True)
    assert work is not None
    return PendingTensor(recv, payload, work, logical)


def all_gather_tensor_async(source: torch.Tensor, group: dist.ProcessGroup, world: int) -> PendingTensor:
    recv = torch.empty((world, *source.shape), device=source.device, dtype=source.dtype)
    work = dist.all_gather_into_tensor(recv, source, group=group, async_op=True)
    assert work is not None
    return PendingTensor(recv, source, work)


@dataclass
class PeerSlices:
    local: torch.Tensor
    remote: torch.Tensor
    template: torch.Tensor
    rank: int

    def materialize(self) -> torch.Tensor:
        ordered = (self.local, self.remote) if self.rank == 0 else (self.remote, self.local)
        return torch.stack([s.view(torch.uint8) for s in ordered]).view(self.template.dtype)


@dataclass
class PendingPeerSlices:
    source: torch.Tensor
    remote: torch.Tensor
    rank: int
    works: list[dist.Work]

    def wait(self) -> PeerSlices:
        for w in self.works:
            w.wait()
        return PeerSlices(self.source[self.rank], self.remote.view(self.source.dtype), self.source, self.rank)


def exchange_peer_tensor_async(source: torch.Tensor, group: dist.ProcessGroup) -> PendingPeerSlices:
    if dist.get_world_size(group) != 2 or source.shape[0] != 2 or not source.is_contiguous():
        raise ValueError("Peer-slice exchange requires two contiguous destination slices")
    rank = dist.get_rank(group)
    peer_rank = dist.get_global_rank(group, 1 - rank)
    tx = source[1 - rank].view(torch.uint8)
    rx = torch.empty_like(tx)
    ops = [
        dist.P2POp(dist.irecv, rx, peer_rank, group),
        dist.P2POp(dist.isend, tx, peer_rank, group),
    ]
    return PendingPeerSlices(source, rx, rank, dist.batch_isend_irecv(ops))
