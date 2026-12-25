# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

import torch
import torch.distributed as dist

from fastvideo.distributed.async_collectives import PeerSlices


def _valid_qkv_buffers(payload: torch.Tensor, scale: torch.Tensor) -> bool:
    return (
        payload.ndim == 6
        and payload.shape[1:3] == (2, 3)
        and payload.shape[-1] == 128
        and payload.is_cuda
        and payload.is_contiguous()
        and payload.dtype == torch.float8_e4m3fn
        and scale.shape == payload.shape[:-1]
        and scale.device == payload.device
        and scale.dtype == torch.float32
        and scale.is_contiguous()
    )


class Completion:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.works: list[dist.Work] = []
        self.waited_streams: set[int] = set()
        self.ready = torch.cuda.Event()
        self.producer = torch.cuda.current_stream(device).cuda_stream

    def wait(self) -> None:
        cur = torch.cuda.current_stream(self.device)
        sid = cur.cuda_stream
        if sid in self.waited_streams:
            return
        if sid != self.producer:
            cur.wait_event(self.ready)
        for w in self.works:
            w.wait()
        self.waited_streams.add(sid)


@dataclass
class PendingInput:
    source: torch.Tensor
    remote: torch.Tensor
    rank: int
    completion: Completion

    def wait(self) -> PeerSlices:
        self.completion.wait()
        return PeerSlices(self.source[self.rank], self.remote.view(self.source.dtype), self.source, self.rank)


@dataclass
class PendingScale:
    source: torch.Tensor
    output: torch.Tensor
    completion: Completion

    def wait(self) -> torch.Tensor:
        self.completion.wait()
        return self.output


class ProjectionExchange:
    # Input shape: [head_groups, destinations=2, QKV=3, rows, heads, 128]; start(0/1/2) then packets().

    def __init__(self, payload: torch.Tensor, scale: torch.Tensor, group: dist.ProcessGroup) -> None:
        if dist.get_world_size(group) != 2 or not _valid_qkv_buffers(payload, scale):
            raise ValueError("Projection exchange requires contiguous two-rank FP8 QKV and FP32 scales")
        self.payload = payload
        self.scale = scale
        self.group = group
        self.rank = dist.get_rank(group)
        self.peer = dist.get_global_rank(group, 1 - self.rank)
        self.remote = torch.empty((payload.shape[0], *payload.shape[2:]), device=payload.device, dtype=torch.uint8)
        self.received_scale = torch.empty_like(scale)
        self.completion = Completion(payload.device)
        self.next_projection = 0

    def start(self, projection: int) -> None:
        if projection not in (0, 1, 2) or projection != self.next_projection:
            raise ValueError("Every rank must start projections in Q, K, V order")
        self.next_projection += 1
        peer_idx = 1 - self.rank
        ops: list[dist.P2POp] = []
        for idx in range(self.payload.shape[0]):
            tx_payload = self.payload[idx, peer_idx, projection].view(torch.uint8)
            rx_payload = self.remote[idx, projection]
            tx_scale = self.scale[idx, peer_idx, projection]
            rx_scale = self.received_scale[idx, peer_idx, projection]
            ops.extend(
                (
                    dist.P2POp(dist.irecv, rx_payload, self.peer, self.group),
                    dist.P2POp(dist.isend, tx_payload, self.peer, self.group),
                    dist.P2POp(dist.irecv, rx_scale, self.peer, self.group),
                    dist.P2POp(dist.isend, tx_scale, self.peer, self.group),
                )
            )
        self.completion.works.extend(dist.batch_isend_irecv(ops))

    def packets(self) -> list[tuple[PendingInput, PendingScale]]:
        if self.next_projection != 3:
            raise RuntimeError("All three projection sends must start before consumption")
        self.received_scale[:, self.rank].copy_(self.scale[:, self.rank])
        self.completion.ready.record()
        return [
            (
                PendingInput(self.payload[i], self.remote[i], self.rank, self.completion),
                PendingScale(self.scale[i], self.received_scale[i], self.completion),
            )
            for i in range(self.payload.shape[0])
        ]


def completed_projection_packets(
    payload: torch.Tensor,
    scale: torch.Tensor,
    rank: int,
) -> list[tuple[PendingInput, PendingScale]]:
    if rank not in (0, 1) or not _valid_qkv_buffers(payload, scale):
        raise ValueError("Completed projection packets require two contiguous source-rank slices")
    done = Completion(payload.device)
    done.ready.record()
    peer_idx = 1 - rank
    return [
        (
            PendingInput(payload[i], payload[i, peer_idx].view(torch.uint8), rank, done),
            PendingScale(scale[i], scale[i], done),
        )
        for i in range(payload.shape[0])
    ]
