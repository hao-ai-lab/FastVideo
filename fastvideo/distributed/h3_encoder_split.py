# SPDX-License-Identifier: Apache-2.0
"""Rank layout shared by MiniMax-H3 split workers and the transformer loader."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.distributed.device_mesh import DeviceMesh

from fastvideo.distributed import get_world_group
from fastvideo.logger import init_logger

if TYPE_CHECKING:
    from fastvideo.fastvideo_args import FastVideoArgs

logger = init_logger(__name__)


def resolve_encoder_count(fastvideo_args: FastVideoArgs) -> tuple[int, str]:
    """Encoder group size plus the unit it is expressed in.

    The Ray executor stamps the placement-derived worker count onto args; other
    entrypoints fall back to the node count (one worker per node, which is the
    DGX Spark / single-GPU-per-node topology this targets).
    """
    workers = int(getattr(fastvideo_args, "h3_encoder_workers", 0) or 0)
    if workers > 0:
        return workers, "workers"
    return int(getattr(fastvideo_args, "h3_encoder_nodes", 1)), "nodes"


def denoise_start_rank(fastvideo_args: FastVideoArgs, world_size: int) -> int:
    """Number of world ranks reserved for the encoder group."""
    count, unit = resolve_encoder_count(fastvideo_args)
    if not 1 <= count < world_size:
        raise ValueError(f"MiniMax-H3 encoder split needs 1 <= encoder {unit} < world size, got "
                         f"encoder={count}, world_size={world_size}.")
    return count


def h3_denoise_device_mesh(fastvideo_args: FastVideoArgs) -> DeviceMesh:
    """FSDP mesh covering exactly the denoise ranks.

    ``init_device_mesh`` always lays a mesh over ranks ``0..numel-1``, but the
    encoder group owns the leading ranks, so the mesh is built from an explicit
    rank map. Only the denoise ranks build it: the DiT exists nowhere else, and
    the groups it creates are local to those ranks.
    """
    from fastvideo.platforms import current_platform

    world_size = get_world_group().world_size
    start = denoise_start_rank(fastvideo_args, world_size)
    device_type = "npu" if current_platform.is_npu() else "cuda"
    ranks = torch.arange(start, world_size, dtype=torch.int).view(1, -1)
    logger.info("MiniMax-H3 encoder split: FSDP mesh over denoise ranks %d..%d", start, world_size - 1)
    return DeviceMesh(device_type, ranks, mesh_dim_names=("replicate", "shard"))
