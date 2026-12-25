# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch
from torch.distributed.device_mesh import DeviceMesh

from fastvideo.distributed import get_local_torch_device, get_world_group
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch

logger = init_logger(__name__)

H3_ENCODER_MODULE_NAMES = frozenset({"text_encoder", "tokenizer", "processor", "scheduler", "audio_scheduler"})
H3_DENOISE_MODULE_NAMES = frozenset({"tokenizer", "processor", "vae", "audio_vae", "transformer", "scheduler", "audio_scheduler"})
_STR_TO_DTYPE = {"torch.bfloat16": torch.bfloat16, "torch.float16": torch.float16, "torch.float32": torch.float32}


def h3_encoder_split_enabled(fastvideo_args: FastVideoArgs | None) -> bool:
    return bool(getattr(fastvideo_args, "h3_encoder_split", False))


def _enc_count_unit(args):
    w = int(getattr(args, "h3_encoder_workers", 0) or 0)
    return (w, "workers") if w > 0 else (int(getattr(args, "h3_encoder_nodes", 1)), "nodes")


def h3_encoder_worker_count(fastvideo_args: FastVideoArgs) -> int:
    ws = get_world_group().world_size
    n_enc, unit = _enc_count_unit(fastvideo_args)
    if not (1 <= n_enc < ws):
        raise ValueError(f"MiniMax-H3 encoder split needs 1 <= encoder {unit} < world size, got encoder={n_enc}, world_size={ws}.")
    return n_enc


def h3_is_encoder_worker(fastvideo_args: FastVideoArgs) -> bool:
    return get_world_group().rank < h3_encoder_worker_count(fastvideo_args)


def h3_is_primary_encoder_worker(fastvideo_args: FastVideoArgs) -> bool:
    return get_world_group().rank == 0


def h3_output_worker_rank(fastvideo_args: FastVideoArgs) -> int:
    return h3_encoder_worker_count(fastvideo_args) if h3_encoder_split_enabled(fastvideo_args) else get_world_group().first_rank


def h3_is_output_worker(fastvideo_args: FastVideoArgs) -> bool:
    return get_world_group().rank == h3_output_worker_rank(fastvideo_args)


def h3_prepare_split_worker_parallelism(
    fastvideo_args: FastVideoArgs, rank: int, world_size: int
) -> tuple[int, list[list[int]], list[list[int]]]:
    if fastvideo_args.distributed_executor_backend != "ray":
        raise ValueError("MiniMax-H3 encoder split (h3_encoder_split) requires distributed_executor_backend='ray'.")
    n_enc, unit = _enc_count_unit(fastvideo_args)
    if not (1 <= n_enc < world_size):
        raise ValueError(f"MiniMax-H3 encoder split needs 1 <= encoder {unit} < num_gpus, got encoder={n_enc}, world={world_size}.")
    n_den = world_size - n_enc
    tp = max(1, int(getattr(fastvideo_args, "tp_size", 1) or 1))
    if tp > 1 and (n_enc % tp or n_den % tp):
        raise ValueError(
            f"MiniMax-H3 encoder split: the encoder ({n_enc}) and denoise ({n_den}) group sizes must both be multiples of tp_size ({tp})."
        )
    from fastvideo.fastvideo_args import h3_split_sp_error, probe_h3_attention_heads

    heads = probe_h3_attention_heads(fastvideo_args.model_path)
    if heads and heads % n_den:
        raise ValueError(h3_split_sp_error(heads, n_den, world_size, unit))

    is_enc = rank < n_enc
    sp = 1 if is_enc else n_den
    if not is_enc and int(getattr(fastvideo_args, "h3_sequential_load", False) or False):
        logger.info("MiniMax-H3 encoder split: sequential module load is redundant on denoise ranks and stays off")

    sp_groups = [[r] for r in range(n_enc)] + [list(range(n_enc, world_size))]
    dp_groups = [[r] for r in range(world_size)]
    fastvideo_args.sp_size, fastvideo_args.h3_encoder_workers = sp, n_enc
    fastvideo_args.hsdp_shard_dim, fastvideo_args.hsdp_replicate_dim = n_den, 1
    logger.info(
        "MiniMax-H3 split: rank %d is an %s worker (sp_size=%d, denoise ranks %d..%d)",
        rank, "encoder" if is_enc else "denoise", sp, n_enc, world_size - 1, local_main_process_only=False,
    )
    return sp, sp_groups, dp_groups


def h3_denoise_device_mesh(fastvideo_args: FastVideoArgs) -> DeviceMesh:
    from fastvideo.platforms import current_platform

    first, ws = h3_encoder_worker_count(fastvideo_args), get_world_group().world_size
    dev_type = "npu" if current_platform.is_npu() else "cuda"
    logger.info("MiniMax-H3 encoder split: FSDP mesh over denoise ranks %d..%d", first, ws - 1)
    return DeviceMesh(dev_type, torch.arange(first, ws, dtype=torch.int).view(1, -1), mesh_dim_names=("replicate", "shard"))


def _specs(embeds):
    return [{"shape": list(t.shape), "dtype": str(t.dtype)} for t in embeds]


def h3_broadcast_condition(batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> None:
    from fastvideo.pipelines.basic.minimax_h3.stages.minimax_h3_conditioning import MINIMAX_H3_TEXT_TOKEN_TAGS_KEY

    world = get_world_group()
    if world.rank != 0:
        raise RuntimeError("h3_broadcast_condition must run on the primary encoder worker (rank 0).")
    if not batch.prompt_embeds:
        raise RuntimeError("MiniMax-H3 encoder worker has no prompt_embeds to send.")
    tags = batch.extra.get(MINIMAX_H3_TEXT_TOKEN_TAGS_KEY)
    if tags is None:
        raise RuntimeError("MiniMax-H3 encoder worker has no text token tags to send.")
    sp = _specs(batch.prompt_embeds)
    world.broadcast_object({"embeds": sp, "num_tags": int(tags.numel())}, src=0)
    for emb in batch.prompt_embeds:
        world.broadcast(emb.contiguous(), src=0)
    world.broadcast(tags.to(device=get_local_torch_device(), dtype=torch.long).contiguous(), src=0)
    logger.info("MiniMax-H3 encoder worker broadcast prompt_embeds: %s", sp)


def h3_receive_condition(batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> None:
    from fastvideo.pipelines.basic.minimax_h3.stages.minimax_h3_conditioning import MINIMAX_H3_TEXT_TOKEN_TAGS_KEY

    world, dev = get_world_group(), get_local_torch_device()
    hdr = world.broadcast_object(None, src=0)
    received = []
    for item in hdr["embeds"]:
        dt = _STR_TO_DTYPE.get(item["dtype"])
        if dt is None:
            raise RuntimeError(f"Unsupported prompt_embeds dtype from encoder worker: {item['dtype']}")
        buf = torch.empty(tuple(item["shape"]), dtype=dt, device=dev)
        world.broadcast(buf, src=0)
        received.append(buf)
    tag_buf = torch.empty(int(hdr["num_tags"]), dtype=torch.long, device=dev)
    world.broadcast(tag_buf, src=0)
    batch.prompt_embeds = received
    batch.extra[MINIMAX_H3_TEXT_TOKEN_TAGS_KEY] = tag_buf.cpu()
    logger.info("MiniMax-H3 split worker received prompt_embeds: %s", _specs(received), local_main_process_only=False)


__all__ = [
    "H3_DENOISE_MODULE_NAMES", "H3_ENCODER_MODULE_NAMES", "h3_broadcast_condition", "h3_denoise_device_mesh",
    "h3_encoder_split_enabled", "h3_encoder_worker_count", "h3_is_encoder_worker", "h3_is_output_worker",
    "h3_is_primary_encoder_worker", "h3_output_worker_rank", "h3_prepare_split_worker_parallelism", "h3_receive_condition",
]
