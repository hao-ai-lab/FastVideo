# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/distributed/communication_op.py
import torch

from fastvideo.distributed.parallel_state import (
    get_sp_group,
    get_sp_world_size,
    get_tp_group,
    model_parallel_is_initialized,
)
from fastvideo.distributed.utils import compute_padding_for_sp, pad_sequence_tensor, unpad_sequence_tensor
from fastvideo.logger import init_logger

logger = init_logger(__name__)

_sp_warmup_done = False


def tensor_model_parallel_all_reduce(input_: torch.Tensor) -> torch.Tensor:
    return get_tp_group().all_reduce(input_)


def tensor_model_parallel_all_gather(input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return get_tp_group().all_gather(input_, dim)


def sequence_model_parallel_all_to_all_4D(
    input_: torch.Tensor,
    scatter_dim: int = 2,
    gather_dim: int = 1,
) -> torch.Tensor:
    return get_sp_group().all_to_all_4D(input_, scatter_dim, gather_dim)


def sequence_model_parallel_all_gather(input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return get_sp_group().all_gather(input_, dim)


def sequence_model_parallel_all_gather_with_unpad(
    input_: torch.Tensor,
    original_seq_len: int,
    dim: int = -1,
) -> torch.Tensor:
    gathered = get_sp_group().all_gather(input_, dim)
    if gathered.shape[dim] > original_seq_len:
        gathered = unpad_sequence_tensor(gathered, original_seq_len, seq_dim=dim)
    return gathered


def sequence_model_parallel_shard(input_: torch.Tensor, dim: int = 1) -> tuple[torch.Tensor, int]:
    sp_world = get_sp_world_size()
    orig_len = input_.shape[dim]
    padded_len, pad_amt = compute_padding_for_sp(orig_len, sp_world)
    if pad_amt > 0:
        input_ = pad_sequence_tensor(input_, padded_len, seq_dim=dim)
    return get_sp_group().shard(input_, dim=dim, scale_grad=True), orig_len


def warmup_sequence_parallel_communication(device: torch.device | None = None) -> None:
    global _sp_warmup_done
    if _sp_warmup_done or not model_parallel_is_initialized():
        return

    sp_world = get_sp_world_size()
    if sp_world <= 1:
        _sp_warmup_done = True
        return

    from fastvideo.platforms import current_platform

    dev_mod = current_platform.get_torch_device()
    target_device = torch.device(current_platform.device_type) if device is None else device

    logger.info("Warming up sequence parallel communication (SP=%d)...", sp_world)

    seq_per_rank = 16
    heads_per_rank = 4
    head_dim = 64
    kw = {"device": target_device, "dtype": torch.bfloat16}

    t1 = torch.zeros(1, seq_per_rank, sp_world * heads_per_rank, head_dim, **kw)
    sequence_model_parallel_all_to_all_4D(t1, scatter_dim=2, gather_dim=1)

    t2 = torch.zeros(1, seq_per_rank * sp_world, heads_per_rank, head_dim, **kw)
    sequence_model_parallel_all_to_all_4D(t2, scatter_dim=1, gather_dim=2)

    t3 = torch.zeros(1, 8, heads_per_rank, head_dim, **kw)
    sequence_model_parallel_all_gather(t3, dim=2)

    dev_mod.synchronize(target_device)
    del t1, t2, t3

    _sp_warmup_done = True
    logger.info("Sequence parallel communication warmup complete.")
