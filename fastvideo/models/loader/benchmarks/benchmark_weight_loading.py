# SPDX-License-Identifier: Apache-2.0
"""Benchmark for model weight loading speed.

Measures the time to load model weights from safetensors files using
different strategies (CPU vs GPU, broadcast vs independent).

Usage (single GPU):
    python fastvideo/models/loader/benchmarks/benchmark_weight_loading.py \
        --model-path /path/to/model

Usage (multi-GPU, e.g. 4 GPUs):
    torchrun --nproc_per_node=4 \
        fastvideo/models/loader/benchmarks/benchmark_weight_loading.py \
        --model-path /path/to/model
"""

import argparse
import os
import time

import torch
import torch.distributed as dist

import fastvideo.envs as envs
from fastvideo.distributed.parallel_state import (
    cleanup_dist_env_and_memory,
    get_node_group,
    maybe_init_distributed_environment_and_model_parallel,
)
from fastvideo.logger import init_logger
from fastvideo.models.loader.weight_utils import resolve_safetensors_files, safetensors_weights_iterator

logger = init_logger(__name__)


def benchmark_loading(files: list[str], to_cpu: bool, broadcast: bool, warmup: int, repeats: int, label: str) -> None:
    is_dist = dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    node_group = get_node_group()

    n_tensors, n_bytes = 0, 0
    for _, tensor in safetensors_weights_iterator(files, to_cpu=to_cpu, broadcast=broadcast):
        n_tensors += 1
        n_bytes += tensor.nelement() * tensor.element_size()
    if rank == 0:
        logger.info("[%s] %d tensors, %.2f GB total", label, n_tensors, n_bytes / 1e9)

    for _ in range(warmup):
        for _ in safetensors_weights_iterator(files, to_cpu=to_cpu, broadcast=broadcast):
            pass
        if is_dist:
            dist.barrier()

    durations: list[float] = []
    for _ in range(repeats):
        if is_dist:
            dist.barrier()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in safetensors_weights_iterator(files, to_cpu=to_cpu, broadcast=broadcast):
            pass
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if is_dist:
            dist.barrier()
        durations.append(time.perf_counter() - start)

    if rank == 0:
        mean_s = sum(durations) / len(durations)
        logger.info(
            "[%s] avg %.3fs | best %.3fs | throughput %.2f GB/s "
            "(over %d runs, %d warmup, %d GPU(s), node_size=%d)", label, mean_s, min(durations), n_bytes / mean_s / 1e9,
            repeats, warmup, node_group.world_size, node_group.world_size)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark model weight loading speed")
    parser.add_argument("--model-path",
                        type=str,
                        required=True,
                        help="Path to a local model directory containing .safetensors files")
    parser.add_argument("--subfolder",
                        type=str,
                        default=None,
                        help="Subfolder within model-path to load (e.g. 'transformer', "
                        "'text_encoder'). If not set, loads from model-path directly.")
    parser.add_argument("--warmup", type=int, default=1, help="Number of warmup iterations (default: 1)")
    parser.add_argument("--repeats", type=int, default=3, help="Number of timed iterations (default: 3)")
    args = parser.parse_args()

    target_dir = os.path.join(args.model_path, args.subfolder) if args.subfolder else args.model_path
    files = resolve_safetensors_files(target_dir)

    # Set default env vars for single-GPU standalone mode (no torchrun)
    envs.setdefault_external("MASTER_ADDR", "localhost")
    envs.setdefault_external("MASTER_PORT", "29500")
    envs.setdefault_external("RANK", "0")
    envs.setdefault_external("WORLD_SIZE", "1")

    maybe_init_distributed_environment_and_model_parallel(1, 1)
    is_dist = dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world_size = dist.get_world_size() if is_dist else 1

    if rank == 0:
        logger.info("Model path: %s", target_dir)
        logger.info("Safetensors files: %d", len(files))
        logger.info("World size: %d", world_size)

    # Load to CPU without broadcast (each rank reads independently), then to GPU (rank 0 reads, broadcasts to others)
    benchmark_loading(files, True, False, args.warmup, args.repeats, label="to_cpu=True")
    if torch.cuda.is_available():
        benchmark_loading(files, False, True, args.warmup, args.repeats, label="to_cpu=False (broadcast)")

    cleanup_dist_env_and_memory()


if __name__ == "__main__":
    main()
