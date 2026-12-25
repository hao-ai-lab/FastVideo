# SPDX-License-Identifier: Apache-2.0
"""A/B benchmark: independent-read vs rank-0-broadcast weight loading.

Compares two strategies:
  - "before" (independent): every rank reads safetensors from disk to GPU
  - "after"  (broadcast):   rank 0 reads from disk, broadcasts to other ranks

Usage:
    # 1 GPU
    torchrun --nproc_per_node=1 fastvideo/models/loader/benchmarks/benchmark_weight_loading_comparison.py \
        --model-path /path/to/model --subfolder transformer

    # 2 GPUs
    torchrun --nproc_per_node=2 fastvideo/models/loader/benchmarks/benchmark_weight_loading_comparison.py \
        --model-path /path/to/model --subfolder transformer

    # 4 GPUs
    torchrun --nproc_per_node=4 fastvideo/models/loader/benchmarks/benchmark_weight_loading_comparison.py \
        --model-path /path/to/model --subfolder transformer
"""

import argparse
import os
import time

import torch
import torch.distributed as dist
from safetensors.torch import safe_open

from fastvideo.distributed.parallel_state import (
    cleanup_dist_env_and_memory,
    get_node_group,
    maybe_init_distributed_environment_and_model_parallel,
)
from fastvideo.models.loader.weight_utils import SAFETENSORS_TO_TORCH_DTYPE, resolve_safetensors_files


def load_independent(files: list[str], device: str):
    """Before-PR behavior: every rank reads every tensor from disk to GPU."""
    for path in files:
        with safe_open(path, framework="pt", device=device) as handle:
            for key in handle.keys():  # noqa: SIM118
                yield key, handle.get_tensor(key)


def load_broadcast(files: list[str], device: str, node_group, async_op: bool = False):
    """After-PR behavior: rank 0 reads from disk, broadcasts to other ranks."""
    # The broadcast source is node-group rank 0, which is not always on CUDA device 0.
    leader = node_group.rank_in_group == 0
    use_bcast = node_group.world_size > 1
    group = node_group.device_group if use_bcast else None
    src_rank = dist.get_global_rank(group, 0) if use_bcast else 0
    pending = []
    for path in files:
        with safe_open(path, framework="pt", device=device) as handle:
            for key in handle.keys():  # noqa: SIM118
                if leader:
                    tensor = handle.get_tensor(key)
                else:
                    meta = handle.get_slice(key)
                    dtype = SAFETENSORS_TO_TORCH_DTYPE[meta.get_dtype()]
                    tensor = torch.empty(meta.get_shape(), device=device, dtype=dtype)
                if use_bcast:
                    work = dist.broadcast(tensor, src=src_rank, async_op=async_op, group=group)
                    if async_op:
                        pending.append(work)
                yield key, tensor
        for work in pending:
            work.wait()
        pending.clear()


def run_benchmark(label, loader_fn, files, warmup, repeats):
    rank = dist.get_rank()
    n_tensors, n_bytes = 0, 0
    for _, tensor in loader_fn(files):
        n_tensors += 1
        n_bytes += tensor.nelement() * tensor.element_size()
    dist.barrier()

    for _ in range(warmup):
        for _ in loader_fn(files):
            pass
        dist.barrier()

    durations: list[float] = []
    for _ in range(repeats):
        dist.barrier()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in loader_fn(files):
            pass
        torch.cuda.synchronize()
        dist.barrier()
        durations.append(time.perf_counter() - start)

    if rank != 0:
        return None, None, None, None
    mean_s, min_s = sum(durations) / len(durations), min(durations)
    gb_per_s = n_bytes / mean_s / 1e9
    print(f"  {label:30s}  avg {mean_s:.3f}s  best {min_s:.3f}s  throughput {gb_per_s:.2f} GB/s  "
          f"({n_tensors} tensors, {n_bytes / 1e9:.2f} GB)")
    return mean_s, min_s, gb_per_s, n_bytes


def main():
    parser = argparse.ArgumentParser(description="A/B benchmark: independent vs broadcast weight loading")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--subfolder", type=str, default=None)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    target_dir = os.path.join(args.model_path, args.subfolder) if args.subfolder else args.model_path
    files = resolve_safetensors_files(target_dir)

    maybe_init_distributed_environment_and_model_parallel(1, 1)
    rank, world_size, node_group = dist.get_rank(), dist.get_world_size(), get_node_group()
    device = f"cuda:{node_group.local_rank}"

    if rank == 0:
        print(f"\n{'=' * 72}\nWeight Loading Benchmark: {target_dir}")
        print(f"GPUs: {world_size}  |  safetensors files: {len(files)}  "
              f"|  warmup: {args.warmup}  |  repeats: {args.repeats}\n{'=' * 72}")

    cases = (
        ("before (independent read)", lambda f: load_independent(f, device)),
        ("after  (sync broadcast)", lambda f: load_broadcast(f, device, node_group, async_op=False)),
        ("after  (async broadcast)", lambda f: load_broadcast(f, device, node_group, async_op=True)),
    )
    avgs: list[float | None] = []
    for idx, (label, fn) in enumerate(cases):
        if idx > 0:
            # Clear GPU memory between benchmarks
            torch.cuda.empty_cache()
            dist.barrier()
        avgs.append(run_benchmark(label, fn, files, args.warmup, args.repeats)[0])

    if rank == 0:
        baseline, sync_avg, async_avg = avgs
        print(f"{'─' * 72}")
        for tag, cand in (("sync ", sync_avg), ("async", async_avg)):
            if baseline and cand:
                print(f"  {tag} speedup: {baseline / cand:.2f}x  (saved {baseline - cand:.3f}s)")
        print(f"{'=' * 72}\n")

    cleanup_dist_env_and_memory()


if __name__ == "__main__":
    main()
