# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/model_executor/model_loader/weight_utils.py
"""Utilities for downloading and initializing model weights."""
import glob
import hashlib
import json
import os
import tempfile
from collections.abc import Generator
from pathlib import Path

import filelock
import huggingface_hub.constants
import torch
import torch.distributed as dist
from safetensors.torch import safe_open
from tqdm.auto import tqdm

import fastvideo.distributed.parallel_state as parallel_state
from fastvideo.logger import init_logger

SAFETENSORS_TO_TORCH_DTYPE = {
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "U8": torch.uint8,
    "BOOL": torch.bool,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
}

SAFE_WEIGHTS_INDEX_NAME = "model.safetensors.index.json"
# explicitly use pure text format, with a newline at the end
# this makes it impossible to see the animation in the progress bar
# but will avoid messing up with ray or multiprocessing, which wraps
# each line of output with some prefix.
_BAR_FORMAT = "{desc}: {percentage:3.0f}% Completed | {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]\n"
_INFERENCE_EXCLUDED_FILES = ("training_args.bin", "optimizer.bin", "optimizer.pt", "scheduler.pt", "scaler.pt")

logger = init_logger(__name__)

# use system-level temp directory for file locks, so that multiple users
# can share the same lock without error.
# lock files in the temp directory will be automatically deleted when the
# system reboots, so users will not complain about annoying lock files
temp_dir = tempfile.gettempdir()


def enable_hf_transfer() -> None:
    if "HF_HUB_ENABLE_HF_TRANSFER" not in os.environ:
        try:
            import hf_transfer  # type: ignore # noqa: F401

            huggingface_hub.constants.HF_HUB_ENABLE_HF_TRANSFER = True
        except ImportError:
            pass


enable_hf_transfer()


class DisabledTqdm(tqdm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, disable=True)


def get_lock(model_name_or_path: str | Path, cache_dir: str | None = None):
    lock_root = cache_dir or temp_dir
    os.makedirs(os.path.dirname(lock_root), exist_ok=True)
    clean_name = str(model_name_or_path).replace("/", "-")
    digest = hashlib.sha256(clean_name.encode()).hexdigest()
    # the hash avoids conflicts with old users' lock files; mode 0o666 lets users share the lock
    return filelock.FileLock(os.path.join(lock_root, f"{digest}{clean_name}.lock"), mode=0o666)


# For models like Mistral-7B-v0.3, there are both sharded
# safetensors files and a consolidated safetensors file.
# Passing both of these to the weight loader functionality breaks.
# So, we use the index_file to
# look up which safetensors files should be used.
def filter_duplicate_safetensors_files(hf_weights_files: list[str], hf_folder: str, index_file: str) -> list[str]:
    index_path = os.path.join(hf_folder, index_file)
    if not os.path.isfile(index_path):
        return hf_weights_files
    with open(index_path) as handle:
        weight_map = json.load(handle)["weight_map"]
    indexed = {os.path.join(hf_folder, fname) for fname in weight_map.values()}
    return [p for p in hf_weights_files if p in indexed]


def resolve_safetensors_files(model_path: str) -> list[str]:
    files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {model_path}")
    if os.path.exists(os.path.join(model_path, SAFE_WEIGHTS_INDEX_NAME)):
        files = filter_duplicate_safetensors_files(files, model_path, SAFE_WEIGHTS_INDEX_NAME)
    return files


def filter_files_not_needed_for_inference(hf_weights_files: list[str]) -> list[str]:
    # See https://github.com/huggingface/transformers/blob/v4.34.0/src/transformers/trainer.py#L227-L233
    return [p for p in hf_weights_files if not p.endswith(_INFERENCE_EXCLUDED_FILES)]


def _get_initialized_node_group():
    # Single-rank / pytest paths may not have initialized the node group.
    # Fall through to the old get_local_torch_device() behavior when uninitialized.
    if torch.distributed.is_initialized() and parallel_state._NODE is not None:
        return parallel_state.get_node_group()
    return None


def _is_node_leader(node_group) -> bool:
    """Return True on the rank that reads the checkpoint files for its node.

    The node group broadcasts from its rank 0, so that rank reads. The local
    rank is the CUDA device ordinal, and a node can have no rank on device 0
    (for example, Ray workers on GPUs 2 and 3 of a 4-GPU node).
    """
    if node_group is not None:
        return node_group.rank_in_group == 0
    return int(os.environ.get("LOCAL_RANK", 0)) == 0


def safetensors_weights_iterator(
    hf_weights_files: list[str],
    to_cpu: bool = False,
    broadcast: bool = True,
    async_broadcast: bool = False,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Iterate over the weights in safetensors files, on the CPU or this process's GPU.

    With ``broadcast``, node-group rank 0 reads GPU weights and sends them to the other ranks of the node.
    ``async_broadcast`` overlaps reading and broadcasting; every weight must then be iterated before any is used.
    """
    node_group = _get_initialized_node_group()
    leader = _is_node_leader(node_group)
    dev_str = "cpu" if to_cpu else str(parallel_state.get_local_torch_device())
    show_bar = not torch.distributed.is_initialized() or leader
    do_bcast = (not to_cpu) and broadcast and (node_group is not None)
    use_async = async_broadcast and do_bcast
    pending = []

    for shard_path in tqdm(
        hf_weights_files,
        desc="Loading safetensors checkpoint shards",
        disable=not show_bar,
        bar_format=_BAR_FORMAT,
    ):
        with safe_open(shard_path, framework="pt", device=dev_str) as reader:
            for key in reader.keys():  # noqa: SIM118
                if do_bcast:
                    if leader:
                        tensor = reader.get_tensor(key)
                    else:
                        meta = reader.get_slice(key)
                        tensor = torch.empty(
                            meta.get_shape(),
                            device=dev_str,
                            dtype=SAFETENSORS_TO_TORCH_DTYPE[meta.get_dtype()],
                        )
                    # TODO(Wenxuan): scatter instead of broadcast
                    if node_group.world_size > 1:
                        grp = node_group.device_group
                        src_rank = dist.get_global_rank(grp, 0)
                        if use_async:
                            pending.append(dist.broadcast(tensor, src=src_rank, async_op=True, group=grp))
                        else:
                            dist.broadcast(tensor, src=src_rank, group=grp)
                else:
                    tensor = reader.get_tensor(key)
                yield key, tensor
        if use_async:
            for work in pending:
                work.wait()
            pending.clear()


def pt_weights_iterator(
    hf_weights_files: list[str],
    to_cpu: bool = False,
    broadcast: bool = True,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Iterate over the weights in bin/pt files. ``broadcast`` is accepted for API symmetry and has no effect."""
    node_group = _get_initialized_node_group()
    dev_str = "cpu" if to_cpu else str(parallel_state.get_local_torch_device())
    show_bar = not torch.distributed.is_initialized() or _is_node_leader(node_group)
    for bin_path in tqdm(
        hf_weights_files,
        desc="Loading pt checkpoint shards",
        disable=not show_bar,
        bar_format=_BAR_FORMAT,
    ):
        ckpt = torch.load(bin_path, map_location=dev_str, weights_only=True)
        yield from ckpt.items()
        del ckpt


def default_weight_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
    if param.numel() == 1 and loaded_weight.numel() == 1:
        # Scalars may differ in shape ([] vs [1]), so "broadcast" instead of copy.
        param.data.fill_(loaded_weight.item())
        return
    assert param.size() == loaded_weight.size(), (
        f"Attempted to load weight ({loaded_weight.size()}) into parameter ({param.size()})"
    )
    param.data.copy_(loaded_weight)


def maybe_remap_kv_scale_name(name: str, params_dict: dict) -> str | None:
    """Remap FP8 k/v_scale parameter names; returns ``None`` when the remapped name is not in ``params_dict``."""
    if name.endswith(".kv_scale"):
        logger.warning_once(
            "DEPRECATED. Found kv_scale in the checkpoint. "
            "This format is deprecated in favor of separate k_scale and "
            "v_scale tensors and will be removed in a future release. "
            "Functionally, we will remap kv_scale to k_scale and duplicate k_scale to v_scale"
        )
        remapped = name.replace(".kv_scale", ".attn.k_scale")
        if remapped not in params_dict:
            logger.warning_once(
                f"Found kv_scale in the checkpoint (e.g. {name}), "
                f"but not found the expected name in the model (e.g. {remapped}). kv_scale is not loaded."
            )
            return None
        return remapped

    modelopt_scale_names = (".self_attn.k_proj.k_scale", ".self_attn.v_proj.v_scale")
    for suffix in (".k_scale", ".v_scale"):
        if not name.endswith(suffix):
            continue
        if any(mo_scale_name in name for mo_scale_name in modelopt_scale_names):
            remapped = name.replace(f".self_attn.{suffix[1]}_proj{suffix}", f".self_attn.attn{suffix}")
        else:
            remapped = name.replace(suffix, f".attn{suffix}")
        if remapped not in params_dict:
            logger.warning_once(
                f"Found {suffix} in the checkpoint (e.g. {name}), "
                f"but not found the expected name in the model (e.g. {remapped}). {suffix} is not loaded."
            )
            return None
        return remapped

    return name
