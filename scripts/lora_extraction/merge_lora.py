"""Merge LoRA adapter into base model weights.

Usage:
    python merge_lora_updated.py \
        --base Wan-AI/Wan2.2-TI2V-5B-Diffusers \
        --adapter adapter.safetensors \
        --ft FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers \
        --output ./merged_model
"""
from __future__ import annotations

import argparse
import os
import sys
import shutil
import logging
from pathlib import Path
from collections import defaultdict

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29500")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("RANK", "0")
os.environ.setdefault("LOCAL_RANK", "0")

_FASTVIDEO_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "fastvideo_pr", "FastVideo"))
if _FASTVIDEO_PATH not in sys.path:
    sys.path.insert(0, _FASTVIDEO_PATH)

import torch
from safetensors.torch import load_file, save_file

from extract_lora import load_transformer_state_dict_from_model, get_pipeline_class_for_model
from fastvideo.training.training_utils import custom_to_hf_state_dict
from fastvideo.models.loader.utils import get_param_names_mapping, hf_to_custom_state_dict

LOG = logging.getLogger(__name__)

# adapter key suffix -> slot in the per-layer group
_SUFFIXES = {".lora_A.weight": "A", ".lora_B.weight": "B", ".lora_rank": "rank", ".lora_alpha": "alpha"}


def configure_logging(level: str = "INFO"):
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    LOG.addHandler(handler)
    LOG.setLevel(level)


def fix_adapter_naming(adapter: dict) -> dict:
    fixed = {}
    renamed = 0
    for key, tensor in adapter.items():
        suffix = next((suffix for suffix in _SUFFIXES if suffix in key), None)
        if suffix is not None:
            base = key.replace(suffix, "")
            if not base.endswith(".weight"):
                key = f"{base}.weight{suffix}"
                renamed += 1
        fixed[key] = tensor

    if renamed > 0:
        LOG.info(f"Fixed {renamed} adapter key names")
    return fixed


def load_adapter(adapter_path: str) -> dict:
    abs_path = os.path.abspath(adapter_path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Adapter file not found: {abs_path}")
    if not abs_path.endswith('.safetensors'):
        raise ValueError(f"Adapter must be .safetensors: {abs_path}")

    LOG.info(f"Loading adapter: {abs_path}")
    adapter = load_file(abs_path)
    file_size_mb = os.path.getsize(abs_path) / (1024 * 1024)
    LOG.info(f"Loaded {len(adapter)} tensors ({file_size_mb:.1f} MB)")

    return fix_adapter_naming(adapter)


def group_adapter_keys(adapter: dict) -> dict:
    grouped = defaultdict(dict)
    for key, tensor in adapter.items():
        suffix = next((suffix for suffix in _SUFFIXES if key.endswith(suffix)), None)
        if suffix is not None:
            grouped[key.replace(suffix, "")][_SUFFIXES[suffix]] = tensor

    LOG.info(f"Grouped {len(grouped)} LoRA layers")
    return grouped


def _local_model_dir(model: str, **download_kwargs) -> Path:
    path = Path(model)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=model, ignore_patterns=["*.onnx", "*.msgpack"], **download_kwargs))


def get_reverse_param_mapping(base_model_path: str):
    LOG.info("Loading base model for parameter mapping")

    pipeline = get_pipeline_class_for_model(base_model_path).from_pretrained(
        base_model_path,
        num_gpus=1,
        inference_mode=True,
        dit_cpu_offload=True,
        vae_cpu_offload=True,
        text_encoder_cpu_offload=True,
        pin_cpu_memory=True,
    )

    transformer = None
    if hasattr(pipeline, "transformer"):
        transformer = pipeline.transformer
    elif hasattr(pipeline, "modules") and isinstance(pipeline.modules, dict):
        transformer = pipeline.modules.get("transformer")

    if transformer is None:
        raise RuntimeError("Could not find transformer in pipeline")

    if hasattr(transformer, "reverse_param_names_mapping"):
        reverse_mapping = transformer.reverse_param_names_mapping
    elif hasattr(transformer, "config") and hasattr(transformer.config, "arch_config"):
        arch_config = transformer.config.arch_config
        if hasattr(arch_config, "reverse_param_names_mapping"):
            reverse_mapping = arch_config.reverse_param_names_mapping
        else:
            param_names_mapping_fn = get_param_names_mapping(arch_config.param_names_mapping)

            from diffusers import DiffusionPipeline
            from huggingface_hub import snapshot_download

            model_path = base_model_path
            if not os.path.isdir(model_path):
                model_path = snapshot_download(repo_id=base_model_path, ignore_patterns=["*.onnx", "*.msgpack"])
            hf_pipeline = DiffusionPipeline.from_pretrained(model_path, torch_dtype=torch.float32)
            _, reverse_mapping = hf_to_custom_state_dict(hf_pipeline.transformer.state_dict(), param_names_mapping_fn)
            del hf_pipeline
            torch.cuda.empty_cache()
    else:
        raise RuntimeError("Could not find reverse_param_names_mapping in transformer or config")

    del pipeline, transformer
    torch.cuda.empty_cache()
    return reverse_mapping


def merge_lora_into_base(base_sd: dict, adapter: dict) -> dict:
    LOG.info("Merging LoRA into base weights")

    merged_sd = dict(base_sd)
    merged_count = skipped_count = 0
    for base_name, parts in group_adapter_keys(adapter).items():
        weight_key = base_name if base_name.endswith(".weight") else base_name + ".weight"
        if weight_key not in base_sd or "A" not in parts or "B" not in parts:
            skipped_count += 1
            continue

        lora_A, lora_B, base_weight = (t.to(torch.float32) for t in (parts["A"], parts["B"], base_sd[weight_key]))
        out_dim, in_dim = base_weight.shape
        if lora_B.shape[0] != out_dim or lora_A.shape[1] != in_dim or lora_B.shape[1] != lora_A.shape[0]:
            skipped_count += 1
            continue

        delta = lora_B @ lora_A
        rank = int(parts["rank"].item()) if "rank" in parts else lora_A.shape[0]
        alpha = float(parts["alpha"].item()) if "alpha" in parts else float(rank)
        if rank != 0 and alpha != rank:
            delta = delta * (alpha / float(rank))

        merged_sd[weight_key] = (base_weight + delta).to(base_sd[weight_key].dtype)
        merged_count += 1

    LOG.info(f"Merged {merged_count} layers, skipped {skipped_count}")
    return merged_sd


def save_merged_model(merged_sd: dict, base_model_path: str, ft_model_path: str, output_dir: str,
                      reverse_mapping: dict):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    transformer_dir = output_path / "transformer"
    transformer_dir.mkdir(parents=True, exist_ok=True)

    LOG.info("Converting to HuggingFace format")
    hf_merged_sd = custom_to_hf_state_dict(merged_sd, reverse_mapping)
    LOG.info(f"Converted {len(hf_merged_sd)} parameters")

    base_path = _local_model_dir(base_model_path)
    LOG.info("Copying model components")
    for component in ["scheduler", "text_encoder", "tokenizer", "vae"]:
        src = base_path / component
        if src.exists():
            dst = output_path / component
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)

    LOG.info("Copying finetuned model config")
    ft_path = _local_model_dir(ft_model_path, allow_patterns=["model_index.json"])
    ft_index = ft_path / "model_index.json"
    if ft_index.exists():
        shutil.copy2(ft_index, output_path / "model_index.json")
    else:
        LOG.warning("Finetuned model_index.json not found, using base")
        src_index = base_path / "model_index.json"
        if src_index.exists():
            shutil.copy2(src_index, output_path / "model_index.json")

    weight_path = transformer_dir / "diffusion_pytorch_model.safetensors"
    LOG.info(f"Saving merged weights to {weight_path}")
    save_file({k: v.detach().cpu() for k, v in hf_merged_sd.items()}, str(weight_path))

    config_src = base_path / "transformer" / "config.json"
    if config_src.exists():
        shutil.copy2(config_src, transformer_dir / "config.json")

    file_size_mb = weight_path.stat().st_size / (1024 * 1024)
    LOG.info(f"Saved to {output_dir} ({file_size_mb:.0f} MB, {len(hf_merged_sd)} params)")


def merge_lora(
    base: str,
    adapter: str,
    ft: str,
    output: str,
    log_level: str = "INFO",
) -> None:
    """Merge LoRA adapter into base model. ``ft`` is only read for its model_index.json."""
    configure_logging(log_level)

    LOG.info(f"Base: {base}")
    LOG.info(f"Adapter: {adapter}")
    LOG.info(f"Output: {output}")

    reverse_mapping = get_reverse_param_mapping(base)

    LOG.info(f"Loading base model: {base}")
    base_sd = load_transformer_state_dict_from_model(base)
    LOG.info(f"Loaded {len(base_sd)} parameters")

    adapter_sd = load_adapter(adapter)
    merged_sd = merge_lora_into_base(base_sd, adapter_sd)

    save_merged_model(merged_sd, base, ft, output, reverse_mapping)
    LOG.info("Merge complete")


def main():
    """CLI wrapper for merge_lora."""
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into base model")
    parser.add_argument("--base", required=True, help="Base model ID or path")
    parser.add_argument("--adapter", required=True, help="LoRA adapter .safetensors file")
    parser.add_argument("--ft", required=True, help="Finetuned model ID (for config)")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    merge_lora(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
