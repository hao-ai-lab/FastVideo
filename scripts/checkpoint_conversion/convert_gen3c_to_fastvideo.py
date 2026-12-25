#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Convert GEN3C checkpoint (nvidia/GEN3C-Cosmos-7B) to FastVideo (diffusers) format.

Examples:
    # Convert from local checkpoint (recommended for limited RAM)
    python convert_gen3c_to_fastvideo.py --source ./official_weights/GEN3C-Cosmos-7B/model.pt --output ./gen3c_fastvideo

    # Download and convert from HuggingFace
    python convert_gen3c_to_fastvideo.py --download nvidia/GEN3C-Cosmos-7B --output ./gen3c_fastvideo

    # Analyze checkpoint structure only
    python convert_gen3c_to_fastvideo.py --source ./model.pt --analyze

    # Convert to fp16 for smaller output (and lower memory during save)
    python convert_gen3c_to_fastvideo.py --source ./model.pt --output ./gen3c_fastvideo --dtype fp16
"""

from __future__ import annotations

import argparse, gc, json, os, re, shutil
from collections import Counter, OrderedDict
from pathlib import Path

import torch
from safetensors.torch import save_file

try:
    from huggingface_hub import hf_hub_download, snapshot_download
except ImportError:
    hf_hub_download = snapshot_download = None

# Parameter name mapping from official GEN3C checkpoint to FastVideo format
# Based on fastvideo/configs/models/dits/gen3c.py
PARAM_NAMES_MAPPING: dict[str, str] = {
    r"^net\.x_embedder\.proj\.1\.(.*)$": r"patch_embed.proj.\1",
    r"^net\.t_embedder\.0\.(.*)$": r"time_embed.time_proj.\1",
    r"^net\.t_embedder\.1\.linear_([12])\.(.*)$": r"time_embed.t_embedder.linear_\1.\2",
    # Augment sigma embedding (GEN3C-specific)
    r"^net\.augment_sigma_embedder\.0\.(.*)$": r"augment_sigma_embed.time_proj.\1",
    r"^net\.augment_sigma_embedder\.1\.linear_([12])\.(.*)$": r"augment_sigma_embed.t_embedder.linear_\1.\2",
    r"^net\.affline_norm\.(.*)$": r"affine_norm.\1",
    # Extra positional embeddings (learnable per-axis)
    r"^net\.extra_pos_embedder\.pos_emb_([thw])$": r"learnable_pos_embed.pos_emb_\1",
    # MLP (block index 2) - simpler naming: layer1, layer2 directly
    r"^net\.blocks\.block(\d+)\.blocks\.2\.block\.layer1\.(.*)$": r"transformer_blocks.\1.mlp.fc_in.\2",
    r"^net\.blocks\.block(\d+)\.blocks\.2\.block\.layer2\.(.*)$": r"transformer_blocks.\1.mlp.fc_out.\2",
    r"^net\.blocks\.block(\d+)\.blocks\.2\.adaLN_modulation\.(.*)$": r"transformer_blocks.\1.adaln_modulation_mlp.\2",
    r"^net\.final_layer\.linear\.(.*)$": r"final_layer.proj_out.\1",
    r"^net\.final_layer\.adaLN_modulation\.(.*)$": r"final_layer.adaln_modulation.\1",
}
# Self-attention (block index 0) and cross-attention (block index 1).
for _index, _attn, _modulation in ((0, "attn1", "self_attn"), (1, "attn2", "cross_attn")):
    _source, _target = rf"^net\.blocks\.block(\d+)\.blocks\.{_index}\.", r"transformer_blocks.\1."
    # to_q.0 / to_k.0 are linear, to_q.1 / to_k.1 are QK norm (RMSNorm applied per-head)
    for _old, _new in (("to_q.0", "to_q"), ("to_q.1", "norm_q"), ("to_k.0", "to_k"), ("to_k.1", "norm_k"),
                       ("to_v.0", "to_v"), ("to_out.0", "to_out")):
        PARAM_NAMES_MAPPING[rf"{_source}block\.attn\.{re.escape(_old)}\.(.*)$"] = rf"{_target}{_attn}.{_new}.\2"
    PARAM_NAMES_MAPPING[rf"{_source}adaLN_modulation\.(.*)$"] = rf"{_target}adaln_modulation_{_modulation}.\2"

# Keys to skip (dynamically computed or training metadata)
SKIP_PATTERNS = (
    "net.pos_embedder.",  # RoPE computed dynamically
    "net.accum_",  # Training accumulation metadata
    "logvar.",  # Training-only logvar module (not used for inference)
)


def apply_mapping(key: str) -> str | None:
    """Map an official key to its FastVideo name. None means skip; an unmapped key is returned unchanged."""
    if key.startswith(SKIP_PATTERNS):
        return None
    for pattern, replacement in PARAM_NAMES_MAPPING.items():
        if re.match(pattern, key):
            return re.sub(pattern, replacement, key)
    return key


def load_checkpoint(path: Path, mmap: bool = True) -> dict[str, torch.Tensor]:
    """Load a .pt checkpoint, memory-mapped (PyTorch 2.1+) by default for reduced RAM usage."""
    load_kwargs = {"map_location": "cpu", "weights_only": False}
    if mmap:
        try:
            major, minor = torch.__version__.split("+")[0].split(".")[:2]  # Remove +cu118 suffix etc.
            if (int(major), int(minor)) >= (2, 1):
                load_kwargs["mmap"] = True
                print("  Using memory-mapped loading for reduced RAM usage")
            else:
                print(f"  Note: PyTorch {torch.__version__} doesn't support mmap, using standard loading")
        except (ValueError, IndexError):
            print(f"  Warning: Could not parse PyTorch version {torch.__version__}, skipping mmap")
    checkpoint = torch.load(path, **load_kwargs)
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model", "ema"):
            if key in checkpoint:
                return checkpoint[key]
    return checkpoint


def analyze_checkpoint(state_dict: dict[str, torch.Tensor]) -> None:
    """Print checkpoint structure analysis."""
    print("\n" + "=" * 80)
    print("CHECKPOINT ANALYSIS")
    print("=" * 80)
    total_params = sum(p.numel() for p in state_dict.values())
    print(f"\nTotal parameters: {total_params:,} ({total_params / 1e9:.2f}B)")
    print(f"Total keys: {len(state_dict)}")

    print("\nKey prefixes:")
    for prefix, count in sorted(Counter(".".join(key.split(".")[:2]) for key in state_dict).items()):
        print(f"  {prefix}: {count}")

    print("\nFirst 100 keys with shapes:")
    for key, value in list(state_dict.items())[:100]:
        print(f"  {key}: {list(value.shape)}")
    if len(state_dict) > 100:
        print(f"  ... and {len(state_dict) - 100} more keys")

    print("\nGEN3C-specific layers:")
    for key, value in state_dict.items():
        # x_embedder has more input channels than standard Cosmos
        if any(pattern in key for pattern in ("augment_sigma", "x_embedder", "extra_pos_embedder")):
            print(f"  {key}: {list(value.shape)}")
    print("=" * 80 + "\n")


def convert_weights(
    state_dict: dict[str, torch.Tensor],
    verbose: bool = False,
    dtype: torch.dtype | None = None,
    memory_efficient: bool = True,
) -> tuple[OrderedDict[str, torch.Tensor], list[str], list[str]]:
    """Convert weights from official format to FastVideo format.

    ``memory_efficient`` deletes source tensors from ``state_dict`` after processing to free memory.
    Returns the converted state dict, the keys that weren't mapped (kept as-is) and the skipped keys.
    """
    converted, unmapped, skipped = OrderedDict(), [], []
    keys = list(state_dict)
    for i, key in enumerate(keys):
        value = state_dict[key]
        new_key = apply_mapping(key)
        if new_key is None:
            skipped.append(key)
            message = f"  Skipped: {key}"
        else:
            if dtype is not None and value.is_floating_point():
                value = value.to(dtype).contiguous()
            elif memory_efficient:
                value = value.contiguous()
            converted[new_key] = value
            message = f"  {key} -> {new_key}"
            if new_key == key:
                unmapped.append(key)
                message = f"  Unmapped: {key}"
        if verbose:
            print(message)
        if memory_efficient:
            del state_dict[key]
            if i % 100 == 0:
                gc.collect()
        if (i + 1) % 200 == 0 or i == len(keys) - 1:
            print(f"  Processed {i + 1}/{len(keys)} tensors...")
    if memory_efficient:
        gc.collect()
    return converted, unmapped, skipped


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_component(output_dir: Path, name: str, weights: OrderedDict[str, torch.Tensor], config: dict) -> None:
    """Write component weights and config to output directory."""
    component_dir = output_dir / name
    component_dir.mkdir(parents=True, exist_ok=True)
    output_file = component_dir / "model.safetensors"
    save_file(weights, str(output_file))
    print(f"Saved {name} weights to {output_file}")
    print(f"  {len(weights)} tensors, {sum(t.numel() for t in weights.values()):,} parameters")
    _write_json(component_dir / "config.json", config)
    print(f"Saved {name} config to {component_dir / 'config.json'}")


# Architecture based on checkpoint analysis.
TRANSFORMER_CONFIG = {
    "_class_name": "Gen3CTransformer3DModel",
    "in_channels": 16,  # Base VAE channels (full input computed at runtime: 16 VAE + 1 mask + 64 buffer + 1 padding)
    "out_channels": 16,
    "num_attention_heads": 32,
    "attention_head_dim": 128,
    "num_layers": 28,
    "mlp_ratio": 4.0,
    "text_embed_dim": 1024,  # T5 embedding dim
    "adaln_lora_dim": 256,
    "use_adaln_lora": True,
    "add_augment_sigma_embedding": False,  # Not present in this checkpoint
    "frame_buffer_max": 2,  # 2 buffers for 3D cache
    "max_size": [128, 240, 240],  # Max T, H, W for positional embeddings
    "patch_size": [1, 2, 2],
    "rope_scale": [2.0, 1.0, 1.0],
    "extra_pos_embed_type": "learnable",
    "concat_padding_mask": True,
    "affine_emb_norm": True,
    "qk_norm": "rms_norm",
    "eps": 1e-6,
}
MODEL_INDEX = {
    "_class_name": "Gen3CPipeline",
    "_diffusers_version": "0.33.0.dev0",
    "transformer": ["diffusers", "Gen3CTransformer3DModel"],
    "vae": ["diffusers", "AutoencoderKLGen3CTokenizer"],
    "text_encoder": ["transformers", "T5EncoderModel"],
    "tokenizer": ["transformers", "T5Tokenizer"],
    "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
}


def download_checkpoint(repo_id: str, filename: str = "model.pt", token: str | None = None) -> Path:
    """Download checkpoint from HuggingFace Hub."""
    if hf_hub_download is None:
        raise RuntimeError("huggingface_hub is required for --download. Install with: uv pip install huggingface_hub")
    print(f"Downloading {filename} from {repo_id}...")
    path = hf_hub_download(repo_id=repo_id, filename=filename, token=token, cache_dir=None)
    print(f"Downloaded to {path}")
    return Path(path)


def resolve_model_dir(model_name_or_path: str, cache_dir: str | None = None) -> Path:
    """Resolve a local model directory from path or HuggingFace repo id."""
    model_path = Path(model_name_or_path)
    if model_path.exists():
        return model_path
    if snapshot_download is None:
        raise RuntimeError("huggingface_hub is required to download component source. "
                           "Install with: uv pip install huggingface_hub")
    print(f"Downloading component source repo: {model_name_or_path}")
    downloaded = snapshot_download(
        repo_id=model_name_or_path,
        allow_patterns=["model_index.json", "vae/*", "text_encoder/*", "tokenizer/*", "scheduler/*"],
        local_dir=str(Path(cache_dir)) if cache_dir else None,
        local_dir_use_symlinks=False,
    )
    print(f"Component source downloaded to {downloaded}")
    return Path(downloaded)


def add_inference_components(source_dir: Path, output_dir: Path, link_components: bool = False) -> None:
    """Copy or symlink VAE/text encoder/tokenizer/scheduler into output dir."""
    missing = []
    for component in ("vae", "text_encoder", "tokenizer", "scheduler"):
        src, dst = source_dir / component, output_dir / component
        if not src.exists():
            missing.append(component)
        elif dst.exists():
            print(f"  Skipping {component}: already exists at {dst}")
        elif link_components:
            dst.symlink_to(src.resolve(), target_is_directory=True)
            print(f"  Linked {component}: {dst} -> {src.resolve()}")
        else:
            shutil.copytree(src, dst, dirs_exist_ok=False)
            print(f"  Copied {component}: {src} -> {dst}")
    if missing:
        raise FileNotFoundError(f"Missing required components in source repo {source_dir}: {missing}")


def patch_gen3c_vae_config(output_dir: Path) -> None:
    """Tag copied VAE config with the Gen3C tokenizer-backed class name."""
    vae_cfg_path = output_dir / "vae" / "config.json"
    if not vae_cfg_path.exists():
        return
    cfg = json.loads(vae_cfg_path.read_text(encoding="utf-8"))
    cfg["_class_name"] = "AutoencoderKLGen3CTokenizer"
    _write_json(vae_cfg_path, cfg)
    print(f"  Patched VAE config class to AutoencoderKLGen3CTokenizer: {vae_cfg_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert GEN3C checkpoint to FastVideo format",
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=(__doc__ or "").partition("format.\n")[2])
    parser.add_argument("--source", help="Path to input .pt checkpoint file")
    parser.add_argument("--output", help="Output directory for converted weights")
    parser.add_argument("--download",
                        help="HuggingFace repo ID to download checkpoint from (e.g., nvidia/GEN3C-Cosmos-7B)")
    parser.add_argument("--filename", default="model.pt",
                        help="Filename to download from HuggingFace (default: model.pt)")
    parser.add_argument("--token", default=os.getenv("HF_TOKEN"), help="HuggingFace token (or set HF_TOKEN env var)")
    parser.add_argument("--analyze", action="store_true", help="Only analyze checkpoint structure, don't convert")
    parser.add_argument("--verbose", action="store_true", help="Print detailed conversion info")
    parser.add_argument("--force", action="store_true", help="Overwrite output directory if it exists")
    parser.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="bf16",
                        help="Output dtype for weights (default: bf16, use fp16 for smaller output)")
    parser.add_argument("--no-mmap", action="store_true",
                        help="Disable memory-mapped loading (not recommended, uses more RAM)")
    parser.add_argument("--components-source",
                        help="Optional local path or HF repo id containing diffusers components "
                        "(vae/text_encoder/tokenizer/scheduler) to copy into output. "
                        "Example: nvidia/Cosmos-Predict2-2B-Video2World")
    parser.add_argument("--components-cache-dir",
                        help="Optional cache/local directory used when downloading --components-source.")
    parser.add_argument("--link-components", action="store_true",
                        help="Create symlinks for components instead of copying (for local sources).")
    parser.add_argument("--components-only", action="store_true",
                        help="Skip transformer conversion and only add "
                        "vae/text_encoder/tokenizer/scheduler into --output.")
    args = parser.parse_args()

    if args.components_only:
        if args.output is None:
            raise ValueError("--output is required with --components-only")
        if args.components_source is None:
            raise ValueError("--components-source is required with --components-only")
        output_dir = Path(args.output)
        if not output_dir.exists():
            raise FileNotFoundError(f"--components-only expected existing output directory: {output_dir}")
        component_source_dir = resolve_model_dir(args.components_source, args.components_cache_dir)
        print("Adding inference components only...")
        add_inference_components(component_source_dir, output_dir, args.link_components)
        patch_gen3c_vae_config(output_dir)
        print(f"Done. Components added to {output_dir}")
        return

    if args.download and args.source:
        raise ValueError("Use either --download or --source, not both")
    if not args.download and not args.source:
        raise ValueError("Either --download or --source is required")
    if not args.analyze and not args.output:
        raise ValueError("--output is required when not using --analyze")

    if args.download:
        checkpoint_path = download_checkpoint(args.download, args.filename, args.token)
    else:
        checkpoint_path = Path(args.source)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    print(f"Loading checkpoint from {checkpoint_path}...")
    state_dict = load_checkpoint(checkpoint_path, mmap=not args.no_mmap)
    if args.analyze:
        analyze_checkpoint(state_dict)
        return

    print(f"\nCheckpoint has {len(state_dict)} tensors")
    total_params = sum(p.numel() for p in state_dict.values())
    print(f"Total parameters: {total_params:,} ({total_params / 1e9:.2f}B)")

    print(f"\nConverting weights to {args.dtype}...")
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    converted, unmapped, skipped = convert_weights(state_dict, verbose=args.verbose, dtype=dtype)
    del state_dict
    gc.collect()

    print("\nConversion summary:")
    print(f"  Converted: {len(converted)} tensors")
    print(f"  Skipped: {len(skipped)} tensors (dynamic/metadata)")
    print(f"  Unmapped: {len(unmapped)} tensors (kept original names)")
    if unmapped:
        print("\nWarning: The following keys were not mapped:")
        for key in unmapped[:20]:
            print(f"  {key}")
        if len(unmapped) > 20:
            print(f"  ... and {len(unmapped) - 20} more")

    output_dir = Path(args.output)
    if output_dir.exists() and not args.force:
        raise FileExistsError(f"Output directory exists: {output_dir}. Use --force to overwrite.")
    output_dir.mkdir(parents=True, exist_ok=True)
    print("\nSaving converted weights...")
    write_component(output_dir, "transformer", converted, TRANSFORMER_CONFIG)
    del converted
    gc.collect()
    _write_json(output_dir / "model_index.json", MODEL_INDEX)
    print(f"\nSaved model_index.json to {output_dir / 'model_index.json'}")

    if args.components_source is not None:
        print("\nAdding inference components...")
        component_source_dir = resolve_model_dir(args.components_source, args.components_cache_dir)
        add_inference_components(component_source_dir, output_dir, args.link_components)
        patch_gen3c_vae_config(output_dir)
    else:
        print("\nNote: Only transformer/model_index were written.")
        print("FastVideo local loading also requires: vae/, text_encoder/, tokenizer/, scheduler/.")
        print("Re-run with --components-source to add them automatically.")

    print(f"\nConversion complete! Output saved to {output_dir}")
    print("\nTo use with FastVideo:")
    print("  from fastvideo.models.dits.gen3c import Gen3CTransformer3DModel")
    print(f"  model = Gen3CTransformer3DModel.from_pretrained('{output_dir}/transformer')")


if __name__ == "__main__":
    main()
