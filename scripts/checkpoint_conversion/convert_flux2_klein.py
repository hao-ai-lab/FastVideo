#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# pyright: reportAny=false, reportExplicitAny=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnusedCallResult=false
"""Convert FLUX.2 Klein weights into a FastVideo-loadable layout.

The published ``black-forest-labs/FLUX.2-klein-4B`` repo contains two useful
transformer surfaces:

* ``flux-2-klein-4b.safetensors``: BFL's compact raw transformer checkpoint.
  Its double-stream attention projections are fused as ``img_attn.qkv`` and
  ``txt_attn.qkv``.
* ``transformer/diffusion_pytorch_model.safetensors``: Diffusers/FastVideo
  names. These keys already match ``Flux2Transformer2DModel.state_dict()``.

By default this script prefers the raw root checkpoint when present, converts it
to the FastVideo native transformer key surface, reloads/resaves the VAE, copies
the HF-backed Qwen3 text encoder/tokenizer and scheduler, and emits a standard
Diffusers-style FastVideo repo:

    <dst>/
      model_index.json
      transformer/{config.json,diffusion_pytorch_model*.safetensors}
      vae/{config.json,diffusion_pytorch_model*.safetensors}
      text_encoder/...
      tokenizer/...
      scheduler/scheduler_config.json

Qwen3 and Mistral3 are intentionally copied as Transformers passthrough
components in the standard layout: ``qwen3.py`` and ``mistral3.py`` both route
Flux2 text encoding through ``from_pretrained_local()`` for exact HF parity.

Example:
    python scripts/checkpoint_conversion/convert_flux2_klein.py \
        --src black-forest-labs/FLUX.2-klein-4B \
        --dst converted_weights/flux2-klein-4b-fastvideo \
        --overwrite
"""

from __future__ import annotations

import argparse, json, os, re, shutil
from collections import OrderedDict
from pathlib import Path

import torch
from safetensors import safe_open

try:
    from huggingface_hub import save_torch_state_dict, snapshot_download
except ImportError:
    save_torch_state_dict = snapshot_download = None

DEFAULT_REPO_ID = "black-forest-labs/FLUX.2-klein-4B"
RAW_TRANSFORMER_FILENAME = "flux-2-klein-4b.safetensors"
DIFFUSION_WEIGHTS_BASENAME = "diffusion_pytorch_model"
BASE_SNAPSHOT_ALLOW_PATTERNS = (
    "model_index.json", "transformer/config.json", "vae/config.json", "vae/*.safetensors",
    "vae/*.safetensors.index.json", "text_encoder/*", "tokenizer/*", "scheduler/*",
)

DEFAULT_MODEL_INDEX = {
    "_class_name": "Flux2KleinPipeline",
    "_diffusers_version": "0.37.0.dev0",
    "is_distilled": True,
    "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    "text_encoder": ["transformers", "Qwen3ForCausalLM"],
    "tokenizer": ["transformers", "Qwen2TokenizerFast"],
    "transformer": ["diffusers", "Flux2Transformer2DModel"],
    "vae": ["diffusers", "AutoencoderKLFlux2"],
}
DEFAULT_SCHEDULER_CONFIG = {
    "_class_name": "FlowMatchEulerDiscreteScheduler", "_diffusers_version": "0.37.0.dev0",
    "base_image_seq_len": 256, "base_shift": 0.5, "invert_sigmas": False, "max_image_seq_len": 4096,
    "max_shift": 1.15, "num_train_timesteps": 1000, "shift": 3.0, "shift_terminal": None,
    "stochastic_sampling": False, "time_shift_type": "exponential", "use_beta_sigmas": False,
    "use_dynamic_shifting": True, "use_exponential_sigmas": False, "use_karras_sigmas": False,
}

# Raw BFL name -> FastVideo name.
TRANSFORMER_KEY_MAP = {
    "img_in.weight": "x_embedder.weight",
    "txt_in.weight": "context_embedder.weight",
    "time_in.in_layer.weight": "time_guidance_embed.timestep_embedder.linear_1.weight",
    "time_in.out_layer.weight": "time_guidance_embed.timestep_embedder.linear_2.weight",
    "double_stream_modulation_img.lin.weight": "double_stream_modulation_img.linear.weight",
    "double_stream_modulation_txt.lin.weight": "double_stream_modulation_txt.linear.weight",
    "single_stream_modulation.lin.weight": "single_stream_modulation.linear.weight",
    "final_layer.adaLN_modulation.1.weight": "norm_out.linear.weight",
    "final_layer.linear.weight": "proj_out.weight",
}
TRANSFORMER_BLOCK_KEY_MAP = {
    "double_blocks": ("transformer_blocks", {
        "img_attn.proj.weight": "attn.to_out.0.weight",
        "txt_attn.proj.weight": "attn.to_add_out.weight",
        "img_attn.norm.query_norm.scale": "attn.norm_q.weight",
        "img_attn.norm.key_norm.scale": "attn.norm_k.weight",
        "txt_attn.norm.query_norm.scale": "attn.norm_added_q.weight",
        "txt_attn.norm.key_norm.scale": "attn.norm_added_k.weight",
        "img_mlp.0.weight": "ff.linear_in.weight",
        "img_mlp.2.weight": "ff.linear_out.weight",
        "txt_mlp.0.weight": "ff_context.linear_in.weight",
        "txt_mlp.2.weight": "ff_context.linear_out.weight",
    }),
    "single_blocks": ("single_transformer_blocks", {
        "linear1.weight": "attn.to_qkv_mlp_proj.weight",
        "linear2.weight": "attn.to_out.weight",
        "norm.query_norm.scale": "attn.norm_q.weight",
        "norm.key_norm.scale": "attn.norm_k.weight",
    }),
}
# Fused double-stream QKV projections, split into three.
QKV_KEY_MAP = {
    "img_attn.qkv.weight": ("to_q", "to_k", "to_v"),
    "txt_attn.qkv.weight": ("add_q_proj", "add_k_proj", "add_v_proj"),
}
TRANSFORMER_REQUIRED_KEYS = tuple(TRANSFORMER_KEY_MAP.values())
VAE_REQUIRED_KEYS = (
    "encoder.conv_in.weight", "decoder.conv_out.weight", "quant_conv.weight", "post_quant_conv.weight",
    "bn.running_mean", "bn.running_var",
)


class ConversionError(RuntimeError):
    pass


def _resolve_hf_token() -> str | None:
    try:
        from fastvideo.utils import resolve_hf_token

        return resolve_hf_token() or None
    except Exception:
        return os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None


def _resolve_src(src: str, revision: str | None, cache_dir: str | None, transformer_source: str) -> Path:
    local = Path(src).expanduser()
    if local.exists():
        return local
    if snapshot_download is None:
        raise ConversionError("huggingface_hub is required when --src is a repo id")
    if transformer_source == "diffusers":
        transformer_patterns = ("transformer/*.safetensors", "transformer/*.safetensors.index.json")
    else:
        transformer_patterns = (RAW_TRANSFORMER_FILENAME, )
    return Path(
        snapshot_download(repo_id=src, revision=revision, cache_dir=cache_dir, token=_resolve_hf_token(),
                          allow_patterns=[*BASE_SNAPSHOT_ALLOW_PATTERNS, *transformer_patterns]))


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _prepare_output_dir(dst: Path, overwrite: bool) -> None:
    if dst.exists() and any(dst.iterdir()):
        if not overwrite:
            raise FileExistsError(f"Output directory is not empty: {dst}. Pass --overwrite to replace it.")
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)


def _find_safetensors_files(component_dir: Path) -> list[Path]:
    if component_dir.is_file():
        return [component_dir]
    index_path = component_dir / f"{DIFFUSION_WEIGHTS_BASENAME}.safetensors.index.json"
    if index_path.exists():
        return sorted({component_dir / shard for shard in _read_json(index_path)["weight_map"].values()})
    single = component_dir / f"{DIFFUSION_WEIGHTS_BASENAME}.safetensors"
    return [single] if single.exists() else sorted(component_dir.glob("*.safetensors"))


def _load_safetensors(files: list[Path]) -> OrderedDict[str, torch.Tensor]:
    if not files:
        raise FileNotFoundError("No safetensors files found")
    state = OrderedDict()
    for file in files:
        with safe_open(str(file), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key in state:
                    raise ConversionError(f"Duplicate tensor key {key!r} while reading {file}")
                state[key] = handle.get_tensor(key)
    return state


def _write_state_dict(state: OrderedDict[str, torch.Tensor], output_dir: Path, max_shard_size: str) -> None:
    if save_torch_state_dict is None:
        raise ConversionError("huggingface_hub.save_torch_state_dict is required to write sharded safetensors")
    output_dir.mkdir(parents=True, exist_ok=True)
    save_torch_state_dict(state, output_dir, filename_pattern=DIFFUSION_WEIGHTS_BASENAME + "{suffix}.safetensors",
                          max_shard_size=max_shard_size, metadata={"format": "pt"}, safe_serialization=True)


def convert_raw_transformer(raw_state: OrderedDict[str, torch.Tensor]) -> OrderedDict[str, torch.Tensor]:
    converted, unexpected = OrderedDict(), []
    for key, value in raw_state.items():
        match = re.fullmatch(r"(double_blocks|single_blocks)\.(\d+)\.(.*)", key)
        stack, block, name = match.groups() if match else (None, None, None)
        if key in TRANSFORMER_KEY_MAP:
            converted[TRANSFORMER_KEY_MAP[key]] = value
        elif stack == "double_blocks" and name in QKV_KEY_MAP:
            if value.shape[0] % 3 != 0:
                raise ConversionError(f"Expected first dim divisible by 3 for {key}, got {tuple(value.shape)}")
            for proj, weight in zip(QKV_KEY_MAP[name], torch.chunk(value, 3, dim=0)):
                converted[f"transformer_blocks.{block}.attn.{proj}.weight"] = weight
        elif match and name in TRANSFORMER_BLOCK_KEY_MAP[stack][1]:
            new_stack, names = TRANSFORMER_BLOCK_KEY_MAP[stack]
            converted[f"{new_stack}.{block}.{names[name]}"] = value
        else:
            unexpected.append(key)
    if unexpected:
        raise ConversionError("Unmapped raw Flux2 Klein transformer keys:\n" + "\n".join(f"  - {k}" for k in unexpected))
    return converted


def convert_diffusers_transformer(state: OrderedDict[str, torch.Tensor]) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict((key.removeprefix("transformer."), value) for key, value in state.items())


def _block_count(state: OrderedDict[str, torch.Tensor], prefix: str) -> int:
    ids = (key[len(prefix):].split(".", 1)[0] for key in state if key.startswith(prefix))
    return max((int(i) + 1 for i in ids if i.isdigit()), default=0)


def _validate_required_keys(component: str, state: OrderedDict[str, torch.Tensor], required: tuple[str, ...]) -> None:
    missing = [key for key in required if key not in state]
    if missing:
        raise ConversionError(f"{component} conversion missing required keys: {missing}")


def _validate_transformer(state: OrderedDict[str, torch.Tensor]) -> None:
    _validate_required_keys("transformer", state, TRANSFORMER_REQUIRED_KEYS)
    raw_leftovers = [key for key in state if key.startswith(("double_blocks.", "single_blocks."))]
    if raw_leftovers:
        raise ConversionError(f"Raw transformer keys leaked into output: {raw_leftovers[:8]}")
    print(f"  transformer keys: {len(state)} total, {_block_count(state, 'transformer_blocks.')} double blocks, "
          f"{_block_count(state, 'single_transformer_blocks.')} single blocks")


def _component_config(src_dir: Path, component: str, class_name: str) -> dict:
    config_path = src_dir / component / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing {component} config: {config_path}")
    config = _read_json(config_path)
    config["_class_name"] = class_name
    config.pop("_name_or_path", None)
    return config


def _build_model_index(src_dir: Path, source_label: str) -> dict:
    index_path = src_dir / "model_index.json"
    index = _read_json(index_path) if index_path.exists() else dict(DEFAULT_MODEL_INDEX)
    index.update({k: v for k, v in DEFAULT_MODEL_INDEX.items() if k != "_diffusers_version"},
                 _fastvideo_converted_from=source_label)
    return index


def _select_transformer_source(src_dir: Path, mode: str) -> tuple[str, Path]:
    if src_dir.is_file():
        if mode == "diffusers":
            raise FileNotFoundError(f"Cannot use --transformer-source diffusers with a file source: {src_dir}")
        return "raw", src_dir
    raw_path = src_dir / RAW_TRANSFORMER_FILENAME
    diffusers_dir = src_dir / "transformer"
    if mode != "diffusers" and raw_path.exists():
        return "raw", raw_path
    if mode == "raw":
        raise FileNotFoundError(f"Requested raw transformer but missing {raw_path}")
    if diffusers_dir.is_dir():
        return "diffusers", diffusers_dir
    if mode == "diffusers":
        raise FileNotFoundError(f"Requested diffusers transformer but missing {diffusers_dir}")
    raise FileNotFoundError(f"Missing transformer weights under {src_dir}")


def convert(src: str, dst: str, revision: str | None, cache_dir: str | None, max_shard_size: str,
            transformer_source: str, overwrite: bool) -> None:
    resolved_src = _resolve_src(src, revision, cache_dir, transformer_source)
    src_dir = resolved_src.parent if resolved_src.is_file() else resolved_src
    dst_dir = Path(dst).expanduser()
    _prepare_output_dir(dst_dir, overwrite)
    print(f"src: {src_dir}")
    print(f"dst: {dst_dir}")

    print("\n[1/5] Converting transformer:")
    source_kind, source_path = _select_transformer_source(resolved_src, transformer_source)
    if source_kind == "raw":
        print(f"  using raw BFL transformer: {source_path.name}")
        state = convert_raw_transformer(_load_safetensors([source_path]))
    else:
        print("  using Diffusers transformer subfolder")
        state = convert_diffusers_transformer(_load_safetensors(_find_safetensors_files(source_path)))
    _validate_transformer(state)
    _write_state_dict(state, dst_dir / "transformer", max_shard_size)
    _write_json(dst_dir / "transformer" / "config.json",
                _component_config(src_dir, "transformer", "Flux2Transformer2DModel"))

    print("\n[2/5] Converting VAE:")
    state = _load_safetensors(_find_safetensors_files(src_dir / "vae"))
    _validate_required_keys("vae", state, VAE_REQUIRED_KEYS)
    print(f"  vae keys: {len(state)} total")
    _write_state_dict(state, dst_dir / "vae", max_shard_size)
    _write_json(dst_dir / "vae" / "config.json", _component_config(src_dir, "vae", "AutoencoderKLFlux2"))

    print("\n[3/5] Copying HF-backed encoders/tokenizer/scheduler:")
    # Current FastVideo Flux2 text encoders intentionally use HF passthrough:
    # Qwen3ForCausalLM.from_pretrained_local() and Mistral3ForConditionalGeneration.from_pretrained_local().
    # Rewriting their weights to native fused QKV names would make the standard loader call the wrong HF class.
    for subfolder in ("text_encoder", "tokenizer", "scheduler"):
        if (src_dir / subfolder).is_dir():
            shutil.copytree(src_dir / subfolder, dst_dir / subfolder)
            print(f"  copied {subfolder}/")
        elif subfolder == "scheduler":
            _write_json(dst_dir / "scheduler" / "scheduler_config.json", DEFAULT_SCHEDULER_CONFIG)
            print("  wrote default scheduler/scheduler_config.json")
        else:
            raise FileNotFoundError(f"Missing passthrough subfolder: {src_dir / subfolder}")

    print("\n[4/5] Writing model_index.json:")
    _write_json(dst_dir / "model_index.json", _build_model_index(src_dir, src))
    print("  wrote model_index.json")

    print("\n[5/5] Summary:")
    print("  transformer mapping: " +
          ("raw BFL -> FastVideo native" if source_kind == "raw" else "Diffusers/FastVideo identity"))
    print("  vae mapping: Diffusers/FastVideo identity")
    print("  text encoder mapping: HF Qwen3 passthrough (FastVideo loader uses from_pretrained_local)")
    print(f"  max shard size: {max_shard_size}")
    print("Done.")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n", 1)[0])
    parser.add_argument("--src", default=DEFAULT_REPO_ID, help="HF repo id or local Flux2 Klein snapshot directory")
    parser.add_argument("--dst", required=True, help="Output directory for the FastVideo Diffusers-style repo")
    parser.add_argument("--revision", help="Optional HF revision for --src repo id")
    parser.add_argument("--cache-dir", help="Optional Hugging Face cache directory")
    parser.add_argument("--max-shard-size", default="5GB", help="Maximum output shard size")
    parser.add_argument("--transformer-source", choices=("auto", "raw", "diffusers"), default="auto",
                        help="auto prefers flux-2-klein-4b.safetensors when present, else transformer/")
    parser.add_argument("--overwrite", action="store_true", help="Replace a non-empty output directory")
    convert(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
