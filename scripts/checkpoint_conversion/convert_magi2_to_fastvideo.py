# SPDX-License-Identifier: Apache-2.0
"""Convert the sand-ai/MAGI-2-preview release into a FastVideo repo.

The release (revision 2dea51b6) is not in Diffusers layout. This script
builds one, without copying the large tensors:

* ``transformer/``  <- ``preview/`` safetensors, linked as-is. The preview
  DiT's native parameter names are the checkpoint's, so no tensor is renamed
  (``Magi2PreviewArchConfig.param_names_mapping`` is the identity). Each
  expert-parallel rank slices the full ``[heads * experts, ...]`` expert
  tensors at load time.
* ``text_encoder/`` <- Qwen3.5-27B (``text_encoder/`` of the release, which is
  byte-identical to ``Qwen/Qwen3.5-27B``). The weights are linked and
  ``config.json`` is flattened to the text tower so FastVideo builds
  ``Qwen3_5TextModel``; the loader drops ``visual.*`` / ``mtp.*``.
* ``tokenizer/``    <- the Qwen3.5 tokenizer files.
* ``vae/``          <- the Wan2.2 (z=48) VAE in Diffusers layout
  (``Wan-AI/Wan2.2-TI2V-5B-Diffusers/vae``). The release ships the same VAE
  as an official ``.pth``; MAGI-2 only uses it to decode video here.
* ``audio_vae/``    <- Stable Audio Open 1.0 ``pretransform.model.*``,
  renamed to FastVideo's ``OobleckVAE`` keys (see ``_oobleck_key``).
* ``scheduler/``    <- ``FlowUniPCMultistepScheduler`` with the preview
  shift (7.0).
* ``transformer_2/`` <- ``refiner/`` safetensors (the 1080p refiner DiT),
  linked as-is; native names, like the preview DiT.
* ``turbo_vae/``    <- the EMA decoder weights of ``turbo_vae/checkpoint.ckpt``
  (the release loads ``ema_state_dict``), ``module.`` prefix stripped, as
  safetensors; the training-only ``aligned_feature_projection_heads`` and the
  optimizer/discriminator state are dropped. The release's JSON config is
  copied as ``config.json``.

``transformer_2/`` and ``turbo_vae/`` are written only when the snapshot has
them; they are loaded with ``refine_enabled=True``.

Usage::

    python scripts/checkpoint_conversion/convert_magi2_to_fastvideo.py \\
        --src /path/to/MAGI-2-preview \\
        --dst /path/to/MAGI-2-preview-FastVideo \\
        [--wan-vae-dir /path/to/Wan2.2-TI2V-5B-Diffusers/vae] \\
        [--text-encoder-dir /path/to/Qwen3.5-27B] [--link symlink]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

MAGI2_REPO = "sand-ai/MAGI-2-preview"
MAGI2_REVISION = "2dea51b64db47ee5b4402d36fd90829a0c58913b"
WAN22_VAE_REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
QWEN35_REPO = "Qwen/Qwen3.5-27B"

# Keys of the release that are intentionally not converted.
SKIPPED_PREFIXES = {
    # Stable Audio Open's diffusion transformer and T5/number conditioners;
    # MAGI-2 only uses the autoencoder (pretransform) to decode audio.
    "model.model.": "Stable Audio DiT, unused by MAGI-2",
    "conditioner.": "Stable Audio conditioners, unused by MAGI-2",
}

# The arch fields written to transformer/config.json; they mirror
# configs/magi2_preview.json and Magi2PreviewArchConfig.
TRANSFORMER_CONFIG: dict[str, Any] = {
    "_class_name": "Magi2PreviewTransformer",
    "num_layers": 40,
    "hidden_size": 3072,
    "head_dim": 128,
    "num_query_groups": 24,
    "video_in_channels": 48,
    "audio_in_channels": 64,
    "text_in_channels": 5120,
    "intermediate_factor": 4,
    "mm_layers": [0, 1, 38, 39],
    "attn_softcap": -1.0,
    "sink_token_num": 1,
    "mhc_num_stream": 4,
    "mhc_alpha_init": 0.01,
    "moe_num_experts": 256,
    "moe_top_k": 6,
    "moe_score_func": "sigmoid",
    "moe_route_norm": True,
    "moe_route_scale": 4.9,
    "moe_layers": list(range(2, 38)),
    "moe_expert_intermediate_size": 1280,
    "moe_shared_expert_intermediate_size": 1280,
    "moe_modality_specific_expert_intermediate_size": 1280,
    "moe_num_heads": 12,
    "moe_router_bias_source": "ema",
    "time_channel_dim": 64,
}

# Mirrors magi2_refiner_arch_config and the window attention of
# magi2_refiner_data_proxy_config in configs/magi2_refiner.json
# (Magi2RefinerArchConfig).
REFINER_CONFIG: dict[str, Any] = {
    "_class_name": "Magi2RefinerTransformer",
    "num_layers": 30,
    "hidden_size": 4096,
    "head_dim": 128,
    "num_query_groups": 8,
    "video_in_channels": 48,
    "audio_in_channels": 64,
    "text_in_channels": 5120,
    "mm_layers": [0, 1, 28, 29],
    "local_attn_layers": list(range(30)),
    "post_norm_layers": [],
    "enable_attn_gating": True,
    "window_block_size": [8, 4, 4],
    "window_block_radius": [2, 2, 2],
}

TURBO_VAE_CONFIG_NAME = "TurboV3-Wan22-TinyShallow_7_7.json"

SCHEDULER_CONFIG: dict[str, Any] = {
    "_class_name": "FlowUniPCMultistepScheduler",
    "num_train_timesteps": 1000,
    "solver_order": 2,
    "prediction_type": "flow_prediction",
    "shift": 7.0,
    "use_dynamic_shifting": False,
    "solver_type": "bh2",
    "lower_order_final": True,
    "final_sigmas_type": "zero",
}

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json",
                   "chat_template.jinja", "generation_config.json")


def _resolve(src: str | None, repo: str, revision: str | None = None, allow: list[str] | None = None) -> Path:
    if src and os.path.isdir(src):
        return Path(src)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=src or repo, revision=revision, allow_patterns=allow))


def _link(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    src = src.resolve()
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass  # cross-device; fall back to a symlink
    if mode in ("hardlink", "symlink"):
        os.symlink(src, dst)
    else:
        shutil.copy2(src, dst)


def _link_safetensors_dir(src_dir: Path, dst_dir: Path, mode: str) -> int:
    count = 0
    for path in sorted(src_dir.iterdir()):
        if path.suffix == ".safetensors" or path.name.endswith(".safetensors.index.json"):
            _link(path, dst_dir / path.name, mode)
            count += path.suffix == ".safetensors"
    if count == 0:
        raise FileNotFoundError(f"No safetensors under {src_dir}")
    return count


def write_transformer(src: Path, dst: Path, mode: str) -> None:
    out = dst / "transformer"
    n = _link_safetensors_dir(src / "preview", out, mode)
    with open(out / "config.json", "w") as f:
        json.dump(TRANSFORMER_CONFIG, f, indent=2)
    print(f"  transformer/: {n} shards linked")


def write_refiner(src: Path, dst: Path, mode: str) -> bool:
    if not any((src / "refiner").glob("*.safetensors")):
        print("  transformer_2/: skipped (no refiner/ shards in the snapshot)")
        return False
    out = dst / "transformer_2"
    n = _link_safetensors_dir(src / "refiner", out, mode)
    with open(out / "config.json", "w") as f:
        json.dump(REFINER_CONFIG, f, indent=2)
    print(f"  transformer_2/: {n} refiner shards linked")
    return True


def write_turbo_vae(src: Path, dst: Path) -> bool:
    turbo_dir = src / "turbo_vae"
    if not (turbo_dir / "checkpoint.ckpt").is_file():
        print("  turbo_vae/: skipped (no turbo_vae/checkpoint.ckpt in the snapshot)")
        return False
    ckpt = torch.load(turbo_dir / "checkpoint.ckpt", map_location="cpu", weights_only=True, mmap=True)
    # The release's get_turbo_vaed: ema_state_dict, else state_dict, else the file itself.
    state = ckpt.get("ema_state_dict") or ckpt.get("state_dict") or ckpt
    decoder = {}
    for key, tensor in state.items():
        key = key[len("module."):] if key.startswith("module.") else key
        if key.startswith("decoder."):
            decoder[key] = tensor.contiguous()
        elif not key.startswith("aligned_feature_projection_heads."):
            raise KeyError(f"Unexpected Turbo VAE key {key}")
    out = dst / "turbo_vae"
    out.mkdir(parents=True, exist_ok=True)
    save_file(decoder, str(out / "diffusion_pytorch_model.safetensors"))
    shutil.copy2(turbo_dir / TURBO_VAE_CONFIG_NAME, out / "config.json")
    print(f"  turbo_vae/: {len(decoder)} decoder tensors extracted")
    return True


def write_text_encoder(text_dir: Path, dst: Path, mode: str) -> None:
    with open(text_dir / "config.json") as f:
        full = json.load(f)
    text_config = dict(full.get("text_config", full))
    text_config.pop("model_type", None)
    text_config.pop("dtype", None)
    text_config["architectures"] = ["Qwen3_5TextModel"]
    text_config["tie_word_embeddings"] = full.get("tie_word_embeddings", text_config.get("tie_word_embeddings"))
    out = dst / "text_encoder"
    n = _link_safetensors_dir(text_dir, out, mode)
    with open(out / "config.json", "w") as f:
        json.dump(text_config, f, indent=2)
    tok = dst / "tokenizer"
    tok.mkdir(parents=True, exist_ok=True)
    for name in TOKENIZER_FILES:
        if (text_dir / name).is_file():
            shutil.copy2(text_dir / name, tok / name)
    print(f"  text_encoder/: {n} shards linked; tokenizer/ copied")


def write_vae(vae_dir: Path, dst: Path, mode: str) -> None:
    out = dst / "vae"
    out.mkdir(parents=True, exist_ok=True)
    _link_safetensors_dir(vae_dir, out, mode)
    shutil.copy2(vae_dir / "config.json", out / "config.json")
    print("  vae/: Wan2.2 z48 VAE linked")


_SNAKE = re.compile(r"\.(alpha|beta)$")


def _oobleck_key(raw: str) -> str | None:
    """``stable_audio_tools`` Oobleck autoencoder key -> FastVideo ``OobleckVAE`` key.

    Encoder: ``layers.0`` conv1, ``layers.1-5`` blocks (res units at
    ``layers.0-2``, snake at 3, strided conv at 4), ``layers.6`` snake,
    ``layers.7`` conv2. Decoder: ``layers.0`` conv1, ``layers.1-5`` blocks
    (snake at 0, transposed conv at 1, res units at 2-4), ``layers.6``
    snake, ``layers.7`` conv2. Residual units: snake, conv(k7), snake,
    conv(k1).
    """
    parts = raw.split(".")
    side = parts[0]
    if side not in ("encoder", "decoder") or parts[1] != "layers":
        return None
    top, rest = int(parts[2]), parts[3:]
    top_names = {0: "conv1", 6: "snake1", 7: "conv2"}
    if top in top_names:
        return ".".join([side, top_names[top], *rest])
    block = f"{side}.block.{top - 1}"
    inner, leaf = int(rest[1]), rest[2:]
    if side == "encoder":
        names = {0: "res_unit1", 1: "res_unit2", 2: "res_unit3", 3: "snake1", 4: "conv1"}
    else:
        names = {0: "snake1", 1: "conv_t1", 2: "res_unit1", 3: "res_unit2", 4: "res_unit3"}
    name = names[inner]
    if name.startswith("res_unit"):
        unit_names = {0: "snake1", 1: "conv1", 2: "snake2", 3: "conv2"}
        return ".".join([block, name, unit_names[int(leaf[1])], *leaf[2:]])
    return ".".join([block, name, *leaf])


def write_audio_vae(sa_dir: Path, dst: Path) -> None:
    with open(sa_dir / "model_config.json") as f:
        model_config = json.load(f)
    pre = model_config["model"]["pretransform"]["config"]
    enc, dec = pre["encoder"]["config"], pre["decoder"]["config"]
    state: dict[str, torch.Tensor] = {}
    prefix = "pretransform.model."
    with safe_open(str(sa_dir / "model.safetensors"), framework="pt") as f:
        for raw in f.keys():
            if not raw.startswith(prefix):
                if not raw.startswith(tuple(SKIPPED_PREFIXES)):
                    raise KeyError(f"Unexpected Stable Audio key {raw}")
                continue
            key = _oobleck_key(raw[len(prefix):])
            if key is None:
                raise KeyError(f"No OobleckVAE mapping for {raw}")
            tensor = f.get_tensor(raw)
            if _SNAKE.search(key):
                tensor = tensor.reshape(1, -1, 1)  # Snake parameters are [1, C, 1] in FastVideo
            state[key] = tensor.contiguous()
    config = {
        "_class_name": "AutoencoderOobleck",
        "encoder_hidden_size": enc["channels"],
        "downsampling_ratios": enc["strides"],
        "channel_multiples": enc["c_mults"],
        "decoder_channels": dec["channels"],
        "decoder_input_channels": dec["latent_dim"],
        "audio_channels": pre.get("io_channels", 2),
        "sampling_rate": model_config.get("sample_rate", 44100),
    }
    out = dst / "audio_vae"
    out.mkdir(parents=True, exist_ok=True)
    save_file(state, str(out / "diffusion_pytorch_model.safetensors"))
    with open(out / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    print(f"  audio_vae/: {len(state)} tensors renamed to OobleckVAE keys")


def write_scheduler(dst: Path) -> None:
    out = dst / "scheduler"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "scheduler_config.json", "w") as f:
        json.dump(SCHEDULER_CONFIG, f, indent=2)


def write_model_index(dst: Path, refiner: bool = False, turbo_vae: bool = False) -> None:
    index = {
        "_class_name": "Magi2Pipeline",
        "_diffusers_version": "0.33.0",
        "_fastvideo_converted_from": f"{MAGI2_REPO}@{MAGI2_REVISION}",
        "transformer": ["diffusers", "Magi2PreviewTransformer"],
        "text_encoder": ["transformers", "Qwen3_5TextModel"],
        "tokenizer": ["transformers", "AutoTokenizer"],
        "vae": ["diffusers", "AutoencoderKLWan"],
        "scheduler": ["diffusers", "FlowUniPCMultistepScheduler"],
        # Loaded by Magi2Pipeline itself (lazy OobleckVAE), not the generic
        # audio loader; a plain string keeps the base loader from touching it.
        "audio_vae": "audio_vae",
    }
    if refiner:
        # Loaded only with refine_enabled=True.
        index["transformer_2"] = ["diffusers", "Magi2RefinerTransformer"]
    if turbo_vae:
        # Loaded by Magi2Pipeline itself, like audio_vae.
        index["turbo_vae"] = "turbo_vae"
    with open(dst / "model_index.json", "w") as f:
        json.dump(index, f, indent=2)


def convert(src: str | None, dst: str, wan_vae_dir: str | None, text_encoder_dir: str | None, mode: str) -> None:
    src_dir = _resolve(src, MAGI2_REPO, MAGI2_REVISION,
                       ["preview/*", "refiner/*", "turbo_vae/*", "stable-audio-open-1.0/*", "text_encoder/*.json", "*.md"])
    dst_dir = Path(dst)
    dst_dir.mkdir(parents=True, exist_ok=True)
    print(f"src: {src_dir}\ndst: {dst_dir}")

    text_dir = Path(text_encoder_dir) if text_encoder_dir else src_dir / "text_encoder"
    if not any(text_dir.glob("*.safetensors")):
        print(f"  {text_dir} has no weights; using {QWEN35_REPO}")
        text_dir = _resolve(None, QWEN35_REPO)
    vae_dir = Path(wan_vae_dir) if wan_vae_dir else _resolve(None, WAN22_VAE_REPO, allow=["vae/*"]) / "vae"

    write_transformer(src_dir, dst_dir, mode)
    refiner = write_refiner(src_dir, dst_dir, mode)
    write_text_encoder(text_dir, dst_dir, mode)
    write_vae(vae_dir, dst_dir, mode)
    write_audio_vae(src_dir / "stable-audio-open-1.0", dst_dir)
    turbo_vae = write_turbo_vae(src_dir, dst_dir)
    write_scheduler(dst_dir)
    write_model_index(dst_dir, refiner=refiner, turbo_vae=turbo_vae)
    print("done")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--src", default=None, help=f"Local snapshot of {MAGI2_REPO} (downloaded if omitted)")
    parser.add_argument("--dst", required=True)
    parser.add_argument("--wan-vae-dir", default=None, help="Diffusers Wan2.2 z48 vae/ directory")
    parser.add_argument("--text-encoder-dir", default=None, help="Qwen3.5-27B directory with safetensors")
    parser.add_argument("--link", choices=("hardlink", "symlink", "copy"), default="hardlink")
    args = parser.parse_args()
    convert(args.src, args.dst, args.wan_vae_dir, args.text_encoder_dir, args.link)


if __name__ == "__main__":
    main()
