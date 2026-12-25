# SPDX-License-Identifier: Apache-2.0
"""
Convert LTX-2 weights to FastVideo naming conventions and split by component.

LTX 2 conversion requires two huggingface models:
- LTX 2 model
- Gemma model

Example usage:
    python scripts/checkpoint_conversion/convert_ltx2_weights.py \\
        --source "<PATH_TO_LOCAL_REPO>/Lightricks/LTX-2/ltx-2-19b-dev.safetensors" \\
        --output "converted_weights/ltx2-base" \\
        --class-name "LTX2Transformer3DModel" \\
        --pipeline-class-name "LTX2Pipeline" \\
        --diffusers-version "0.33.0.dev0" \\
        --gemma-path "<PATH_TO_LOCAL_REPO>/google/gemma-3-12b-it"

LTX-2.5 uses separate official component files. Convert that layout with:

    python scripts/checkpoint_conversion/convert_ltx2_weights.py \
        --transformer-source diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors \
        --text-encoder-source text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors \
        --vae-source vae/ltx-2.5-video-vae-conv-bf16.safetensors \
        --audio-vae-source vae/ltx-2.5-audio-vae-bf16.safetensors \
        --spatial-upscaler-source latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors \
        --distilled-lora-source loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors \
        --variant dev \
        --output converted_weights/ltx2-5-dev
"""

from __future__ import annotations

import argparse, glob, json, os, shutil
from collections import OrderedDict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

try:
    from huggingface_hub import snapshot_download
except ImportError:  # pragma: no cover - optional dependency
    snapshot_download = None

COMPONENT_PREFIXES: dict[str, tuple[str, ...]] = {
    "transformer": ("model.diffusion_model.", ),
    "vae": ("vae.", ),
    "audio_vae": ("audio_vae.", ),
    "vocoder": ("vocoder.", ),
    "text_embedding_projection": ("text_embedding_projection.", "model.text_embedding_projection."),
}

PACKED_GEMMA_CONFIG_METADATA_KEY = "gemma_config"
PACKED_GEMMA_TOKENIZER_KEY = "tokenizer_json"
PACKED_GEMMA_ASSET_PREFIX = "hf_asset__"

SPLIT_SOURCE_ARGUMENTS = (
    "transformer_source", "text_encoder_source", "vae_source", "audio_vae_source", "spatial_upscaler_source",
)

TEXT_PROJECTION_PREFIXES: dict[str, str] = {
    "text_embedding_projection.aggregate_embed.": "feature_extractor_linear.aggregate_embed.",
    "text_embedding_projection.video_aggregate_embed.": "video_feature_extractor_linear.",
    "text_embedding_projection.audio_aggregate_embed.": "audio_feature_extractor_linear.",
}
TEXT_PROJECTION_PREFIXES.update({f"model.{old}": new for old, new in TEXT_PROJECTION_PREFIXES.items()})

TEXT_CONNECTOR_PREFIXES: dict[str, str] = {
    "model.diffusion_model.video_embeddings_connector.": "embeddings_connector.",
    "model.diffusion_model.audio_embeddings_connector.": "audio_embeddings_connector.",
    "model.diffusion_model.embeddings_connector.": "embeddings_connector.",
    "video_embeddings_connector.": "embeddings_connector.",
    "audio_embeddings_connector.": "audio_embeddings_connector.",
}

TRANSFORMER_CONFIG_KEYS = frozenset((
    "num_attention_heads", "attention_head_dim", "num_layers", "cross_attention_dim", "caption_channels", "norm_eps",
    "attention_type", "positional_embedding_theta", "positional_embedding_max_pos", "timestep_scale_multiplier",
    "use_middle_indices_grid", "rope_type", "frequencies_precision", "in_channels", "out_channels",
    "audio_num_attention_heads", "audio_attention_head_dim", "audio_in_channels", "audio_out_channels",
    "audio_cross_attention_dim", "audio_positional_embedding_max_pos", "av_ca_timestep_scale_multiplier",
    # LTX-2.3 architecture extensions.
    "cross_attention_adaln", "caption_proj_before_connector", "apply_gated_attention",
    "caption_projection_first_linear", "caption_proj_input_norm", "caption_projection_second_linear",
    "connector_num_attention_heads", "connector_attention_head_dim", "connector_num_layers",
    "audio_connector_num_attention_heads", "audio_connector_attention_head_dim", "audio_connector_num_layers",
    "connector_positional_embedding_max_pos", "connector_apply_gated_attention", "connector_ff_bias",
    # LTX-2.5 architecture extensions. Defaults live in the native model
    # config, so preserving an explicit False is important.
    "use_prompt_adaln_single", "ff_bias", "audio_ff_bias", "use_keyframes_abs_pos_embedding",
))

TOKENIZER_FILE_NAMES = (
    "tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
    "chat_template.json", "chat_template.jinja", "preprocessor_config.json", "processor_config.json",
)


def _find_shards(model_path: Path) -> list[Path]:
    if model_path.is_file():
        return [model_path]
    index_files = list(model_path.glob("*.safetensors.index.json"))
    if index_files:
        index = json.loads(index_files[0].read_text(encoding="utf-8"))
        return sorted({model_path / shard for shard in index["weight_map"].values()})
    return sorted(Path(p) for p in glob.glob(str(model_path / "*.safetensors")))


def _require_shards(source_path: Path) -> list[Path]:
    shards = _find_shards(source_path)
    if not shards:
        raise FileNotFoundError(f"No safetensors found in {source_path}")
    return shards


def _load_weights(shards: list[Path]) -> dict[str, torch.Tensor]:
    weights: dict[str, torch.Tensor] = {}
    for shard in shards:
        weights.update(load_file(str(shard)))
    return weights


def _read_safetensors_metadata(path: Path) -> dict[str, str]:
    with safe_open(str(path), framework="pt") as f:
        return dict(f.metadata() or {})


def _source_metadata_config(source_path: Path) -> dict:
    return json.loads(_read_safetensors_metadata(_require_shards(source_path)[0]).get("config", "{}"))


def _metadata_config_for_component(metadata_config: dict, component_name: str) -> dict:
    component_config = metadata_config.get(component_name)
    return component_config if isinstance(component_config, dict) else metadata_config


def _filter_transformer_config(config: dict) -> dict:
    filtered = {k: v for k, v in config.get("transformer", {}).items() if k in TRANSFORMER_CONFIG_KEYS}
    if "frequencies_precision" in filtered:
        filtered["double_precision_rope"] = filtered.pop("frequencies_precision") == "float64"
    return filtered


def _build_text_embedding_projection_config(gemma_model_path: str = "") -> dict:
    return {
        "architectures": ["LTX2GemmaTextEncoderModel"],
        "hidden_size": 3840,
        "num_hidden_layers": 48,
        "num_attention_heads": 30,
        "text_len": 1024,
        "pad_token_id": 0,
        "eos_token_id": 2,
        "gemma_model_path": gemma_model_path,
        "gemma_dtype": "bfloat16",
        "padding_side": "left",
        "feature_extractor_in_features": 3840 * 49,
        "feature_extractor_out_features": 3840,
        "connector_num_attention_heads": 30,
        "connector_attention_head_dim": 128,
        "connector_num_layers": 2,
        "connector_positional_embedding_theta": 10000.0,
        "connector_positional_embedding_max_pos": [4096],
        "connector_rope_type": "split",
        "connector_double_precision_rope": True,
        "connector_num_learnable_registers": 128,
    }


def _build_split_text_encoder_config(transformer_config: dict, gemma_config: dict) -> dict:
    text_config = _metadata_config_for_component(gemma_config, "text_config")

    def text_int(key: str, default: int) -> int:
        return int(text_config.get(key, default))

    def dit_int(key: str, default: int) -> int:
        return int(transformer_config.get(key, default))

    def dit_bool(key: str, default: bool) -> bool:
        return bool(transformer_config.get(key, default))

    hidden_size, num_hidden_layers = text_int("hidden_size", 3840), text_int("num_hidden_layers", 48)
    video_inner_dim = dit_int("num_attention_heads", 30) * dit_int("attention_head_dim", 128)
    audio_inner_dim = dit_int("audio_num_attention_heads", 30) * dit_int("audio_attention_head_dim", 128)
    connector_heads = dit_int("connector_num_attention_heads", 30)
    connector_head_dim = dit_int("connector_attention_head_dim", 128)
    connector_layers = dit_int("connector_num_layers", 2)

    eos_token_id = gemma_config.get("eos_token_id", text_config.get("eos_token_id", 2))
    if isinstance(eos_token_id, list):
        eos_token_id = eos_token_id[0] if eos_token_id else 2
    return {
        **_build_text_embedding_projection_config(gemma_model_path="gemma"),
        "hidden_size": hidden_size,
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": text_int("num_attention_heads", 30),
        # The packed LTX tokenizer always pads/truncates to 1024 regardless of
        # the Gemma backbone's much larger context window.
        "text_len": 1024,
        "pad_token_id": int(gemma_config.get("pad_token_id", text_config.get("pad_token_id", 0)) or 0),
        "bos_token_id": int(gemma_config.get("bos_token_id", text_config.get("bos_token_id", 2)) or 2),
        "eos_token_id": int(eos_token_id),
        "feature_extractor_in_features": hidden_size * (num_hidden_layers + 1),
        "feature_extractor_out_features": video_inner_dim,
        "video_feature_extractor_out_features": video_inner_dim,
        "audio_feature_extractor_out_features": audio_inner_dim,
        "caption_proj_before_connector": dit_bool("caption_proj_before_connector", False),
        "caption_projection_first_linear": dit_bool("caption_projection_first_linear", True),
        "caption_proj_input_norm": dit_bool("caption_proj_input_norm", True),
        "caption_projection_second_linear": dit_bool("caption_projection_second_linear", True),
        "connector_num_attention_heads": connector_heads,
        "connector_attention_head_dim": connector_head_dim,
        "connector_num_layers": connector_layers,
        "audio_connector_num_attention_heads": dit_int("audio_connector_num_attention_heads", connector_heads),
        "audio_connector_attention_head_dim": dit_int("audio_connector_attention_head_dim", connector_head_dim),
        "audio_connector_num_layers": dit_int("audio_connector_num_layers", connector_layers),
        "connector_positional_embedding_max_pos": transformer_config.get(
            "connector_positional_embedding_max_pos", [4096]),
        "connector_rope_type": transformer_config.get("rope_type", "split"),
        "connector_apply_gated_attention": dit_bool("connector_apply_gated_attention", False),
        "connector_ff_bias": dit_bool("connector_ff_bias", True),
        "connector_double_precision_rope": transformer_config.get("frequencies_precision") == "float64",
    }


def _tensor_to_bytes(tensor: torch.Tensor, key: str) -> bytes:
    if tensor.dtype != torch.uint8 or tensor.ndim != 1:
        raise ValueError(f"Packed Gemma asset {key!r} must be a 1-D uint8 tensor, got {tensor.dtype} {tensor.shape}.")
    return bytes(tensor.cpu().tolist())


def _replace_prefix(key: str, prefixes: dict[str, str]) -> str | None:
    for prefix, replacement in prefixes.items():
        if key.startswith(prefix):
            return replacement + key[len(prefix):]
    return None


def _strip_first_matching_prefix(key: str, prefixes: tuple[str, ...]) -> str:
    stripped = _replace_prefix(key, dict.fromkeys(prefixes, ""))
    return key if stripped is None else stripped


def _map_packed_gemma_weight_key(key: str) -> str:
    """Map the official Comfy-flat Gemma 4 pack back to HF key names.

    The official packer flattens the language tower and renames vision/audio
    components. Already-HF keys pass through unchanged so repacked checkpoints
    are also accepted.
    """
    if key.startswith(("model.language_model.", "model.vision_embedder.")):
        return key
    if key.startswith(("model.layers.", "model.embed_tokens.", "model.norm.")):
        return "model.language_model." + key.removeprefix("model.")
    return _replace_prefix(key, {"vision_model.": "model.vision_embedder.",
                                 "multi_modal_projector.": "model.embed_vision.",
                                 "audio_projector.": "model.embed_audio."}) or key


def _route_text_projection_key(key: str) -> str | None:
    return _replace_prefix(key, {**TEXT_PROJECTION_PREFIXES, **TEXT_CONNECTOR_PREFIXES})


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _unpack_packed_gemma(source_path: Path, output_dir: Path) -> tuple[OrderedDict, dict]:
    shards = _find_shards(source_path)
    if len(shards) != 1:
        raise ValueError("Packed LTX-2.5 text encoder must resolve to exactly one safetensors file.")
    source_file = shards[0]
    raw_gemma_config = _read_safetensors_metadata(source_file).get(PACKED_GEMMA_CONFIG_METADATA_KEY)
    if raw_gemma_config is None:
        raise ValueError(
            f"Packed text encoder {source_file} is missing {PACKED_GEMMA_CONFIG_METADATA_KEY!r} metadata.")
    gemma_config = json.loads(raw_gemma_config)

    gemma_weights, projection_weights = OrderedDict(), OrderedDict()
    tokenizer_assets: dict[str, bytes] = {}
    for key, tensor in _load_weights(shards).items():
        projection_key = _route_text_projection_key(key)
        if projection_key is not None:
            projection_weights[projection_key] = tensor
        elif key == PACKED_GEMMA_TOKENIZER_KEY:
            tokenizer_assets["tokenizer.json"] = _tensor_to_bytes(tensor, key)
        elif key.startswith(PACKED_GEMMA_ASSET_PREFIX):
            asset_name = key.removeprefix(PACKED_GEMMA_ASSET_PREFIX)
            # Untrusted safetensors keys must not escape the output tree:
            # reject separators and dot-segments so the joined path stays a
            # single file name inside the target tokenizer directories.
            if not asset_name or asset_name in {".", ".."} or "/" in asset_name or "\\" in asset_name:
                raise ValueError(f"Unsafe packed Gemma asset name {asset_name!r} from tensor key {key!r}.")
            tokenizer_assets[asset_name] = _tensor_to_bytes(tensor, key)
        else:
            gemma_weights[_map_packed_gemma_weight_key(key)] = tensor

    if not gemma_weights:
        raise ValueError(f"Packed text encoder {source_file} did not contain Gemma model weights.")
    if "tokenizer.json" not in tokenizer_assets:
        raise ValueError(f"Packed text encoder {source_file} did not contain tokenizer_json.")

    gemma_dir, tokenizer_dir = output_dir / "text_encoder" / "gemma", output_dir / "tokenizer"
    gemma_dir.mkdir(parents=True, exist_ok=True)
    save_file(gemma_weights, str(gemma_dir / "model.safetensors"))
    _write_json(gemma_dir / "config.json", gemma_config)
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    for asset_name, asset_bytes in tokenizer_assets.items():
        (gemma_dir / asset_name).write_bytes(asset_bytes)
        (tokenizer_dir / asset_name).write_bytes(asset_bytes)
    return projection_weights, gemma_config


def _wrap_component_config(component_name: str, component_config: dict | None, class_name: str) -> dict | None:
    if component_config is None:
        return None
    return {component_name: component_config, "_class_name": class_name}


def _split_component_weights(weights: dict[str, torch.Tensor]) -> dict[str, OrderedDict]:
    # The video/audio connectors live under the diffusion model but belong to the text encoder.
    connectors = {
        "model.diffusion_model.audio_embeddings_connector.": "audio_embeddings_connector.",
        "model.diffusion_model.video_embeddings_connector.": "embeddings_connector.",
    }
    components = {name: OrderedDict() for name in COMPONENT_PREFIXES}
    for key, value in weights.items():
        connector_key = _replace_prefix(key, connectors)
        if connector_key is not None:
            components["text_embedding_projection"][connector_key] = value
            continue
        for component, prefixes in COMPONENT_PREFIXES.items():
            if key.startswith(prefixes):
                components[component][_strip_first_matching_prefix(key, prefixes)] = value
                break
    return {name: weights for name, weights in components.items() if weights}


def _split_transformer_and_connectors(weights: dict[str, torch.Tensor]) -> tuple[OrderedDict, OrderedDict]:
    transformer, text_encoder = OrderedDict(), OrderedDict()
    for key, tensor in weights.items():
        text_key = _route_text_projection_key(key)
        if text_key is not None:
            text_encoder[text_key] = tensor
        else:
            transformer[_strip_first_matching_prefix(key, ("model.diffusion_model.", "diffusion_model."))] = tensor
    return transformer, text_encoder


def _split_audio_vae_source(weights: dict[str, torch.Tensor]) -> list[OrderedDict]:
    components = []
    for prefix in ("audio_vae.", "vocoder."):
        # Strip exactly one prefix. LTX-2.3+ BWE keys intentionally keep
        # the second "vocoder." segment.
        component = OrderedDict((k.removeprefix(prefix), v) for k, v in weights.items() if k.startswith(prefix))
        if not component:
            raise ValueError(f"Audio VAE source contains no keys with the {prefix!r} prefix.")
        components.append(component)
    return components


def _component_weights(source_path: Path, prefixes: tuple[str, ...]) -> OrderedDict:
    weights = _load_weights(_require_shards(source_path))
    return OrderedDict((_strip_first_matching_prefix(key, prefixes), tensor) for key, tensor in weights.items())


def _write_component(output_dir: Path, name: str, weights: OrderedDict, config: dict | None,
                     dir_name: str | None = None) -> None:
    component_dir = output_dir / (dir_name or name)
    component_dir.mkdir(parents=True, exist_ok=True)
    output_file = component_dir / "model.safetensors"
    save_file(weights, str(output_file))
    print(f"Saved {name} weights to {output_file}")
    if config is not None:
        config_path = component_dir / "config.json"
        _write_json(config_path, config)
        print(f"Saved {name} config to {config_path}")


def _build_model_index(transformer_class_name: str, vae_class_name: str, pipeline_class_name: str,
                       diffusers_version: str) -> dict:
    return {
        "_class_name": pipeline_class_name,
        "_diffusers_version": diffusers_version,
        "transformer": ["diffusers", transformer_class_name],
        "vae": ["diffusers", vae_class_name],
        "text_encoder": ["transformers", "LTX2GemmaTextEncoderModel"],
        "tokenizer": ["transformers", "AutoTokenizer"],
        "audio_vae": ["diffusers", "LTX2AudioDecoder"],
        "vocoder": ["diffusers", "LTX2Vocoder"],
    }


def _build_split_model_index(
    transformer_class_name: str,
    pipeline_class_name: str,
    diffusers_version: str,
    variant: str,
    distilled_lora: bool,
) -> dict:
    model_index = _build_model_index(
        transformer_class_name=transformer_class_name,
        vae_class_name="CausalVideoAutoencoder",
        pipeline_class_name=pipeline_class_name,
        diffusers_version=diffusers_version,
    )
    model_index.update({
        "spatial_upsampler": ["diffusers", "LTX2LatentUpsampler"],
        "fastvideo_ltx2_variant": f"ltx2.5-{variant}",
        "fastvideo_refine_enabled": variant == "distilled" or distilled_lora,
        "fastvideo_refine_upsampler_path": "spatial_upsampler",
        "fastvideo_refine_num_inference_steps": 3,
        "fastvideo_refine_guidance_scale": 1.0,
        "fastvideo_refine_add_noise": True,
    })
    if distilled_lora:
        model_index["fastvideo_refine_lora_path"] = "distilled_lora/model.safetensors"
    return model_index


def _write_model_index(output_dir: Path, model_index: dict) -> None:
    model_index_path = output_dir / "model_index.json"
    _write_json(model_index_path, model_index)
    print(f"Saved model_index.json to {model_index_path}")


def convert_components(
    source_path: Path,
    output_dir: Path,
    metadata_config: dict,
    transformer_class_name: str,
    components_to_write: set[str] | None = None,
    emit_diffusers_repo: bool = True,
    pipeline_class_name: str = "LTX2Pipeline",
    diffusers_version: str = "0.33.0.dev0",
    gemma_model_path: str = "",
) -> None:
    split_weights = _split_component_weights(_load_weights(_require_shards(source_path)))
    if components_to_write is not None:
        split_weights = {name: weights for name, weights in split_weights.items() if name in components_to_write}
    split_weights.setdefault("transformer", OrderedDict())

    transformer_config = _filter_transformer_config(metadata_config)
    if transformer_config:
        transformer_config["_class_name"] = transformer_class_name
    component_configs = {
        name: _wrap_component_config(name, metadata_config.get(name), class_name)
        for name, class_name in (("vae", "CausalVideoAutoencoder"), ("audio_vae", "LTX2AudioDecoder"),
                                 ("vocoder", "LTX2Vocoder"))
    }
    component_configs["transformer"] = transformer_config or None
    component_configs["text_embedding_projection"] = _build_text_embedding_projection_config(gemma_model_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, component_weights in split_weights.items():
        _write_component(output_dir, name, component_weights, component_configs[name])
        if emit_diffusers_repo and name == "text_embedding_projection":
            _write_component(output_dir, name, component_weights, component_configs[name], dir_name="text_encoder")
    if emit_diffusers_repo:
        required_for_index = set(COMPONENT_PREFIXES)
        if components_to_write is not None and not required_for_index.issubset(components_to_write):
            print("Skipping model_index.json; not all diffusers components were written.")
            return
        if not required_for_index.issubset(split_weights):
            print("Skipping model_index.json; missing diffusers components in weights.")
            return
        _write_model_index(output_dir, _build_model_index(transformer_class_name, "CausalVideoAutoencoder",
                                                          pipeline_class_name, diffusers_version))


def convert_split_components(
    *,
    transformer_source: Path,
    text_encoder_source: Path,
    vae_source: Path,
    audio_vae_source: Path,
    spatial_upscaler_source: Path,
    output_dir: Path,
    transformer_class_name: str,
    variant: str,
    distilled_lora_source: Path | None = None,
    emit_diffusers_repo: bool = True,
    pipeline_class_name: str = "LTX2Pipeline",
    diffusers_version: str = "0.33.0.dev0",
) -> None:
    """Convert the official LTX-2.5 separate-component checkpoint layout.

    The public LTX-2.5 repository describes these files as independent
    safetensors. Exact real-weight strict loading remains a post-conversion
    verification step because the repository is gated; this function keeps all
    routing explicit so key drift fails visibly rather than being dropped.
    """
    transformer_metadata = _source_metadata_config(transformer_source)
    full_transformer_config = _metadata_config_for_component(transformer_metadata, "transformer")
    transformer_config = _filter_transformer_config(transformer_metadata)
    if not transformer_config:
        raise ValueError("Transformer source is missing config.transformer metadata.")
    transformer_config["_class_name"] = transformer_class_name

    transformer_weights, connector_weights = _split_transformer_and_connectors(
        _load_weights(_find_shards(transformer_source)))
    if not transformer_weights:
        raise ValueError("Transformer source did not contain transformer weights.")

    output_dir.mkdir(parents=True, exist_ok=True)
    projection_weights, gemma_config = _unpack_packed_gemma(text_encoder_source, output_dir)
    projection_weights.update(connector_weights)
    if not projection_weights:
        raise ValueError("Split sources did not contain LTX text projections or connectors.")
    text_encoder_config = _build_split_text_encoder_config(full_transformer_config, gemma_config)

    vae_config = _metadata_config_for_component(_source_metadata_config(vae_source), "vae")
    vae_class_name = vae_config.get("_class_name", "CausalVideoAutoencoder")
    if vae_class_name != "CausalVideoAutoencoder":
        raise ValueError(f"--vae-source must be the LTX-2.5 convolutional VAE; metadata declares {vae_class_name!r}.")
    vae_weights = _component_weights(vae_source, ("vae.", "model.vae."))

    audio_metadata = _source_metadata_config(audio_vae_source)
    audio_weights, vocoder_weights = _split_audio_vae_source(_load_weights(_find_shards(audio_vae_source)))
    audio_vae_config = _metadata_config_for_component(audio_metadata, "audio_vae")
    vocoder_config = _metadata_config_for_component(audio_metadata, "vocoder")
    if audio_vae_config is audio_metadata or vocoder_config is audio_metadata:
        raise ValueError("Audio VAE source metadata must contain both config.audio_vae and config.vocoder.")

    upscaler_config = {**_source_metadata_config(spatial_upscaler_source), "_class_name": "LTX2LatentUpsampler"}
    upscaler_weights = _component_weights(spatial_upscaler_source,
                                          ("spatial_upscaler.", "spatial_upsampler.", "upsampler.", "model."))
    upscaler_weights = OrderedDict((f"upsampler.{key}" if key.split(".", 1)[0].isdigit() else key, value)
                                    for key, value in upscaler_weights.items())

    _write_component(output_dir, "transformer", transformer_weights, transformer_config)
    _write_component(output_dir, "text_encoder", projection_weights, text_encoder_config)
    for name, weights, config, class_name in (
        ("vae", vae_weights, vae_config, "CausalVideoAutoencoder"),
        ("audio_vae", audio_weights, audio_vae_config, "LTX2AudioDecoder"),
        ("vocoder", vocoder_weights, vocoder_config, "LTX2Vocoder"),
    ):
        _write_component(output_dir, name, weights, _wrap_component_config(name, config, class_name))
    _write_component(output_dir, "spatial_upsampler", upscaler_weights, upscaler_config)

    has_distilled_lora = distilled_lora_source is not None
    if has_distilled_lora:
        _write_component(output_dir, "distilled_lora", _component_weights(distilled_lora_source, ()), config=None)

    if emit_diffusers_repo:
        model_index = _build_split_model_index(
            transformer_class_name=transformer_class_name,
            pipeline_class_name=pipeline_class_name,
            diffusers_version=diffusers_version,
            variant=variant,
            distilled_lora=has_distilled_lora,
        )
        _write_model_index(output_dir, model_index)


def update_transformer_config(config_path: Path, class_name: str) -> None:
    if not config_path.exists():
        print(f"Config file not found: {config_path}")
        return
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["_class_name"] = class_name
    _write_json(config_path, config)
    print(f"Updated _class_name in {config_path} -> {class_name}")


def maybe_download(repo_id: str, target_dir: Path, token: str | None, allow_patterns: str | None) -> Path:
    if snapshot_download is None:
        raise RuntimeError("huggingface_hub is required for --download")
    target_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, local_dir=str(target_dir), local_dir_use_symlinks=False, token=token,
                      allow_patterns=allow_patterns)
    return target_dir


def copy_gemma_tokenizer(gemma_src: Path, tokenizer_dest: Path) -> None:
    tokenizer_dest.mkdir(parents=True, exist_ok=True)
    present = [name for name in TOKENIZER_FILE_NAMES if (gemma_src / name).is_file()]
    for name in present:
        shutil.copy2(gemma_src / name, tokenizer_dest / name)
    if not present:
        raise FileNotFoundError(f"No tokenizer files found in {gemma_src}. Expected at least one tokenizer file.")
    print(f"Copied {len(present)} tokenizer files to {tokenizer_dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert LTX-2 weights to FastVideo format")
    add = parser.add_argument
    add("--source", help="Path to transformer weights directory")
    add("--output", required=True, help="Output directory for converted weights")
    add("--download", help="HF repo id to download before conversion")
    add("--allow-patterns", help="Limit HF download to matching files")
    add("--token", default=os.getenv("HF_TOKEN"), help="HF token (or set HF_TOKEN)")
    add("--update-config", action="store_true", help="Update source config.json _class_name")
    add("--class-name", default="LTX2Transformer3DModel")
    add("--diffusers-repo", action=argparse.BooleanOptionalAction, default=True,
        help="Emit a diffusers-style repo layout with model_index.json.")
    add("--pipeline-class-name", default="LTX2Pipeline", help="Pipeline class name for model_index.json.")
    add("--diffusers-version", default="0.33.0.dev0", help="Diffusers version for model_index.json.")
    add("--transformer-only", action="store_true", help="Only convert transformer weights (no component split).")
    add("--components", default="", help="Comma-separated component list to write "
        "(transformer,vae,audio_vae,vocoder,text_embedding_projection).")
    add("--gemma-path", default="", help="Optional local Gemma model path to copy into the output repo.")
    add("--transformer-source", help="LTX-2.5 split transformer safetensors file or sharded directory.")
    add("--text-encoder-source", help="LTX-2.5 packed Gemma 4 text-encoder safetensors file.")
    add("--vae-source", help="LTX-2.5 convolutional video VAE safetensors file or sharded directory.")
    add("--audio-vae-source", help="LTX-2.5 audio VAE safetensors containing audio_vae.* and vocoder.* keys.")
    add("--spatial-upscaler-source", help="LTX-2.5 spatial latent upscaler safetensors file or sharded directory.")
    add("--distilled-lora-source",
        help="Optional LTX-2.5 distilled LoRA safetensors used for dev stage-2 refinement.")
    add("--variant", choices=("dev", "distilled"), default="dev",
        help="LTX-2.5 split transformer variant; controls bundled refine defaults.")
    args = parser.parse_args()
    output_dir = Path(args.output)
    repo_kwargs = {"emit_diffusers_repo": args.diffusers_repo, "pipeline_class_name": args.pipeline_class_name,
                   "diffusers_version": args.diffusers_version}

    def to_flag(name: str) -> str:
        return "--" + name.replace("_", "-")

    split_values = {name: getattr(args, name) for name in SPLIT_SOURCE_ARGUMENTS}
    split_mode = any(value is not None for value in split_values.values())
    if args.distilled_lora_source is not None and not split_mode:
        raise ValueError("--distilled-lora-source is only valid with the LTX-2.5 split source arguments.")
    if split_mode:
        missing = [to_flag(name) for name, value in split_values.items() if value is None]
        if missing:
            raise ValueError("LTX-2.5 split conversion requires: " + ", ".join(missing))
        incompatible = [to_flag(name) for name in ("source", "download", "gemma_path", "transformer_only", "components",
                                                   "update_config") if getattr(args, name)]
        if incompatible:
            raise ValueError("LTX-2.5 split source arguments cannot be combined with " + ", ".join(incompatible))
        convert_split_components(
            **{name: Path(value) for name, value in split_values.items()},
            distilled_lora_source=(Path(args.distilled_lora_source) if args.distilled_lora_source else None),
            output_dir=output_dir,
            transformer_class_name=args.class_name,
            variant=args.variant,
            **repo_kwargs,
        )
        return

    if args.download:
        if args.source:
            raise ValueError("Use either --download or --source, not both.")
        source_dir = maybe_download(args.download, output_dir / "download", args.token, args.allow_patterns)
    else:
        if not args.source:
            raise ValueError("--source is required when not using --download")
        source_dir = Path(args.source)

    metadata_config = _source_metadata_config(source_dir)
    components_to_write: set[str] | None = None
    if args.transformer_only:
        components_to_write = {"transformer"}
    elif args.components:
        components_to_write = {component.strip() for component in args.components.split(",") if component.strip()}

    gemma_model_path = ""
    if args.gemma_path:
        gemma_src = Path(args.gemma_path)
        if not gemma_src.is_dir():
            raise ValueError(f"--gemma-path must be a directory: {gemma_src}")
        gemma_dest = output_dir / "text_encoder" / "gemma"
        if gemma_dest.exists():
            shutil.rmtree(gemma_dest)
        shutil.copytree(gemma_src, gemma_dest)
        copy_gemma_tokenizer(gemma_src, output_dir / "tokenizer")
        gemma_model_path = "gemma"

    convert_components(source_dir, output_dir, metadata_config, args.class_name, components_to_write=components_to_write,
                       gemma_model_path=gemma_model_path, **repo_kwargs)
    if args.update_config and source_dir.is_dir():
        update_transformer_config(source_dir / "config.json", args.class_name)


if __name__ == "__main__":
    main()
