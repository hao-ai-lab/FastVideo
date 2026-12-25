# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

from fastvideo.api.overrides import apply_overrides, normalize_overrides
from fastvideo.api.parser import config_to_dict, load_raw_config, parse_config
from fastvideo.api.request_metadata import (
    EXPLICIT_PATHS_ATTR,
    bind_generation_request_raw,
    get_explicit_paths,
    reset_tracking_roots,
)
from fastvideo.api.schema import (
    CompileConfig,
    ContinuationState,
    GenerationRequest,
    GeneratorConfig,
    InputConfig,
    OutputConfig,
    RequestRuntimeConfig,
    SamplingConfig,
)
from fastvideo.api.sampling_param import SamplingParam
from fastvideo.configs.pipelines.kandinsky6_sr_options import SR_REQUEST_FIELDS
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.pipelines.basic.ltx2.stage_overrides import (
    refine_preset_override_fields,
    refine_stage_override_fields,
)
from fastvideo.utils import shallow_asdict

# GenerationRequest section -> the flat field names it holds.
_SECTION_FIELD_NAMES = {
    section: {field.name
              for field in fields(config_type)}
    for section, config_type in (("inputs", InputConfig), ("sampling", SamplingConfig),
                                 ("runtime", RequestRuntimeConfig), ("output", OutputConfig))
}
_MISSING = object()
_LEGACY_REQUEST_ALIASES = {"neg_prompt": "negative_prompt"}
_REQUEST_PIPELINE_OVERRIDE_FIELDS = frozenset({"embedded_cfg_scale"})
REQUEST_BATCH_EXTRA_PASSTHROUGH_FIELDS = (
    "ltx2_audio_latents",
    "ltx2_audio_clean_latent",
    "ltx2_audio_denoise_mask",
    "audio_num_frames",
    "video_position_offset_sec",
    "vsa_mode",
    "vsa_dense_first_n_steps",
    "vsa_dense_layers",
    # MiniMax-H3 draft-bundle output path. The server sets it; HTTP extra_params rejects it (request_adapter.py).
    "h3_draft_bundle_path",
    # Recognized transport keys; validate_request_batch_extra restricts them to Kandinsky6 SR.
    *SR_REQUEST_FIELDS,
)
# torch.compile kwargs that map to first-class CompileConfig fields.
_COMPILE_TYPED_KEYS = ("backend", "fullgraph", "mode", "dynamic")
# Legacy per-component torch.compile kwargs -> CompileConfig field.
_COMPILE_COMPONENT_KWARGS = {
    "torch_compile_kwargs_dit": "dit_kwargs",
    "torch_compile_kwargs_text_encoder": "text_encoder_kwargs",
    "torch_compile_kwargs_vae": "vae_kwargs",
    "torch_compile_kwargs_audio_vae": "audio_vae_kwargs",
}
# LTX-2 refine flat kwargs (init + per-request) known to FastVideoArgs.
_LTX2_REFINE_FLAT_KEYS = (refine_preset_override_fields() | refine_stage_override_fields())

# Legacy ``from_pretrained`` kwarg -> (GeneratorConfig section, field), for kwargs whose value is copied unchanged.
_LEGACY_INIT_FIELDS = {
    "revision": ("raw", "revision"),
    "trust_remote_code": ("raw", "trust_remote_code"),
    "num_gpus": ("engine", "num_gpus"),
    "distributed_executor_backend": ("engine", "execution_backend"),
    "enable_stage_verification": ("engine", "enable_stage_verification"),
    "use_fsdp_inference": ("engine", "use_fsdp_inference"),
    "disable_autocast": ("engine", "disable_autocast"),
    "tp_size": ("parallelism", "tp_size"),
    "sp_size": ("parallelism", "sp_size"),
    "hsdp_replicate_dim": ("parallelism", "hsdp_replicate_dim"),
    "hsdp_shard_dim": ("parallelism", "hsdp_shard_dim"),
    "dist_timeout": ("parallelism", "dist_timeout"),
    "dit_cpu_offload": ("offload", "dit"),
    "dit_layerwise_offload": ("offload", "dit_layerwise"),
    "text_encoder_cpu_offload": ("offload", "text_encoder"),
    "image_encoder_cpu_offload": ("offload", "image_encoder"),
    "vae_cpu_offload": ("offload", "vae"),
    "pin_cpu_memory": ("offload", "pin_cpu_memory"),
    "lazy_module_load": ("offload", "lazy_module_load"),
    "enable_torch_compile": ("compile", "enabled"),
    "enable_torch_compile_text_encoder": ("compile", "text_encoder_enabled"),
    "enable_torch_compile_vae": ("compile", "vae_enabled"),
    "enable_torch_compile_audio_vae": ("compile", "audio_vae_enabled"),
    "override_text_encoder_quant": ("quantization", "text_encoder_quant"),
    "workload_type": ("pipeline", "workload_type"),
    "ltx2_vae_tiling": ("pipeline", "vae_tiling"),
    "config_model_path": ("components", "config_root"),
    "lora_path": ("components", "lora_path"),
    "lora_nickname": ("components", "lora_nickname"),
    "lora_strength": ("components", "lora_strength"),
    "override_pipeline_cls_name": ("components", "override_pipeline_cls_name"),
    "override_transformer_cls_name": ("components", "override_transformer_cls_name"),
    "override_text_encoder_safetensors": ("components", "text_encoder_weights"),
    "init_weights_from_safetensors": ("components", "transformer_weights"),
    "init_weights_from_safetensors_2": ("components", "transformer_2_weights"),
    "h3_vae_nvfp4_decoder": ("components", "h3_vae_nvfp4_decoder"),
    "ltx2_refine_enabled": ("refine", "enabled"),
    "ltx2_refine_add_noise": ("refine", "add_noise"),
    "ltx2_refine_num_inference_steps": ("refine", "num_inference_steps"),
    "ltx2_refine_guidance_scale": ("refine", "guidance_scale"),
}


def normalize_generator_config(config: GeneratorConfig | Mapping[str, Any]) -> GeneratorConfig:
    return config if isinstance(config, GeneratorConfig) else parse_config(GeneratorConfig, config)


def load_generator_config_from_file(
    path: str | Path,
    overrides: list[str] | Mapping[str, Any] | None = None,
) -> GeneratorConfig:
    raw = load_raw_config(path)
    overrides = normalize_overrides(overrides)

    # Run and serve configs nest the generator section; overrides then address the whole file.
    if isinstance(raw.get("generator"), Mapping):
        return parse_config(GeneratorConfig, (apply_overrides(raw, overrides) if overrides else raw)["generator"])

    if overrides:
        if all(key.startswith("generator.") for key in overrides):
            overrides = {key.removeprefix("generator."): value for key, value in overrides.items()}
        raw = apply_overrides(raw, overrides)
    return parse_config(GeneratorConfig, raw)


def legacy_from_pretrained_to_config(
    model_path: str,
    kwargs: Mapping[str, Any],
) -> GeneratorConfig:
    sections: dict[str, dict[str, Any]] = {"raw": {"model_path": model_path}}

    def section(name: str) -> dict[str, Any]:
        return sections.setdefault(name, {})

    for key, value in kwargs.items():
        if key in _LEGACY_INIT_FIELDS:
            name, field = _LEGACY_INIT_FIELDS[key]
            section(name)[field] = value
        elif key == "torch_compile_kwargs":
            extras = dict(deepcopy(value)) if isinstance(value, Mapping) else {}
            for typed_key in _COMPILE_TYPED_KEYS:
                if typed_key in extras:
                    section("compile")[typed_key] = extras.pop(typed_key)
            if extras:
                section("compile")["extras"] = extras
        elif key in _COMPILE_COMPONENT_KWARGS:
            section("compile")[_COMPILE_COMPONENT_KWARGS[key]] = (dict(deepcopy(value))
                                                                  if isinstance(value, Mapping) else {})
        elif key == "ltx2_refine_upsampler_path":
            # Empty string means "no upsampler"; keep typed None.
            section("components")["upsampler_weights"] = value or None
        elif key == "ltx2_refine_lora_path":
            # Empty string means "no refine LoRA"; keep typed None.
            section("components")["lora_path"] = value or None
        elif key == "pipeline_config" and isinstance(value, str):
            section("components")["pipeline_config_path"] = value
        else:
            section("experimental")[key] = deepcopy(value)

    for name in ("parallelism", "offload", "compile", "quantization"):
        if name in sections:
            section("engine")[name] = sections[name]
    if "components" in sections:
        section("pipeline")["components"] = sections["components"]
    if "refine" in sections:
        section("pipeline")["preset_overrides"] = {"refine": sections["refine"]}
    if "experimental" in sections:
        section("pipeline")["experimental"] = sections["experimental"]
    for name in ("engine", "pipeline"):
        if name in sections:
            sections["raw"][name] = sections[name]
    return parse_config(GeneratorConfig, sections["raw"])


def generator_config_to_fastvideo_args(config: GeneratorConfig | Mapping[str, Any]) -> FastVideoArgs:
    normalized = normalize_generator_config(config)
    pipeline, components = normalized.pipeline, normalized.pipeline.components
    unsupported = [
        name for name, value in (
            ("pipeline.preset", pipeline.preset),
            ("pipeline.preset_version", pipeline.preset_version),
            ("pipeline.components.vae_weights", components.vae_weights),
        ) if value is not None
    ]
    if unsupported:
        raise NotImplementedError(f"VideoGenerator compatibility adapter does not support {', '.join(unsupported)} yet")

    engine = normalized.engine
    kwargs: dict[str, Any] = {
        "model_path": normalized.model_path,
        "revision": normalized.revision,
        "trust_remote_code": normalized.trust_remote_code,
        "num_gpus": engine.num_gpus,
        "distributed_executor_backend": engine.execution_backend,
        "tp_size": engine.parallelism.tp_size,
        "sp_size": engine.parallelism.sp_size,
        "hsdp_replicate_dim": engine.parallelism.hsdp_replicate_dim,
        "hsdp_shard_dim": engine.parallelism.hsdp_shard_dim,
        "dist_timeout": engine.parallelism.dist_timeout,
        "dit_cpu_offload": engine.offload.dit,
        "dit_layerwise_offload": engine.offload.dit_layerwise,
        "text_encoder_cpu_offload": engine.offload.text_encoder,
        "image_encoder_cpu_offload": engine.offload.image_encoder,
        "vae_cpu_offload": engine.offload.vae,
        "pin_cpu_memory": engine.offload.pin_cpu_memory,
        "lazy_module_load": engine.offload.lazy_module_load,
        "enable_torch_compile": engine.compile.enabled,
        "torch_compile_kwargs": _compile_config_to_torch_kwargs(engine.compile),
        "enable_stage_verification": engine.enable_stage_verification,
        "use_fsdp_inference": engine.use_fsdp_inference,
        "disable_autocast": engine.disable_autocast,
    }
    optional = {
        "workload_type": pipeline.workload_type,
        "ltx2_vae_tiling": pipeline.vae_tiling,
        "enable_torch_compile_text_encoder": engine.compile.text_encoder_enabled,
        "enable_torch_compile_vae": engine.compile.vae_enabled,
        "enable_torch_compile_audio_vae": engine.compile.audio_vae_enabled,
        "pipeline_config": components.pipeline_config_path,
        "override_pipeline_cls_name": components.override_pipeline_cls_name,
        "override_transformer_cls_name": components.override_transformer_cls_name,
        "override_text_encoder_safetensors": components.text_encoder_weights,
        "init_weights_from_safetensors": components.transformer_weights,
        "init_weights_from_safetensors_2": components.transformer_2_weights,
        "h3_vae_nvfp4_decoder": components.h3_vae_nvfp4_decoder,
        "config_model_path": components.config_root,
        "ltx2_refine_upsampler_path": components.upsampler_weights,
    }
    kwargs.update((key, value) for key, value in optional.items() if value is not None)
    for key, field in _COMPILE_COMPONENT_KWARGS.items():
        if component_kwargs := getattr(engine.compile, field):
            kwargs[key] = deepcopy(component_kwargs)
    if components.lora_path is not None:
        kwargs["lora_path"] = components.lora_path
        kwargs["lora_nickname"] = components.lora_nickname
        kwargs["lora_strength"] = components.lora_strength

    quantization = engine.quantization
    if quantization is not None and quantization.text_encoder_quant is not None:
        kwargs["override_text_encoder_quant"] = quantization.text_encoder_quant
    if quantization is not None and quantization.layer_profile is not None and quantization.transformer_quant is None:
        raise ValueError("engine.quantization.layer_profile requires transformer_quant (for example NVFP4)")
    if quantization is not None and quantization.transformer_quant is not None:
        # Resolve the typed quant name to a concrete ``QuantizationConfig``
        # instance here, so downstream code can rely on a single source of truth.
        from fastvideo.layers.quantization import get_quantization_config
        from fastvideo.layers.quantization.nvfp4_config import NVFP4Config
        quant_cls = get_quantization_config(quantization.transformer_quant)
        retain_original_weights = quantization.transformer_retain_original_weights
        if retain_original_weights is not None and quantization.transformer_quant.lower() != "nvfp4":
            raise ValueError("transformer_retain_original_weights is only supported with transformer_quant='NVFP4'")
        quant_kwargs = ({} if retain_original_weights is None else {"retain_original_weights": retain_original_weights})
        quant_instance = quant_cls(**quant_kwargs)
        if quantization.layer_profile is not None:
            if not isinstance(quant_instance, NVFP4Config):
                raise ValueError("engine.quantization.layer_profile is only valid with transformer_quant NVFP4, "
                                 f"got {type(quant_instance).__name__}")
            quant_instance = NVFP4Config(
                layer_profile=quantization.layer_profile,
                retain_original_weights=quant_instance.retain_original_weights,
            )
        kwargs["transformer_quant"] = quant_instance

    preset_overrides = deepcopy(pipeline.preset_overrides)
    refine = preset_overrides.pop("refine", None)
    if isinstance(refine, Mapping):
        for key in _LTX2_REFINE_FLAT_KEYS:
            if key in refine:
                kwargs[f"ltx2_refine_{key}"] = refine[key]
        if "enabled" in refine:
            kwargs["refine_enabled"] = refine["enabled"]
    kwargs.update(preset_overrides)
    kwargs.update(deepcopy(pipeline.experimental))
    return FastVideoArgs.from_kwargs(**kwargs)


def normalize_generation_request(request: GenerationRequest | Mapping[str, Any]) -> GenerationRequest:
    normalized = request if isinstance(request, GenerationRequest) else parse_config(GenerationRequest, request)
    if not hasattr(normalized, EXPLICIT_PATHS_ATTR):
        # Request wasn't bound through the parser (e.g. constructed
        # directly). Treat every currently-set field as explicit.
        bind_generation_request_raw(normalized, deepcopy(config_to_dict(normalized)))
    return normalized


def legacy_generate_call_to_request(
    prompt: str | None,
    sampling_param: SamplingParam | None,
    *,
    mouse_cond: Any | None = None,
    keyboard_cond: Any | None = None,
    grid_sizes: Any | None = None,
    legacy_kwargs: Mapping[str, Any] | None = None,
) -> GenerationRequest:
    raw: dict[str, Any] = {}
    if sampling_param is not None:
        for key, value in shallow_asdict(sampling_param).items():
            if key != "prompt":
                _apply_request_field(raw, key, deepcopy(value))
    if prompt is not None:
        raw["prompt"] = prompt
    for key, value in (legacy_kwargs or {}).items():
        _apply_request_field(raw, key, value)
    for key, value in (("mouse_cond", mouse_cond), ("keyboard_cond", keyboard_cond), ("grid_sizes", grid_sizes)):
        if value is not None:
            raw.setdefault("inputs", {})[key] = value

    normalized = parse_config(GenerationRequest, raw)
    bind_generation_request_raw(normalized, raw)
    return normalized


def request_to_sampling_param(
    request: GenerationRequest,
    *,
    model_path: str,
) -> SamplingParam:
    if request.plan is not None:
        raise NotImplementedError("GenerationRequest.plan is not wired into VideoGenerator yet")

    from fastvideo.registry import get_sampling_param_cls_for_name

    try:
        sampling_param_cls = get_sampling_param_cls_for_name(model_path, allow_remote=False) or SamplingParam
    except ValueError:
        # A local directory without model_index.json has no registered family; use the base defaults.
        sampling_param_cls = SamplingParam
    sampling_param = sampling_param_cls.from_pretrained(model_path)
    if request.state is not None:
        _validate_continuation_state(request.state)
        sampling_param.continuation_state = request.state
    if request.output.return_state:
        sampling_param.return_continuation_state = True
    updates = explicit_request_updates(request)
    validate_request_batch_extra(updates, model_path=model_path)

    for key, value in updates.items():
        if hasattr(sampling_param, key):
            setattr(sampling_param, key, deepcopy(value))
        elif key in _REQUEST_PIPELINE_OVERRIDE_FIELDS or key in REQUEST_BATCH_EXTRA_PASSTHROUGH_FIELDS:
            continue
        elif value == _SCHEMA_DEFAULT_UPDATES.get(key, _MISSING):
            # Schema-default field that isn't on SamplingParam; tolerated
            # because direct GenerationRequest(...) construction has no
            # way to distinguish "user set" from "schema default".
            continue
        else:
            raise ValueError(f"Request field {key!r} is not supported by sampling params for {model_path}")

    sampling_param.__post_init__()
    sampling_param.check_sampling_param()
    return sampling_param


def expand_request_prompt_batch(request: GenerationRequest) -> list[GenerationRequest]:
    if not isinstance(request.prompt, list):
        return [request]

    requests: list[GenerationRequest] = []
    for index, prompt in enumerate(request.prompt):
        single_request = deepcopy(request)
        # deepcopy preserves the tracking-root cycle, but re-pin roots
        # defensively so that subsequent setattrs record on the copy.
        reset_tracking_roots(single_request)
        single_request.prompt = prompt
        for field_name in ("image_path", "video_path"):
            values = getattr(request.inputs, field_name)
            if isinstance(values, list):
                if len(values) != len(request.prompt):
                    raise ValueError(
                        f"GenerationRequest.inputs.{field_name} must have the same length as request.prompt")
                setattr(single_request.inputs, field_name, deepcopy(values[index]))
        requests.append(single_request)
    return requests


def _compile_config_to_torch_kwargs(compile_config: CompileConfig) -> dict[str, Any]:
    """Flatten ``CompileConfig`` to the legacy ``torch_compile_kwargs`` dict.

    Typed fields are only emitted when set (non-``None``); ``extras`` is merged on top.
    """
    out = {key: value for key in _COMPILE_TYPED_KEYS if (value := getattr(compile_config, key)) is not None}
    if compile_config.extras:
        out.update(deepcopy(compile_config.extras))
    return out


def _apply_request_field(raw: dict[str, Any], key: str, value: Any) -> None:
    key = _LEGACY_REQUEST_ALIASES.get(key, key)
    if key == "negative_prompt":
        raw["negative_prompt"] = value
        return
    section = next((name for name, names in _SECTION_FIELD_NAMES.items() if key in names), "extensions")
    raw.setdefault(section, {})[key] = value


def request_to_pipeline_overrides(request: GenerationRequest) -> dict[str, Any]:
    return {
        key: deepcopy(value)
        for key, value in explicit_request_updates(request).items() if key in _REQUEST_PIPELINE_OVERRIDE_FIELDS
    }


def validate_request_batch_extra(updates: Mapping[str, Any], *, model_path: str) -> None:
    """Reject Kandinsky6 SR extensions for other model families, including the legacy API."""
    sr_keys = sorted(set(updates).intersection(SR_REQUEST_FIELDS))
    if not sr_keys:
        return
    from fastvideo.registry import get_preset_selection

    _, model_family = get_preset_selection(model_path)
    if model_family != "kandinsky6_sr":
        raise ValueError(f"Request fields {sr_keys} are only supported by Kandinsky6 SR, not {model_path}")


def request_to_batch_extra(request: GenerationRequest) -> dict[str, Any]:
    """Extract typed-request extensions consumed through ``ForwardBatch.extra``."""
    return {
        key: deepcopy(value)
        for key, value in explicit_request_updates(request).items() if key in REQUEST_BATCH_EXTRA_PASSTHROUGH_FIELDS
    }


def explicit_request_updates(request: GenerationRequest) -> dict[str, Any]:
    """Project a ``GenerationRequest`` down to *explicitly set* fields only.

    Returns a flat kwargs dict suitable for merging into a generator call.
    The projection uses ``_fastvideo_explicit_paths`` (populated during
    ``parse_config`` / raw binding) so schema defaults on the dataclass
    are **not** emitted — only paths the caller/operator actually wrote.

    This is what makes ``ServeConfig.default_request`` work as an
    operator-pinned baseline rather than a full override: a YAML with just
    ``sampling.seed: 42`` yields ``{"seed": 42}``, not the full sampling
    config with its 15 schema defaults.

    Precondition: the request must carry ``_fastvideo_explicit_paths`` —
    populated by :func:`fastvideo.api.parser.parse_config` or
    :func:`fastvideo.api.compat.normalize_generation_request`. Calling on
    a raw ``GenerationRequest()`` asserts.
    """
    assert hasattr(request,
                   EXPLICIT_PATHS_ATTR), ("GenerationRequest reached explicit_request_updates without tracking; "
                                          "every entry point must route through normalize_generation_request "
                                          "or parse_config first")
    raw: dict[str, Any] = {}
    for path in get_explicit_paths(request):
        parts = path.split(".")
        value = _read_dotted_path(request, parts)
        if value is not _MISSING:
            _set_dotted_path(raw, parts, deepcopy(value))
    return _extract_request_updates(raw)


def _read_dotted_path(obj: Any, parts: list[str]) -> Any:
    for part in parts:
        if is_dataclass(obj) and not isinstance(obj, type):
            if not hasattr(obj, part):
                return _MISSING
            obj = getattr(obj, part)
        elif isinstance(obj, Mapping):
            if part not in obj:
                return _MISSING
            obj = obj[part]
        else:
            return _MISSING
    return obj


def _set_dotted_path(target: dict[str, Any], parts: list[str], value: Any) -> None:
    for part in parts[:-1]:
        nxt = target.get(part)
        if not isinstance(nxt, dict):
            nxt = target[part] = {}
        target = nxt
    target[parts[-1]] = value


def _extract_request_updates(raw: Mapping[str, Any]) -> dict[str, Any]:
    updates: dict[str, Any] = {}
    if "negative_prompt" in raw:
        updates["negative_prompt"] = deepcopy(raw["negative_prompt"])

    for section_name in ("inputs", "sampling", "runtime", "output"):
        section = raw.get(section_name)
        if isinstance(section, Mapping):
            updates.update((key, deepcopy(value)) for key, value in section.items())
    if stage_overrides := raw.get("stage_overrides"):
        updates.update(_flatten_stage_overrides(stage_overrides))
    extensions = raw.get("extensions")
    if isinstance(extensions, Mapping):
        updates.update((key, deepcopy(value)) for key, value in extensions.items())
    return updates


def _flatten_stage_overrides(stage_overrides: Any) -> dict[str, Any]:
    if not isinstance(stage_overrides, Mapping):
        raise ValueError("GenerationRequest.stage_overrides must be a mapping")

    flattened: dict[str, Any] = {}
    for stage_name, overrides in stage_overrides.items():
        if not isinstance(overrides, Mapping):
            raise ValueError(f"GenerationRequest.stage_overrides.{stage_name} must be a mapping")
        for key, value in overrides.items():
            if key in flattened and flattened[key] != value:
                raise ValueError(f"Conflicting stage override for {key!r} across stages")
            flattened[key] = deepcopy(value)
    return flattened


_SCHEMA_DEFAULT_UPDATES = _extract_request_updates(config_to_dict(GenerationRequest()))

_KNOWN_CONTINUATION_KINDS: set[str] = set()


def register_continuation_kind(kind: str) -> None:
    """Register a :class:`ContinuationState.kind` as recognized.

    PR 7 wires the envelope through; per-kind payload deserializers live
    with each model family (e.g. ``fastvideo.pipelines.basic.ltx2.
    continuation.LTX2ContinuationState``). The registry lets the
    public-API compat layer validate the kind early, before the state
    reaches the pipeline.
    """
    if not isinstance(kind, str) or not kind:
        raise ValueError("ContinuationState kind must be a non-empty string")
    _KNOWN_CONTINUATION_KINDS.add(kind)


def _validate_continuation_state(state: ContinuationState) -> None:
    if not isinstance(state.kind, str) or not state.kind:
        raise ValueError("GenerationRequest.state.kind must be a non-empty string; got "
                         f"{state.kind!r}")
    if not isinstance(state.payload, Mapping):
        raise ValueError(f"GenerationRequest.state.payload must be a mapping; got "
                         f"{type(state.payload).__name__}")
    if state.kind not in _KNOWN_CONTINUATION_KINDS:
        known = sorted(_KNOWN_CONTINUATION_KINDS)
        raise ValueError(f"Unknown ContinuationState kind {state.kind!r}; registered "
                         f"kinds: {known}. Import the model family that owns this kind "
                         "(e.g. `import fastvideo.pipelines.basic.ltx2.continuation`) "
                         "to register it, or drop the state field.")


__all__ = [
    "REQUEST_BATCH_EXTRA_PASSTHROUGH_FIELDS",
    "explicit_request_updates",
    "generator_config_to_fastvideo_args",
    "legacy_from_pretrained_to_config",
    "legacy_generate_call_to_request",
    "load_generator_config_from_file",
    "normalize_generation_request",
    "normalize_generator_config",
    "register_continuation_kind",
    "request_to_batch_extra",
    "validate_request_batch_extra",
    "request_to_pipeline_overrides",
    "request_to_sampling_param",
]
