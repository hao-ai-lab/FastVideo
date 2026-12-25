# SPDX-License-Identifier: Apache-2.0
"""
Central registry for FastVideo pipelines and model configuration discovery.

This module mirrors the organization of sglang's registry while keeping
FastVideo's legacy behavior and mappings intact.
"""

from __future__ import annotations

import dataclasses
import difflib
import importlib
import os
import re
from collections.abc import Callable
from functools import lru_cache, partial
from typing import TYPE_CHECKING, Any

from fastvideo.configs.pipelines.base import PipelineConfig
from fastvideo.configs.pipelines.cosmos import CosmosConfig
from fastvideo.configs.pipelines.cosmos2_5 import Cosmos25Config, Cosmos25_14BConfig
from fastvideo.configs.pipelines.hunyuan import FastHunyuanConfig, HunyuanConfig
from fastvideo.configs.pipelines.gen3c import Gen3CConfig
from fastvideo.configs.pipelines.helios import HeliosPipelineConfig
from fastvideo.configs.pipelines.hunyuan15 import (Hunyuan15T2V480PConfig, Hunyuan15I2V480PStepDistilledConfig,
                                                   Hunyuan15T2V720PConfig, Hunyuan15I2V720PConfig,
                                                   Hunyuan15SR1080PConfig)
from fastvideo.configs.pipelines.hyworld import HYWorldConfig
from fastvideo.configs.pipelines.kandinsky5 import Kandinsky5I2VConfig, Kandinsky5T2VConfig
from fastvideo.configs.pipelines.kandinsky6 import Kandinsky6TI2VAConfig
from fastvideo.configs.pipelines.kandinsky6_sr import Kandinsky6SRPipelineConfig
from fastvideo.configs.pipelines.lingbot_video import LingBotVideoT2VConfig
from fastvideo.configs.pipelines.lingbotworld import LingBotWorldI2V480PConfig
from fastvideo.configs.pipelines.lingbotworld2 import LingBotWorld2CausalFastI2V480PConfig
from fastvideo.configs.pipelines.lingbotworld_fast import LingBotWorldFastI2V480PConfig
from fastvideo.pipelines.basic.ltx2.pipeline_configs import LTX2T2VConfig
from fastvideo.configs.pipelines.flux_2 import Flux2KleinPipelineConfig, Flux2PipelineConfig
from fastvideo.configs.pipelines.matrixgame2 import MatrixGame2I2V480PConfig
from fastvideo.configs.pipelines.matrixgame3 import MatrixGame3I2V720PConfig
from fastvideo.configs.pipelines.minimax_h3 import MiniMaxH3PipelineConfig
from fastvideo.configs.pipelines.pika_h3_flex import PikaH3FlexPipelineConfig
from fastvideo.configs.pipelines.open_h3_regenerate_2k import OpenH3Regenerate2KPipelineConfig
from fastvideo.configs.pipelines.pan2 import PAN2PipelineConfig
from fastvideo.configs.pipelines.mmaudio import (MMAudioLarge44kV2PipelineConfig, MMAudioLarge44kV2AConfig,
                                                 MMAudioMedium44kV2AConfig, MMAudioSmall16kV2AConfig,
                                                 MMAudioSmall44kV2AConfig, MMAudioV2AConfig)
from fastvideo.models.wan import pipeline_config as wan_pipeline_config
from fastvideo.models.wan.definition import WAN_MODEL_DEFINITIONS, WanModelDefinition
from fastvideo.configs.pipelines.flux import FluxPipelineConfig
from fastvideo.configs.pipelines.sd35 import SD35Config
from fastvideo.configs.pipelines.stable_audio import (StableAudioOpenSmallConfig, StableAudioT2AConfig)
from fastvideo.configs.pipelines.qwen_image21 import QwenImage21PipelineConfig
from fastvideo.api.sampling_param import SamplingParam
from fastvideo.api.matrixgame2 import MatrixGame2SamplingParam
from fastvideo.api.matrixgame3 import MatrixGame3SamplingParam
from fastvideo.api.flux import FluxSamplingParam
from fastvideo.api.pika_h3_flex import PikaH3FlexSamplingParam

from fastvideo.fastvideo_args import WorkloadType
from fastvideo.logger import init_logger
from fastvideo.utils import (maybe_download_model_index, verify_model_config_and_directory)

logger = init_logger(__name__)

if TYPE_CHECKING:
    from fastvideo.pipelines.composed_pipeline_base import ComposedPipelineBase
    from fastvideo.pipelines.pipeline_registry import PipelineType

# --- Part 1: Pipeline Discovery ---

_PIPELINE_REGISTRY: dict[str, dict[str, type[ComposedPipelineBase]]] = {}

# Registry for pipeline configuration classes (for single-file weights without
# model_index.json). Maps pipeline_class_name -> (PipelineConfig, SamplingParam)
_PIPELINE_CONFIG_REGISTRY: dict[str, tuple[type[PipelineConfig], type[SamplingParam]]] = {}


def _discover_and_register_pipelines() -> None:
    if _PIPELINE_REGISTRY:
        return

    from fastvideo.pipelines.pipeline_registry import import_pipeline_classes

    for pipeline_type, pipeline_dict in import_pipeline_classes().items():
        _PIPELINE_REGISTRY[pipeline_type] = pipeline_dict
        for pipeline_cls in pipeline_dict.values():
            # Entries can be None, which has neither attribute.
            if hasattr(pipeline_cls, "pipeline_config_cls") and hasattr(pipeline_cls, "sampling_params_cls"):
                _PIPELINE_CONFIG_REGISTRY[pipeline_cls.__name__] = (
                    pipeline_cls.pipeline_config_cls,
                    pipeline_cls.sampling_params_cls,
                )


def get_pipeline_config_classes(pipeline_class_name: str) -> tuple[type[PipelineConfig], type[SamplingParam]] | None:
    _discover_and_register_pipelines()
    return _PIPELINE_CONFIG_REGISTRY.get(pipeline_class_name)


# --- Part 2: Config Registration ---


@dataclasses.dataclass
class ConfigInfo:
    """Encapsulates sampling + pipeline config classes for a model family."""

    sampling_param_cls: type[SamplingParam] | None
    pipeline_config_cls: type[PipelineConfig]
    workload_types: tuple[WorkloadType, ...]
    model_family: str | None = None
    default_preset: str | None = None
    # When set, overrides the model_index `_class_name` for pipeline resolution.
    # Lets a model family map to a specific pipeline class by path/detector
    # (e.g. a T2V and I2V checkpoint that share a `_class_name`).
    pipeline_cls_name: str | None = None


# The central registry mapping a model name to its configuration information
_CONFIG_REGISTRY: dict[str, ConfigInfo] = {}

# Mappings from Hugging Face model paths to our internal model names
_MODEL_HF_PATH_TO_NAME: dict[str, str] = {}

# Detectors to identify model families from paths or class names
_MODEL_NAME_DETECTORS: list[tuple[str, Callable[[str], bool]]] = []


def register_configs(
    sampling_param_cls: type[SamplingParam] | None,
    pipeline_config_cls: type[PipelineConfig],
    workload_types: tuple[WorkloadType, ...],
    hf_model_paths: list[str] | None = None,
    model_detectors: list[Callable[[str], bool]] | None = None,
    model_family: str | None = None,
    default_preset: str | None = None,
    pipeline_cls_name: str | None = None,
) -> None:
    """Register config classes for a model family.

    workload_types declares which UI workload options this config supports.
    Use () for configs not exposed as workload options.
    """
    model_id = str(len(_CONFIG_REGISTRY))
    _CONFIG_REGISTRY[model_id] = ConfigInfo(sampling_param_cls, pipeline_config_cls, workload_types, model_family,
                                            default_preset, pipeline_cls_name)

    for path in hf_model_paths or ():
        if path in _MODEL_HF_PATH_TO_NAME:
            logger.warning("Model path '%s' is already mapped to '%s' and will be overwritten by '%s'.", path,
                           _MODEL_HF_PATH_TO_NAME[path], model_id)
        _MODEL_HF_PATH_TO_NAME[path] = model_id

    _MODEL_NAME_DETECTORS.extend((model_id, detector) for detector in model_detectors or ())


def get_model_short_name(model_id: str) -> str:
    return model_id.split("/")[-1]


def _longest_common_substring_length(left: str, right: str) -> int:
    """Length of the longest substring shared by ``left`` and ``right``."""
    matcher = difflib.SequenceMatcher(None, left, right, autojunk=False)
    return matcher.find_longest_match(0, len(left), 0, len(right)).size


def _pattern_specificity(model_id: str, path_lower: str) -> int:
    """How specifically ``path_lower`` points at ``model_id``: the longest
    substring it shares with any of the model's registered HF paths (short
    names). Unlike plain containment this still scores truncated or
    re-hyphenated local directory names (e.g. ``ltx-2.3-distilled``). An
    entry registered only through detectors scores 0."""
    return max((_longest_common_substring_length(path_lower, get_model_short_name(registered_path.lower()))
                for registered_path, mapped_id in _MODEL_HF_PATH_TO_NAME.items() if mapped_id == model_id),
               default=0)


def _resolve_class_name(config: dict[str, Any]) -> str | None:
    """Read `_class_name` from a model_index.json/component config dict, unwrapping the
    diffusers `[library, class]` form that some exports write to the bare class name."""
    class_name = config.get("_class_name")
    if isinstance(class_name, list | tuple):
        return class_name[-1] if class_name else None
    return class_name


OPEN_H3_REGENERATE_2K_HF_PATH = "Efficient-Large-Model/Open-H3-Regenerate-2K"


def _is_open_h3_regenerate_2k_release(model_path: str) -> bool:
    return os.path.isfile(os.path.join(model_path, "lora", "open_h3_regenerate_2k_lora.safetensors"))


def _get_config_info(
    model_path: str,
    *,
    raise_on_missing: bool = True,
    revision: str | None = None,
    allow_remote: bool = True,
) -> ConfigInfo | None:
    # Normalize only the lookup key; keep the real path for manifest IO and detectors.
    lookup_path = model_path.rstrip("/") or model_path
    parts = lookup_path.split("/")
    # Standard Hugging Face cache layout: models--{org}--{name}/snapshots/{revision}.
    if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
        lookup_path = parts[-3][len("models--"):].replace("--", "/", 1)

    # 1. Exact match
    if lookup_path in _MODEL_HF_PATH_TO_NAME:
        logger.debug("Resolved model path '%s' from exact path match.", model_path)
        return _CONFIG_REGISTRY.get(_MODEL_HF_PATH_TO_NAME[lookup_path])

    # 2. Partial match: use short model name.
    model_name = get_model_short_name(lookup_path.lower())
    for registered_model_hf_id in sorted(_MODEL_HF_PATH_TO_NAME, key=len, reverse=True):
        if get_model_short_name(registered_model_hf_id.lower()) == model_name:
            logger.debug("Resolved model name '%s' from partial path match.", registered_model_hf_id)
            return _CONFIG_REGISTRY.get(_MODEL_HF_PATH_TO_NAME[registered_model_hf_id])

    # 3. Use detectors (path or model_index pipeline name).
    if os.path.exists(model_path) and _is_open_h3_regenerate_2k_release(model_path):
        # The release keeps its Diffusers manifest under base_model/, so a renamed local copy has no root manifest.
        return _CONFIG_REGISTRY.get(_MODEL_HF_PATH_TO_NAME[OPEN_H3_REGENERATE_2K_HF_PATH])
    if os.path.exists(model_path):
        config = verify_model_config_and_directory(model_path, required_component_dirs=[])
    elif allow_remote:
        config = maybe_download_model_index(model_path, revision=revision)
    else:
        # Offline resolution still matches the path-name detectors; only the model index is unavailable.
        config = {}

    pipeline_name = (_resolve_class_name(config) or "").lower()
    scheduler = config.get("scheduler")
    if (pipeline_name == "heliospyramidpipeline" and config.get("is_distilled") is True and isinstance(scheduler, list)
            and len(scheduler) >= 2 and scheduler[1] == "HeliosDMDScheduler"):
        helios_model_id = _MODEL_HF_PATH_TO_NAME.get("BestWishYsh/Helios-Distilled")
        if helios_model_id is not None:
            logger.debug("Resolved Helios-Distilled from authoritative model index metadata.")
            return _CONFIG_REGISTRY.get(helios_model_id)
    variant = config.get("fastvideo_ltx2_variant", "").lower()

    matched_model_names: list[str] = []
    for model_id, detector in _MODEL_NAME_DETECTORS:
        if detector(model_path.lower()) or detector(pipeline_name) or detector(variant):
            logger.debug("Matched model name '%s' using a registered detector.", model_id)
            matched_model_names.append(model_id)

    if matched_model_names:
        if len(matched_model_names) > 1:
            # The first detector match always wins: registration order is the
            # supported precedence (dedicated entries register before broad
            # family ones, e.g. LTX-2 distilled before LTX-2 base), even when
            # a path detector and a class-name detector disagree.
            # Specificity only silences the warning, when the first match shares
            # more of the query path with its registered HF paths than every
            # other match does (e.g. an LTX-2.3 distilled directory that the
            # LTX-2 base detector also claims through the shared class name).
            path_lower = model_path.lower()
            first_score, *other_scores = [_pattern_specificity(name, path_lower) for name in matched_model_names]
            if first_score <= max(other_scores):
                logger.warning(
                    "Multiple models matched for path '%s': %s. Using the first matched: '%s'.",
                    model_path,
                    matched_model_names,
                    matched_model_names[0],
                )
        return _CONFIG_REGISTRY.get(matched_model_names[0])

    if raise_on_missing:
        raise RuntimeError(f"No model info found for model path: {model_path}")
    return None


def _token_detector(
    any_of: tuple[str, ...], require: tuple[str, ...] = (), exclude: tuple[str, ...] = ()) -> Callable[[str], bool]:
    """Match names that contain one of ``any_of``, all of ``require`` and none of ``exclude``, ignoring case."""

    def detector(path: str) -> bool:
        path_lower = path.lower()
        return (any(token in path_lower for token in any_of) and all(token in path_lower for token in require)
                and not any(token in path_lower for token in exclude))

    return detector


def _last_component(path: str) -> str:
    return path.lower().rstrip("/").rsplit("/", 1)[-1]


def _mmaudio_variant_detector(expected: str) -> Callable[[str], bool]:

    def detector(path: str) -> bool:
        normalized = path.lower().replace("-", "_")
        return expected in normalized and (expected == "large_44k_v2" or "large_44k_v2" not in normalized)

    return detector


def _unversioned_mmaudio_detector(*, mode: str) -> Callable[[str], bool]:
    # This fallback is path-only. Matching ``mmaudiopipeline`` would also
    # fire for every variant-specific model_index and create ambiguity.
    excluded = ("mmaudiopipeline", "small_16k", "small_44k", "medium_44k", "large_44k")

    def detector(path: str) -> bool:
        normalized = path.lower().replace("-", "_")
        if "mmaudio" not in normalized or any(token in normalized for token in excluded):
            return False
        return ("16k" in normalized) == (mode == "16k")

    return detector


def _kandinsky6_detector(*, sr: bool, distilled: bool) -> Callable[[str], bool]:
    """Kandinsky6 VSR (``sr``) or TI2VA names, each split into base and distilled checkpoints."""

    def detector(path: str) -> bool:
        path_lower = path.lower()
        if "kandinsky6" not in path_lower and "kandinsky-6" not in path_lower:
            return False
        # The SR and distilled markers only count in the last path component, so a parent
        # directory called "sr" does not make a TI2VA checkpoint SR.
        name = _last_component(path)
        normalized = name.replace("_", "-").replace(".", "-")
        is_sr = ("6sr" in normalized or "superres" in normalized or "super-res" in normalized
                 or any(token in ("sr", "vsr") for token in normalized.split("-")))
        return is_sr == sr and ("distill" in name) == distilled

    return detector


def _is_cosmos25_dfd(path: str) -> bool:
    # "dfd" is matched in the last path component only so a parent directory that
    # merely contains "dfd" cannot re-label a base Predict2.5 package.
    tokens = ("cosmos25", "cosmos2_5", "cosmos2.5", "cosmos-predict2.5")
    return "dfd" in _last_component(path) and any(token in path.lower() for token in tokens)


def _is_pan2(name: str) -> bool:
    name = name.lower()
    return "pan2modularpipeline" in name or re.search(r"(^|[/_-])(fast)?pan-?2([/_.-]|$)", name) is not None


def _register_wan_configs(definitions: tuple[WanModelDefinition, ...]) -> None:
    for definition in definitions:
        register_configs(
            sampling_param_cls=None,
            pipeline_config_cls=getattr(wan_pipeline_config, definition.pipeline_config),
            workload_types=tuple(WorkloadType(value) for value in definition.workload_types),
            hf_model_paths=list(definition.hf_model_paths),
            model_detectors=[definition.matches] if definition.match_any else None,
            model_family="wan",
            default_preset=definition.preset,
        )


def _register_configs() -> None:
    """Register every model family.

    Positional arguments: sampling params, pipeline config, workloads, HF paths, detectors, family, default preset,
    pinned pipeline class. The first matching detector wins, so specific entries come before broad family ones.
    """
    T2V, I2V, T2I = WorkloadType.T2V, WorkloadType.I2V, WorkloadType.T2I
    T2A, V2A = WorkloadType.T2A, WorkloadType.V2A

    register_configs(None, HeliosPipelineConfig, (T2V, ), ["BestWishYsh/Helios-Distilled"], None, "helios",
                     "helios_distilled_t2v", "HeliosPyramidPipeline")

    # Official MMAudio video/text-to-audio variants. Converted directories keep
    # the variant in their path, allowing the registry to select the matching
    # 16 kHz or 44.1 kHz component configuration before any modules are loaded.
    mmaudio_variants = (
        ("small_16k", MMAudioSmall16kV2AConfig),
        ("small_44k", MMAudioSmall44kV2AConfig),
        ("medium_44k", MMAudioMedium44kV2AConfig),
        ("large_44k_v2", MMAudioLarge44kV2PipelineConfig),
        ("large_44k", MMAudioLarge44kV2AConfig),
    )
    for variant, pipeline_config_cls in mmaudio_variants:
        register_configs(None, pipeline_config_cls, (V2A, T2A),
                         [f"FastVideo/MMAudio-{variant.replace('_', '-')}-Diffusers"],
                         [_mmaudio_variant_detector(variant)], "mmaudio", f"mmaudio_{variant}", "MMAudioPipeline")
    # Preserve converted preprocessing trees and older local checkpoint names
    # that predate explicit variant tags.
    register_configs(None, MMAudioSmall16kV2AConfig, (V2A, T2A), None, [_unversioned_mmaudio_detector(mode="16k")],
                     "mmaudio", "mmaudio_small_16k", "MMAudioPipeline")
    register_configs(None, MMAudioV2AConfig, (V2A, T2A), None, [_unversioned_mmaudio_detector(mode="44k")], "mmaudio",
                     "mmaudio_large_44k_v2", "MMAudioPipeline")

    # LTX-2.5 — registered before every older/generic LTX entry so its
    # ancestral-sampling preset and architecture flags cannot be shadowed.
    register_configs(None, LTX2T2VConfig, (T2V, I2V),
                     ["FastVideo/LTX-2.5-Distilled-Diffusers", "FastVideo/LTX2.5-Distilled-Diffusers"],
                     [_token_detector(
                         ("ltx-2.5", "ltx2.5"), require=("distilled", ))], "ltx2", "ltx2_5_distilled_two_stage")
    # Raw Lightricks LTX-2.5 dev split checkpoints must first be converted
    # into the standard component layout consumed by FastVideo loaders.
    register_configs(None, LTX2T2VConfig, (T2V, I2V),
                     ["FastVideo/LTX-2.5-Dev-Diffusers", "FastVideo/LTX2.5-Dev-Diffusers"],
                     [_token_detector(("ltx-2.5", "ltx2.5"), exclude=("distilled", ))], "ltx2", "ltx2_5_dev")
    # LTX-2 (distilled, including the 2.3 aliases) — registered before the base
    # entries: the base detector also fires on the shared ``ltx2pipeline`` class
    # name, which carries no "distilled" marker, and would otherwise win for the
    # absolute path of a distilled checkpoint.
    register_configs(None, LTX2T2VConfig, (T2V, ), [
        "FastVideo/LTX2-Distilled-Diffusers", "FastVideo/LTX2.3-Distilled-Diffusers",
        "FastVideo/LTX-2.3-Distilled-Diffusers"
    ], [_token_detector(("ltx2", "ltx-2"), require=("distilled", ))], "ltx2", "ltx2_distilled")
    # LTX-2.3 (base) — uses the same pipeline config; the new arch flags are
    # read from the checkpoint config.json.
    register_configs(
        None, LTX2T2VConfig, (T2V, ), ["Lightricks/LTX-2.3", "FastVideo/LTX2.3-base", "FastVideo/LTX2.3-Diffusers"], [
            _token_detector(
                ("lightricks/ltx-2.3", "ltx2.3-base", "ltx2.3-diffusers", "ltx-2.3-diffusers"), exclude=("distilled", ))
        ], "ltx2", "ltx2_3_base")
    # LTX-2 (base) — excludes 2.3 so the dedicated 2.3 entry above wins.
    register_configs(None, LTX2T2VConfig, (T2V, ),
                     ["Lightricks/LTX-2", "FastVideo/LTX2-base", "FastVideo/LTX2-Diffusers"],
                     [_token_detector(("ltx2", "ltx-2"), exclude=("distilled", "2.3"))], "ltx2", "ltx2_base")

    # Stable Audio Open (text-to-audio). Both variants must be loaded
    # from the FastVideo-curated converted Diffusers-format repos —
    # the upstream `stabilityai/stable-audio-open-{1.0,small}` repos
    # ship `model.safetensors` as a single monolithic checkpoint with
    # no per-component subfolders our standard loader can consume. See
    # `scripts/checkpoint_conversion/stable_audio_to_diffusers.py`.
    # T2V stays as a backward-compatible alias for existing callers. The detectors also
    # run on resolved HF cache paths, which write `--` between org and repo.
    register_configs(None, StableAudioT2AConfig, (T2A, T2V), ["FastVideo/stable-audio-open-1.0-Diffusers"],
                     [_token_detector(("stable-audio-open-1", ))], "stable_audio", "stable_audio_open_1_0_base")
    # Small variant uses its own `pipeline_config_cls` so it picks up
    # the smaller (524288-sample) training window in `sample_size` /
    # `max_audio_duration_s`.
    register_configs(None, StableAudioOpenSmallConfig, (T2A, T2V), ["FastVideo/stable-audio-open-small-Diffusers"],
                     [_token_detector(("stable-audio-open-small", ))], "stable_audio", "stable_audio_open_small")

    # Flux2 Klein (distilled, 4-step, no guidance)
    register_configs(None, Flux2KleinPipelineConfig, (T2I, ),
                     ["black-forest-labs/FLUX.2-klein-4B", "black-forest-labs/FLUX.2-klein-9B"],
                     [_token_detector(("flux.2-klein", "flux2-klein", "flux2klein"))], "flux2", "flux2_klein_4b")
    # Flux2 (full, Mistral3 text encoder, embedded guidance)
    register_configs(None, Flux2PipelineConfig, (T2I, ), ["black-forest-labs/FLUX.2-dev"],
                     [_token_detector(
                         ("flux.2", "flux2", "flux_2", "flux-2"), exclude=("klein", ))], "flux2", "flux2_dev")

    # Hunyuan 1.5 (specific)
    register_configs(None, Hunyuan15T2V480PConfig, (T2V, ),
                     ["hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v"],
                     [_token_detector(("hunyuan15", "hunyuanvideo15", "hunyuanvideo-1.5", "hunyuanvideo_1.5"))],
                     "hunyuan15", "hunyuan15_t2v_480p")
    register_configs(None, Hunyuan15I2V480PStepDistilledConfig, (I2V, ),
                     ["hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled"], None, "hunyuan15",
                     "hunyuan15_i2v_480p_distilled")
    register_configs(None, Hunyuan15T2V720PConfig, (T2V, ),
                     ["hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_t2v"], None, "hunyuan15",
                     "hunyuan15_t2v_720p")
    register_configs(None, Hunyuan15I2V720PConfig, (I2V, ),
                     ["hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_i2v_distilled"], None, "hunyuan15",
                     "hunyuan15_i2v_720p_distilled")
    register_configs(None, Hunyuan15SR1080PConfig, (),
                     ["weizhou03/HunyuanVideo-1.5-Diffusers-1080p", "weizhou03/HunyuanVideo-1.5-Diffusers-1080p-2SR"],
                     None, "hunyuan15", "hunyuan15_sr_1080p")

    # Hunyuan (excludes hyworld, versioned models, and removed GameCraft checkpoints)
    register_configs(None, HunyuanConfig, (T2V, ), ["hunyuanvideo-community/HunyuanVideo"],
                     [_token_detector(
                         ("hunyuan", ), exclude=("gamecraft", "hyworld", "1.5", "1-5"))], "hunyuan", "hunyuan_t2v")
    register_configs(None, FastHunyuanConfig, (T2V, ), ["FastVideo/FastHunyuan-diffusers"], None, "hunyuan",
                     "fast_hunyuan_t2v")
    register_configs(None, HYWorldConfig, (), ["FastVideo/HY-WorldPlay-Bidirectional-Diffusers"],
                     [_token_detector(("hyworld", ))], "hyworld", "hyworld_t2v")

    register_configs(None, LingBotWorld2CausalFastI2V480PConfig, (I2V, ), ["robbyant/lingbot-world-v2-14b-causal-fast"],
                     [_token_detector(("lingbot-world-v2-14b-causal-fast", "lingbotworld2causalfastpipeline"))],
                     "lingbotworld2", "lingbotworld2_causal_fast_i2v")
    # LingBotWorld-Fast — registered BEFORE the LingBotWorld base entry so its
    # detector wins when both fire (e.g. for "lingbotworldfast" names).
    register_configs(None, LingBotWorldFastI2V480PConfig, (I2V, ), ["FastVideo/LingBot-World-Fast-Diffusers"],
                     [_token_detector(("lingbot-world-fast", "lingbotworldfast", "lingbotworldcausaldmdpipeline"))],
                     "lingbotworld_fast", "lingbotworld_fast_i2v", "LingBotWorldFastPipeline")
    register_configs(None, LingBotWorldI2V480PConfig, (I2V, ), ["FastVideo/LingBot-World-Base-Cam-Diffusers"], [
        _token_detector(("lingbotworld", "lingbot-world"), exclude=("causal-fast", "causalfast", "-fast", "causaldmd"))
    ], "lingbotworld", "lingbotworld_i2v")
    # LingBot-Video MoE T2V with the released second-stage refiner, then Dense T2V.
    register_configs(None, LingBotVideoT2VConfig, (T2V, ), ["FastVideo/LingBot-Video-MoE-30B-A3B-Diffusers"],
                     [_token_detector(("lingbotvideomoepipeline", ))], "lingbot_video", "lingbot_video_moe_refiner_t2v",
                     "LingBotVideoPipeline")
    register_configs(None, LingBotVideoT2VConfig, (T2V, ), ["FastVideo/LingBot-Video-Dense-1.3B-Diffusers"],
                     [_token_detector(("lingbotvideodensepipeline", ))], "lingbot_video", "lingbot_video_dense_t2v",
                     "LingBotVideoPipeline")

    # t2v/i2v exclude each other so a checkpoint stored under a directory
    # containing the other token (e.g. ~/i2v_experiments/kandinsky5-t2v-ft)
    # falls through to the model_index _class_name fallback detectors below
    # instead of being misrouted.
    kandinsky5 = partial(_token_detector, ("kandinsky5", "kandinsky-5"))
    register_configs(None, Kandinsky5T2VConfig, (T2V, ), ["kandinskylab/Kandinsky-5.0-T2V-Lite-sft-5s-Diffusers"],
                     [kandinsky5(("t2v", "lite"), ("i2v", "distilled"))], "kandinsky5", "kandinsky5_t2v_lite_5s",
                     "Kandinsky5T2VPipeline")
    register_configs(None, Kandinsky5T2VConfig, (T2V, ), ["kandinskylab/Kandinsky-5.0-T2V-Pro-sft-5s-Diffusers"],
                     [kandinsky5(("t2v", "pro"), ("i2v", "distilled"))], "kandinsky5", "kandinsky5_t2v_pro_5s")
    register_configs(None, Kandinsky5T2VConfig, (T2V, ),
                     ["kandinskylab/Kandinsky-5.0-T2V-Lite-distilled16steps-5s-Diffusers"],
                     [kandinsky5(("t2v", "lite", "distilled"),
                                 ("i2v", ))], "kandinsky5", "kandinsky5_t2v_lite_distilled_5s")
    register_configs(None, Kandinsky5T2VConfig, (T2V, ), ["kandinskylab/Kandinsky-5.0-T2V-Pro-distilled-5s-Diffusers"],
                     [kandinsky5(("t2v", "pro", "distilled"),
                                 ("i2v", ))], "kandinsky5", "kandinsky5_t2v_pro_distilled_5s")
    register_configs(None, Kandinsky5I2VConfig, (I2V, ), ["kandinskylab/Kandinsky-5.0-I2V-Lite-5s-Diffusers"],
                     [kandinsky5(("i2v", "lite"), ("t2v", "distilled"))], "kandinsky5", "kandinsky5_i2v_lite_5s",
                     "Kandinsky5I2VPipeline")
    register_configs(None, Kandinsky5I2VConfig, (I2V, ), ["kandinskylab/Kandinsky-5.0-I2V-Pro-sft-5s-Diffusers"],
                     [kandinsky5(("i2v", "pro"), ("t2v", "distilled"))], "kandinsky5", "kandinsky5_i2v_pro_5s")
    register_configs(None, Kandinsky5I2VConfig, (I2V, ), ["kandinskylab/Kandinsky-5.0-I2V-Pro-distilled-5s-Diffusers"],
                     [kandinsky5(("i2v", "pro", "distilled"),
                                 ("t2v", ))], "kandinsky5", "kandinsky5_i2v_pro_distilled_5s")
    # Lite I2V Distilled has no official hub repo yet; local conversions get
    # distilled sampling defaults instead of the sft ones of the fallback.
    register_configs(None, Kandinsky5I2VConfig, (), None, [kandinsky5(("i2v", "lite", "distilled"), ("t2v", ))],
                     "kandinsky5", "kandinsky5_i2v_lite_distilled_5s", "Kandinsky5I2VPipeline")
    # Kandinsky5 fallbacks — registered AFTER the variant detectors so those
    # win first-match. Catch checkpoints the variant detectors cannot resolve:
    # token-less local paths matched via the model_index _class_name
    # ("kandinsky5t2vpipeline" carries no lite/pro marker), variant combos
    # without a dedicated entry, and t2v+i2v ambiguous paths resolved by the
    # checkpoint's _class_name.
    register_configs(None, Kandinsky5T2VConfig, (), None, [kandinsky5(("t2v", ), ("i2v", ))], "kandinsky5",
                     "kandinsky5_t2v_lite_5s", "Kandinsky5T2VPipeline")
    register_configs(None, Kandinsky5I2VConfig, (), None, [kandinsky5(("i2v", ), ("t2v", ))], "kandinsky5",
                     "kandinsky5_i2v_lite_5s", "Kandinsky5I2VPipeline")

    # Kandinsky6 video super-resolution (video -> video). There is no V2V WorkloadType, so, like the Hunyuan15 SR
    # entry, it declares no workload. Both bundles share the pipeline; the distilled one (PiflowScheduler, 2 steps)
    # gets its own preset.
    register_configs(None, Kandinsky6SRPipelineConfig, (),
                     ["kandinskylab/Kandinsky-6.0-VSR-distilled2steps-5s-Diffusers"],
                     [_kandinsky6_detector(sr=True, distilled=True)], "kandinsky6_sr", "kandinsky6_sr_distilled",
                     "Kandinsky6SRPipeline")
    register_configs(None, Kandinsky6SRPipelineConfig, (), ["kandinskylab/Kandinsky-6.0-VSR-5s-Diffusers"],
                     [_kandinsky6_detector(sr=True, distilled=False)], "kandinsky6_sr", "kandinsky6_sr",
                     "Kandinsky6SRPipeline")
    # Kandinsky6 (TI2VA) -- a single pipeline handles text-only and
    # image+text calls (see Kandinsky6TI2VAPipeline's docstring), so unlike
    # Kandinsky5 there is no t2v/i2v detector split, only base vs pi-Flow
    # distilled. Both bundles declare the same model_index `_class_name`, so a
    # local copy counts as distilled only when its directory name is a
    # Kandinsky-6 name containing "distill"; any other directory resolves to
    # the base entry.
    register_configs(
        None, Kandinsky6TI2VAConfig, (T2V, I2V),
        ["kandinskylab/Kandinsky-6.0-Pro-distill-5s-Diffusers", "kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers"],
        [_kandinsky6_detector(sr=False, distilled=True)], "kandinsky6", "kandinsky6_ti2va_distilled",
        "Kandinsky6TI2VAPipeline")
    register_configs(None, Kandinsky6TI2VAConfig, (T2V, I2V), [
        "kandinskylab/Kandinsky-6.0-Pro-5s-Diffusers", "kandinskylab/Kandinsky-6.0-Pro-sft-5s-Diffusers",
        "kandinskylab/Kandinsky-6.0-Lite-5s-Diffusers"
    ], [_kandinsky6_detector(sr=False, distilled=False)], "kandinsky6", "kandinsky6_ti2va", "Kandinsky6TI2VAPipeline")

    register_configs(
        MatrixGame2SamplingParam,
        MatrixGame2I2V480PConfig,
        (I2V, ),
        [
            "FastVideo/Matrix-Game-2.0-Base-Distilled-Diffusers",
            "FastVideo/Matrix-Game-2.0-GTA-Distilled-Diffusers",
            "FastVideo/Matrix-Game-2.0-TempleRun-Distilled-Diffusers",
            # Legacy HF paths (kept for backward compat - pre-rename names):
            "FastVideo/Matrix-Game-2.0-Base-Diffusers",
            "FastVideo/Matrix-Game-2.0-GTA-Diffusers",
            "FastVideo/Matrix-Game-2.0-TempleRun-Diffusers",
            # Zelda World Model
            "mignonjia/mg_longtuning_distilled_zelda",  # streaming long tuning, init from mg_sf_distilled_zelda_1k_steps
            "mignonjia/mg_sf_distilled_zelda_1k_steps",  # distilled using self forcing for 1k steps
            "mignonjia/mg_sf_distilled_zelda",  # distilled using self forcing for 3k steps
            "mignonjia/mg_causal_zelda",
            "mignonjia/mg_bidirectional_zelda",
        ],
        [_token_detector(("matrix-game-2", "matrixgame2"))],
        "matrixgame",
        "matrixgame2_i2v",
    )
    register_configs(MatrixGame3SamplingParam, MatrixGame3I2V720PConfig, (I2V, ),
                     ["FastVideo/Matrix-Game-3.0-Base-Distilled-Diffusers"],
                     [_token_detector(("matrix-game-3", "matrixgame3"))], "matrixgame", "matrixgame3_i2v")

    # GEN3C (must register before generic Cosmos detector)
    register_configs(None, Gen3CConfig, (T2V, ), ["FastVideo/GEN3C-Cosmos-7B-Diffusers"],
                     [_token_detector(("gen3c", ))], "gen3c", "gen3c_cosmos_7b")
    # Cosmos 2.5 DFD V2W (2B). Register before the generic Cosmos 2.5
    # detector so converted directories whose names contain DFD select the
    # fixed four-step I2V preset.
    register_configs(None, Cosmos25Config, (I2V, ), None, [_is_cosmos25_dfd], "cosmos25", "cosmos25_dfd_v2w_2b")
    register_configs(None, Cosmos25Config, (T2V, ), ["KyleShao/Cosmos-Predict2.5-2B-Diffusers"],
                     [_token_detector(("cosmos25", "cosmos2_5", "cosmos2.5", "cosmos-predict2.5"), exclude=("14b", ))],
                     "cosmos25", "cosmos25_predict2_2b")
    register_configs(None, Cosmos25_14BConfig, (T2V, ), ["nvidia/Cosmos-Predict2.5-14B"],
                     [_token_detector(("cosmos25", "cosmos2_5", "cosmos2.5"), require=("14b", ))], "cosmos25",
                     "cosmos25_predict2_2b")
    register_configs(None, CosmosConfig, (T2V, ), ["nvidia/Cosmos-Predict2-2B-Video2World"],
                     [_token_detector(
                         ("cosmos", ), exclude=("2.5", "2_5", "25", "gen3c"))], "cosmos", "cosmos_predict2_2b")

    _register_wan_configs(WAN_MODEL_DEFINITIONS)

    # Pika H3 Flex. It reuses MiniMax-H3's components, but its six-forward
    # re-noise sampler and bucket geometry are a separate family contract.
    register_configs(PikaH3FlexSamplingParam, PikaH3FlexPipelineConfig, (T2V, I2V), ["Pika-Labs/Pika-H3-Flex"], [
        _token_detector(
            ("pika-h3-flex", "pika_h3_flex", "pikah3flexmodularpipeline", "pikah3flexref2vamodularpipeline"))
    ], "pika_h3_flex", "pika_h3_flex_t2va", "PikaH3FlexModularPipeline")
    # Open-H3-Regenerate-2K (video -> video). Registered before MiniMax H3 so the first matching detector wins. There is
    # no V2V WorkloadType, so, like the Kandinsky6 SR entries, it declares no workload.
    register_configs(None, OpenH3Regenerate2KPipelineConfig, (), [OPEN_H3_REGENERATE_2K_HF_PATH],
                     [_token_detector(("open-h3-regenerate", "open_h3_regenerate", "openh3regenerate2kpipeline"))],
                     "open_h3_regenerate_2k", "open_h3_regenerate_2k", "OpenH3Regenerate2KPipeline")
    # MiniMax H3. FastH3 full checkpoints need not carry a Diffusers model_index.json; the native full-checkpoint
    # loader still uses the standard H3 graph, so the pipeline class is pinned.
    register_configs(None, MiniMaxH3PipelineConfig, (T2V, I2V), [
        "MiniMaxAI/MiniMax-H3", "FastVideo/FastVideo-Minimax-FastH3-Preview-v0.2",
        "FastVideo/FastVideo-FastH3-8-Step-V2"
    ], [
        _token_detector(
            ("minimax-h3", "minimax_h3", "fasth3", "minimaxh3modularpipeline", "minimaxh3ref2vamodularpipeline"))
    ], "minimax_h3", "minimax_h3_t2va", "MiniMaxH3ModularPipeline")

    # PAN2: one pipeline runs text-to-video, and image-to-video when the request carries a first frame. FastPAN2, its
    # 8-call distilled student, is the same pipeline; its fastvideo_inference.json selects the PDD sampler.
    register_configs(None, PAN2PipelineConfig, (T2V, I2V), ["IFM/PAN2", "IFM/FastPAN2"], [_is_pan2], "pan2", "pan2_t2v",
                     "PAN2ModularPipeline")

    register_configs(None, SD35Config, (T2I, ), ["stabilityai/stable-diffusion-3.5-medium"],
                     [_token_detector(("sd35", "stablediffusion3", "stabilityai__stable-diffusion-3.5-medium"))],
                     "sd35", "sd35_medium")
    # FLUX.1-dev (Diffusers)
    register_configs(FluxSamplingParam, FluxPipelineConfig, (T2I, ), ["black-forest-labs/FLUX.1-dev"], [
        lambda path: "fluxpipeline" in path,
        lambda path: "flux.1-dev" in path or "flux_1_dev" in path,
        lambda path: "/flux/" in path or path.endswith("/flux"),
    ])
    register_configs(None, QwenImage21PipelineConfig, (T2I, WorkloadType.I2I), ["Qwen/Qwen-Image-2.1"],
                     [lambda path: "qwenimage21pipeline" in path or "qwen-image-2.1" in path or "qwen_image21" in path],
                     "qwen_image21", "qwen_image21", "QwenImage21Pipeline")


# --- Part 3: Main Resolver ---


@dataclasses.dataclass
class ModelInfo:
    pipeline_cls: type[ComposedPipelineBase]
    sampling_param_cls: type[SamplingParam]
    pipeline_config_cls: type[PipelineConfig]


@lru_cache(maxsize=32)
def get_model_info(
    model_path: str,
    pipeline_type: PipelineType | str | None = None,
    workload_type: WorkloadType | None = None,
    override_pipeline_cls_name: str | None = None,
    revision: str | None = None,
) -> ModelInfo:
    from fastvideo.pipelines.pipeline_registry import (PipelineType, get_pipeline_registry)

    if pipeline_type is None:
        pipeline_type = PipelineType.BASIC
    elif isinstance(pipeline_type, str):
        pipeline_type = PipelineType.from_string(pipeline_type)

    if workload_type is None:
        workload_type = WorkloadType.T2V

    config_info = _get_config_info(model_path, revision=revision)
    assert config_info is not None, "config_info must be resolved"

    if override_pipeline_cls_name:
        # Explicit override: skip config resolution entirely so checkpoints
        # without a diffusers model_index.json keep working (and no download
        # is triggered just to log the replaced name).
        pipeline_name: str | None = override_pipeline_cls_name
        logger.info("Using override pipeline class name %s", pipeline_name)
    elif config_info.pipeline_cls_name is not None:
        # The resolved (path/detector-based) config pins the pipeline class, e.g. an I2V checkpoint whose
        # `_class_name` would otherwise resolve to the T2V pipeline. The manifest is not read: a release such as
        # Open-H3-Regenerate-2K keeps it in a subfolder.
        pipeline_name = config_info.pipeline_cls_name
        logger.info("Pinned pipeline class name %s", pipeline_name)
    else:
        if os.path.exists(model_path):
            config = verify_model_config_and_directory(model_path, required_component_dirs=[])
        else:
            config = maybe_download_model_index(model_path, revision=revision)
        pipeline_name = _resolve_class_name(config)

    if pipeline_name is None:
        raise ValueError("Model config does not contain a _class_name attribute. "
                         "Only diffusers format is supported.")

    pipeline_cls = get_pipeline_registry(pipeline_type).resolve_pipeline_cls(pipeline_name, pipeline_type,
                                                                             workload_type)
    return ModelInfo(pipeline_cls=pipeline_cls,
                     sampling_param_cls=config_info.sampling_param_cls or SamplingParam,
                     pipeline_config_cls=config_info.pipeline_config_cls)


def get_pipeline_config_cls_from_name(pipeline_name_or_path: str) -> type[PipelineConfig]:
    config_info = _get_config_info(pipeline_name_or_path, raise_on_missing=False)
    if config_info is None:
        raise ValueError(
            f"No match found for pipeline {pipeline_name_or_path}, please check the pipeline name or path.")
    return config_info.pipeline_config_cls


def get_sampling_param_cls_for_name(pipeline_name_or_path: str, *, allow_remote: bool = True) -> Any | None:
    config_info = _get_config_info(pipeline_name_or_path, raise_on_missing=False, allow_remote=allow_remote)
    if config_info is None:
        logger.warning("No match found for pipeline %s, using default sampling param.", pipeline_name_or_path)
        return None
    return config_info.sampling_param_cls


_register_configs()


def _register_presets() -> None:
    from fastvideo.api.presets import register_preset

    families = ("cosmos", "flux_2", "gen3c", "hunyuan", "hunyuan15", "helios", "hyworld", "kandinsky5", "kandinsky6",
                "kandinsky6_sr", "lingbot_video", "lingbotworld", "lingbotworld2", "lingbotworld_fast", "ltx2",
                "magi_human", "matrixgame2", "matrixgame3", "minimax_h3", "pika_h3_flex", "open_h3_regenerate_2k",
                "mmaudio", "pan2", "sd35", "stable_audio", "wan", "qwen_image21")
    # Import every family before registering any preset, so a failed import leaves the preset registry empty.
    groups = [importlib.import_module(f"fastvideo.pipelines.basic.{family}.presets").ALL_PRESETS for family in families]
    for group in groups:
        for preset in group:
            register_preset(preset)


_register_presets()


def get_model_family(model_path: str) -> str | None:
    """Return the ``model_family`` string for a model path, or ``None``."""
    config_info = _get_config_info(model_path, raise_on_missing=False)
    return None if config_info is None else config_info.model_family


def get_default_preset(model_path: str) -> str | None:
    """Return the ``default_preset`` name for a model path."""
    config_info = _get_config_info(model_path, raise_on_missing=False)
    return None if config_info is None else config_info.default_preset


def get_preset_selection(model_path: str, *, allow_remote: bool = True) -> tuple[str | None, str | None]:
    """Return ``(default_preset, model_family)`` for a model path.

    Walks the registry once, unlike :func:`get_default_preset` + :func:`get_model_family`. With
    ``allow_remote=False`` only the registry and local directories are used, so an unresolved
    path returns ``(None, None)`` instead of downloading a Hub manifest.
    """
    config_info = _get_config_info(model_path, raise_on_missing=False, allow_remote=allow_remote)
    if config_info is None:
        return None, None
    return config_info.default_preset, config_info.model_family


def get_registered_model_paths() -> list[str]:
    """Return all registered HuggingFace model paths."""
    return sorted(_MODEL_HF_PATH_TO_NAME)


def get_registered_models_with_workloads(workload_type: str | None = None, ) -> list[dict[str, Any]]:
    """Return dicts with keys id, label and workload_types, optionally only for models that support a
    workload such as "t2v", "i2v" or "t2i"."""
    result: list[dict[str, Any]] = []
    for path in sorted(_MODEL_HF_PATH_TO_NAME):
        config_info = _CONFIG_REGISTRY.get(_MODEL_HF_PATH_TO_NAME[path])
        if config_info is None:
            continue
        workload_values = [w.value for w in config_info.workload_types]
        if workload_type is not None and workload_type.lower() not in workload_values:
            continue
        label = path.split("/")[-1].replace("-", " ").replace("_", " ")
        result.append({"id": path, "label": label, "workload_types": workload_values})
    return result


__all__ = [
    "ConfigInfo",
    "ModelInfo",
    "get_default_preset",
    "get_model_family",
    "get_model_info",
    "get_pipeline_config_cls_from_name",
    "get_registered_model_paths",
    "get_registered_models_with_workloads",
    "get_sampling_param_cls_for_name",
    "get_pipeline_config_classes",
]
