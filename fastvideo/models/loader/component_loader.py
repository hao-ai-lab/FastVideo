# SPDX-License-Identifier: Apache-2.0

import dataclasses
import glob
import json
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Generator
from contextlib import nullcontext
from copy import deepcopy
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import safe_open
from torch.distributed import init_device_mesh
from transformers import AutoImageProcessor, AutoProcessor, AutoTokenizer
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME

import fastvideo.envs as envs
from fastvideo.attention.selector import (
    _active_component_attention_backend_scope,
    _component_attention_backend_scope,
    coerce_attn_backend,
    record_resolved_attention_backend,
)
from fastvideo.configs.models import EncoderConfig, UpsamplerConfig
from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.hooks.layerwise_offload import enable_layerwise_offload
from fastvideo.layers.quantization import get_quantization_config
from fastvideo.logger import init_logger
from fastvideo.models.hf_transformer_utils import get_diffusers_config
from fastvideo.models.loader.fsdp_load import maybe_load_fsdp_model, shard_model
from fastvideo.models.loader.text_encoder_quantization import (
    _configure_text_encoder_quantization,
    _process_quantized_text_encoder_weights,
    _resolve_text_encoder_checkpoint_path,
)
from fastvideo.models.loader.utils import set_default_torch_dtype
from fastvideo.models.loader.weight_utils import (
    filter_duplicate_safetensors_files,
    filter_files_not_needed_for_inference,
    pt_weights_iterator,
    safetensors_weights_iterator,
)
from fastvideo.models.registry import ModelRegistry
from fastvideo.utils import PRECISION_TO_TYPE, is_pin_memory_available

logger = init_logger(__name__)

_MISSING_CLASS_MSG = "Model config does not contain a _class_name attribute. Only diffusers format is supported."
# Diffusers-format AutoencoderKL checkpoints should match exactly; load strictly so missing/unexpected keys are
# surfaced early. Kandinsky6SRVAE: a partially loaded KVAE decodes plausible-looking garbage, so it is strict as well.
_STRICT_VAE_CLASSES = frozenset(
    {"AutoencoderKL", "AutoencoderKLMiniMaxH3", "Kandinsky6SRVAE", "AutoencoderKLQwenImage21"})


def _offload_device() -> torch.device:
    from fastvideo.platforms import current_platform

    return torch.device("mps") if current_platform.is_mps() else torch.device("cpu")


def _strip_keys(config: dict, keys: tuple[str, ...]) -> None:
    for key in keys:
        config.pop(key, None)


def _read_json(path: str) -> Any:
    """Parsed JSON at ``path``, or ``{}`` when the file is missing or not valid JSON."""
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            pass
    return {}


def _index_class_name(fastvideo_args: FastVideoArgs, component: str) -> str | None:
    """The class ``model_index.json`` declares for ``component``.

    Some checkpoints' component config.json omits _class_name even though model_index.json declares it (see
    composed_pipeline_base.load_modules).
    """
    return getattr(fastvideo_args, "_model_index_class_names", {}).get(component)


def _pop_class_name(config: dict, fastvideo_args: FastVideoArgs, component: str) -> str | None:
    name = config.pop("_class_name", None)
    return name if name is not None else _index_class_name(fastvideo_args, component)


def _component_index(model_path: str, prefix: str) -> int:
    """Zero-based index of a numbered component directory: ``text_encoder`` -> 0, ``text_encoder_2`` -> 1."""
    base = os.path.basename(os.path.normpath(model_path))
    if base.startswith(prefix):
        try:
            return int(base.split("_")[-1]) - 1
        except ValueError:
            pass
    return 0


def _safetensors_in(model_path: str) -> list[str]:
    return glob.glob(os.path.join(str(model_path), "*.safetensors"))


def _merge_safetensors(files: list[str], required_in: str | None = None) -> dict[str, torch.Tensor]:
    """Load and merge safetensors shards; with ``required_in``, an empty list is an error naming that directory."""
    if required_in is not None and not files:
        raise ValueError(f"No safetensors files found in {required_in}")
    loaded: dict[str, torch.Tensor] = {}
    for sf_file in files:
        loaded.update(safetensors_load_file(sf_file))
    return loaded


class ComponentLoader(ABC):
    """Base class for loading a specific type of model component."""

    def __init__(self, device=None) -> None:
        self.device = device

    @abstractmethod
    def load(self, model_path: str, fastvideo_args: FastVideoArgs):
        """Load the component at ``model_path``."""
        raise NotImplementedError

    @classmethod
    def for_module_type(cls, module_type: str, transformers_or_diffusers: str) -> "ComponentLoader":
        """Create the loader for a module type, checking the library it is declared to come from."""
        for loader_cls, expected_library, module_types in (
            (SchedulerLoader, "diffusers", ("scheduler", "audio_scheduler")),
            (TransformerLoader, "diffusers",
             ("transformer", "transformer_ref", "sr_transformer", "transformer_2", "transformer_3")),
            (VAELoader, "diffusers", ("vae", "light_vae")),
            (AudioDecoderLoader, "diffusers", ("audio_vae", "audio_decoder")),
            (VocoderLoader, "diffusers", ("vocoder", )),
            (TextEncoderLoader, "transformers", ("text_encoder", "text_encoder_2", "text_encoder_3")),
            (TokenizerLoader, "transformers", ("tokenizer", "tokenizer_2", "tokenizer_3")),
            (ImageProcessorLoader, "transformers", ("image_processor", "feature_extractor")),
            (ImageEncoderLoader, "transformers", ("image_encoder", "image_encoder_2", "image_encoder_3")),
            # Wan-S2V speech conditioning: wav2vec2 encoder + its feature extractor.
            (AudioEncoderLoader, "transformers", ("audio_encoder", )),
            (AudioProcessorLoader, "transformers", ("audio_processor", )),
            (ProcessorLoader, "transformers", ("processor", )),
            # LTX-2 spatial / temporal upsamplers share this path so the SR pipeline picks up real weights
            # instead of the generic config-only loader.
            (UpsamplerLoader, "diffusers", ("upsampler", "upsampler_2", "spatial_upsampler", "temporal_upsampler")),
            # Kandinsky6 SR latent-upscaler bank (x2 / x4 entries). The official Diffusers save_pretrained
            # writes the library as "kandinsky6", the Hub repo as "diffusers".
            (UpsamplerLoader, ("diffusers", "kandinsky6"), ("latent_upscaler", )),
            # Stable Audio's `StableAudioMultiConditioner` bundles T5 + NumberConditioners; not a pure text
            # encoder, so it gets its own loader.
            (ConditionerLoader, "fastvideo", ("conditioner", )),
        ):
            if module_type in module_types:
                # Allow fastvideo.* libraries for custom implementations (e.g. Cosmos2_5Pipeline)
                # that aren't available in diffusers/transformers yet
                if not transformers_or_diffusers.startswith("fastvideo."):
                    allowed = (expected_library, ) if isinstance(expected_library, str) else expected_library
                    assert transformers_or_diffusers in allowed, (
                        f"{module_type} must be loaded from {expected_library}, got {transformers_or_diffusers}")
                return loader_cls()

        logger.warning("No specific loader found for module type: %s. Using generic loader.", module_type)
        return GenericComponentLoader(transformers_or_diffusers)


class TextEncoderLoader(ComponentLoader):
    """Loader for text encoders."""

    @dataclasses.dataclass
    class Source:
        """A source for weights."""

        model_or_path: str
        prefix: str = ""  # prepended to all weight names
        fall_back_to_pt: bool = True  # whether .pt weights can be used
        allow_patterns_overrides: list[str] | None = None  # if set, load exclusively using these patterns

    counter_before_loading_weights: float = 0.0
    counter_after_loading_weights: float = 0.0

    def _prepare_weights(
        self,
        model_name_or_path: str,
        fall_back_to_pt: bool,
        allow_patterns_overrides: list[str] | None,
    ) -> tuple[str, list[str], bool]:
        """Return ``(folder, weight files, whether they are safetensors)`` for a local model directory."""
        assert os.path.isdir(model_name_or_path), "Model path must be a local directory"
        allow_patterns = ["*.safetensors", "*.bin"] + (["*.pt"] if fall_back_to_pt else [])
        if allow_patterns_overrides is not None:
            allow_patterns = allow_patterns_overrides

        use_safetensors = False
        files: list[str] = []
        for pattern in allow_patterns:
            files += glob.glob(os.path.join(model_name_or_path, pattern))
            if files:
                use_safetensors = pattern == "*.safetensors"
                break

        if use_safetensors:
            files = filter_duplicate_safetensors_files(files, model_name_or_path, SAFE_WEIGHTS_INDEX_NAME)
        else:
            files = filter_files_not_needed_for_inference(files)
        if not files:
            raise RuntimeError(f"Cannot find any model weights with `{model_name_or_path}`")
        return model_name_or_path, files, use_safetensors

    def _get_weights_iterator(self, source: "Source", to_cpu: bool) -> Generator[tuple[str, torch.Tensor], None, None]:
        """Get an iterator for the model weights based on the load format."""
        _, files, use_safetensors = self._prepare_weights(source.model_or_path, source.fall_back_to_pt,
                                                          source.allow_patterns_overrides)
        iterator_fn = safetensors_weights_iterator if use_safetensors else pt_weights_iterator
        weights_iterator = iterator_fn(files, to_cpu=to_cpu)
        if self.counter_before_loading_weights == 0.0:
            self.counter_before_loading_weights = time.perf_counter()
        return ((source.prefix + name, tensor) for (name, tensor) in weights_iterator)

    def _get_all_weights(self, model: nn.Module, model_path: str,
                         to_cpu: bool) -> Generator[tuple[str, torch.Tensor], None, None]:
        primary_weights = TextEncoderLoader.Source(
            model_path,
            fall_back_to_pt=getattr(model, "fall_back_to_pt_during_load", True),
            allow_patterns_overrides=getattr(model, "allow_patterns_overrides", None),
        )
        yield from self._get_weights_iterator(primary_weights, to_cpu)
        for source in getattr(model, "secondary_weights", ()):
            yield from self._get_weights_iterator(source, to_cpu)

    @staticmethod
    def _add_ltx_config(model_config: dict, model_path: str) -> None:
        """Fill in the Gemma path and geometry and the connector RoPE options an LTX text encoder needs."""
        repo_root = os.path.dirname(model_path)
        gemma_path = _read_json(os.path.join(repo_root, "model_index.json")).get("gemma_model_path", "")
        if gemma_path:
            if not os.path.isabs(gemma_path):
                model_config["gemma_model_path"] = os.path.normpath(os.path.join(repo_root, gemma_path))
        else:
            candidate = os.path.normpath(os.path.join(model_path, "gemma"))
            if os.path.isdir(candidate):
                model_config["gemma_model_path"] = gemma_path = candidate

        resolved_gemma_path = model_config.get("gemma_model_path", gemma_path)
        gemma_config_path = os.path.join(resolved_gemma_path, "config.json") if resolved_gemma_path else ""
        if os.path.isfile(gemma_config_path):
            try:
                with open(gemma_config_path, encoding="utf-8") as f:
                    gemma_config = json.load(f)
                text_config = gemma_config.get("text_config", gemma_config)
                hidden_size, num_layers = text_config.get("hidden_size"), text_config.get("num_hidden_layers")
                if hidden_size is not None and num_layers is not None:
                    # LTX feature extraction stacks the embedding output plus every Gemma transformer layer. Derive
                    # this from the packed Gemma config so Gemma 4 never inherits Gemma 3's hard-coded 3840x49
                    # geometry.
                    model_config["hidden_size"] = int(hidden_size)
                    model_config["num_hidden_layers"] = int(num_layers)
                    model_config["feature_extractor_in_features"] = int(hidden_size) * (int(num_layers) + 1)
                for field_name in ("num_attention_heads", "pad_token_id", "eos_token_id"):
                    value = text_config.get(field_name, gemma_config.get(field_name))
                    if value is not None:
                        if field_name == "eos_token_id" and isinstance(value, list):
                            value = value[0] if value else 2
                        model_config[field_name] = value
            except (json.JSONDecodeError, OSError, TypeError, ValueError) as exc:
                logger.warning("Unable to derive LTX Gemma geometry from %s: %s", gemma_config_path, exc)

        transformer_config = _read_json(os.path.join(repo_root, "transformer", "config.json"))
        if (not model_config.get("connector_double_precision_rope")
                and transformer_config.get("double_precision_rope") is True):
            model_config["connector_double_precision_rope"] = True
        if "connector_rope_type" not in model_config and transformer_config.get("rope_type") is not None:
            model_config["connector_rope_type"] = transformer_config["rope_type"]

    def load(self, model_path: str, fastvideo_args: FastVideoArgs):
        """Load the text encoders based on the model path, and inference args."""
        model_config = get_diffusers_config(model=model_path)
        _strip_keys(model_config,
                    ("_name_or_path", "transformers_version", "model_type", "tokenizer_class", "torch_dtype"))
        self._add_ltx_config(model_config, model_path)
        logger.info("HF Model config: %s", model_config)

        idx = _component_index(model_path, "text_encoder_")
        encoder_configs = fastvideo_args.pipeline_config.text_encoder_configs
        encoder_precisions = fastvideo_args.pipeline_config.text_encoder_precisions
        if not 0 <= idx < len(encoder_configs):
            raise IndexError(f"text encoder index {idx} out of range for text_encoder_configs "
                             f"(len={len(encoder_configs)}), model_path={model_path}")
        encoder_config = encoder_configs[idx]
        if model_config.get("architectures") == ["CLIPModel"] and isinstance(model_config.get("text_config"), dict):
            valid_arch_fields = {f.name for f in dataclasses.fields(encoder_config.arch_config)}
            text_config = deepcopy(model_config["text_config"])
            model_config = {key: value for key, value in text_config.items() if key in valid_arch_fields}
            model_config["architectures"] = ["CLIPTextModel"]
        encoder_config.update_model_arch(model_config)
        record_resolved_attention_backend(encoder_config)
        if not 0 <= idx < len(encoder_precisions):
            raise IndexError(f"text encoder index {idx} out of range for text_encoder_precisions "
                             f"(len={len(encoder_precisions)}), model_path={model_path}")

        # TODO(will): add support for other dtypes
        return self.load_model(
            model_path,
            encoder_config,
            get_local_torch_device(),
            fastvideo_args,
            encoder_precisions[idx],
            use_text_encoder_override=True,
        )

    def load_model(
            self,
            model_path: str,
            model_config: EncoderConfig,
            target_device: torch.device,
            fastvideo_args: FastVideoArgs,
            dtype: str = "fp16",
            use_text_encoder_override: bool = False,  # prevent subclasses from misusing
            cpu_offload: bool | None = None,
            offload_flag: str = "text_encoder_cpu_offload",
    ):
        runtime_device = get_local_torch_device()
        device_id = runtime_device.index if runtime_device.index is not None else 0
        if cpu_offload is None:
            cpu_offload = getattr(fastvideo_args, offload_flag)
        # Always asked, even without a request: the call also clears the offload flags in ``fastvideo_args``.
        disable_cpu_offload = fastvideo_args.disable_offload_on_unified_memory(device_id, offload_flag=offload_flag)
        if cpu_offload and disable_cpu_offload:
            # Direct loader callers can choose a CPU target before the worker
            # applies its device-local policy. Reset both the request and the
            # target so the model is never constructed on the host first.
            logger.info("Disabling %s on unified-memory device %d", offload_flag, device_id)
            cpu_offload = False
            target_device = runtime_device
        use_cpu_offload = cpu_offload and len(getattr(model_config, "_fsdp_shard_conditions", [])) > 0
        if cpu_offload:
            target_device = _offload_device()

        torch_dtype = PRECISION_TO_TYPE[dtype]
        with set_default_torch_dtype(torch_dtype):
            model_cls, _ = ModelRegistry.resolve_model_cls(getattr(model_config, "architectures", []))
            checkpoint_path = _resolve_text_encoder_checkpoint_path(model_path, fastvideo_args,
                                                                    use_text_encoder_override)
            checkpoint_quant_config = _configure_text_encoder_quantization(model_config, model_cls, checkpoint_path)
            if checkpoint_quant_config is not None:
                if fastvideo_args.override_text_encoder_quant is not None:
                    raise ValueError("Serialized checkpoint quantization is selected from checkpoint metadata; "
                                     "override_text_encoder_quant is an online conversion option and must be unset")
                if torch_dtype not in checkpoint_quant_config.get_supported_act_dtypes():
                    raise ValueError(f"Serialized {checkpoint_quant_config.get_name()} text encoder does not support "
                                     f"activation dtype {torch_dtype}")
                checkpoint_quant_config.validate_runtime(runtime_device)
                logger.info("Selected serialized %s text-encoder checkpoint execution from %s",
                            checkpoint_quant_config.get_name(), checkpoint_path)
            elif use_text_encoder_override and fastvideo_args.override_text_encoder_quant is not None:
                if fastvideo_args.override_text_encoder_safetensors is None:
                    raise ValueError("override_text_encoder_quant is set but override_text_encoder_safetensors is None")
                model_config.quant_config = get_quantization_config(fastvideo_args.override_text_encoder_quant)()

            if getattr(model_cls, "supports_hf_from_pretrained", False):
                model = model_cls.from_pretrained_local(model_path,
                                                        model_config,
                                                        dtype=torch_dtype,
                                                        device=target_device)
                # HF passthrough encoders return before FastVideo's FSDP
                # wrapping path, so the text stage needs their placement to
                # put token tensors on the same device.
                model._fastvideo_input_device = target_device
                return model.eval()

            with target_device:
                model = model_cls(model_config)

            weights_to_load = {name for name, _ in model.named_parameters()}
            if use_text_encoder_override and fastvideo_args.override_text_encoder_safetensors is not None:
                if os.path.isdir(checkpoint_path):
                    weights = self._get_all_weights(model, checkpoint_path, to_cpu=bool(cpu_offload))
                else:
                    if self.counter_before_loading_weights == 0.0:
                        self.counter_before_loading_weights = time.perf_counter()
                    weights = safetensors_weights_iterator([checkpoint_path], to_cpu=use_cpu_offload)
            else:
                weights = self._get_all_weights(model, model_path, to_cpu=cpu_offload)
            loaded_weights: set[str] = model.load_weights(weights)

            self.counter_after_loading_weights = time.perf_counter()
            logger.info("Loading weights took %.2f seconds",
                        self.counter_after_loading_weights - self.counter_before_loading_weights)

            # Strict check for unquantized models and for serialized checkpoint
            # schemes, which track every loaded tensor. It runs before the
            # post-load hooks so a missing tensor is reported by name here
            # instead of as one anonymous "not loaded" failure inside a hook.
            weights_not_loaded = weights_to_load - loaded_weights
            if weights_not_loaded and (model_config.quant_config is None or checkpoint_quant_config is not None):
                raise ValueError(f"Following weights were not initialized from checkpoint: {weights_not_loaded}")

            if checkpoint_quant_config is not None:
                processed_linears = _process_quantized_text_encoder_weights(model, runtime_device)
                logger.info("Validated %d serialized %s text-encoder linears", processed_linears,
                            checkpoint_quant_config.get_name())

            model = model.to(target_device)

            prepare_layerwise = getattr(model, "prepare_layerwise_offload", None)
            if envs.FASTVIDEO_H3_ENCODER_LAYERWISE.get() and callable(prepare_layerwise):
                if target_device.type != "cpu":
                    raise ValueError("Layerwise H3 encoder requires text_encoder_cpu_offload=True")
                prepare_layerwise(runtime_device)
                use_cpu_offload = False
                logger.info("Enabled text-only layerwise H3 encoder with CPU token embeddings")

            if use_cpu_offload and checkpoint_quant_config is not None:
                logger.info(
                    "Skipping FSDP CPU offload for serialized %s text encoder; "
                    "packed uint8 weights are not FSDP-shardable", checkpoint_quant_config.get_name())
            elif use_cpu_offload:
                from fastvideo.platforms import current_platform

                pin_cpu_memory = fastvideo_args.pin_cpu_memory and is_pin_memory_available()
                # Disable FSDP for MPS as it's not compatible
                if current_platform.is_mps():
                    logger.info("Disabling FSDP sharding for MPS platform as it's not compatible")
                else:
                    mesh = init_device_mesh(
                        "npu" if current_platform.is_npu() else "cuda",
                        mesh_shape=(1, dist.get_world_size()),
                        mesh_dim_names=("offload", "replicate"),
                    )
                    shard_model(
                        model,
                        cpu_offload=True,
                        reshard_after_forward=True,
                        mesh=mesh["offload"],
                        fsdp_shard_conditions=model._fsdp_shard_conditions,
                        pin_cpu_memory=pin_cpu_memory,
                    )
        return model.eval()


class ImageEncoderLoader(TextEncoderLoader):

    def load(self, model_path: str, fastvideo_args: FastVideoArgs):
        """Load the image encoders based on the model path, and inference args."""
        with open(os.path.join(model_path, "config.json")) as f:
            model_config = json.load(f)
        _strip_keys(model_config, ("_name_or_path", "transformers_version", "torch_dtype", "model_type"))
        logger.info("HF Model config: %s", model_config)

        index = _component_index(model_path, "image_encoder_")
        pipeline_config = fastvideo_args.pipeline_config
        encoder_configs = getattr(pipeline_config, "image_encoder_configs", None)
        encoder_precisions = getattr(pipeline_config, "image_encoder_precisions", None)
        if encoder_configs is None:
            if index != 0:
                raise IndexError(f"image encoder index {index} requires pipeline_config.image_encoder_configs")
            encoder_config = pipeline_config.image_encoder_config
            encoder_precision = pipeline_config.image_encoder_precision
        else:
            if not 0 <= index < len(encoder_configs):
                raise IndexError(f"image encoder index {index} out of range for image_encoder_configs "
                                 f"(len={len(encoder_configs)})")
            encoder_config = encoder_configs[index]
            if encoder_precisions is None or index >= len(encoder_precisions):
                raise IndexError(f"image encoder index {index} has no matching precision")
            encoder_precision = encoder_precisions[index]
        encoder_config.update_model_arch(model_config)
        record_resolved_attention_backend(encoder_config)

        cpu_offload = fastvideo_args.image_encoder_cpu_offload
        # TODO(will): add support for other dtypes
        return self.load_model(
            model_path,
            encoder_config,
            _offload_device() if cpu_offload else get_local_torch_device(),
            fastvideo_args,
            encoder_precision,
            cpu_offload=cpu_offload,
            offload_flag="image_encoder_cpu_offload",
        )


class ProcessorLoader(ComponentLoader):
    """Loader for HF processors that pair with vision-language encoders."""

    def load(self, model_path: str, fastvideo_args: FastVideoArgs):
        from transformers import AutoProcessor

        logger.info("Loading processor from %s", model_path)
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=fastvideo_args.trust_remote_code)
        logger.info("Loaded processor: %s", processor.__class__.__name__)
        return processor


class AudioEncoderLoader(ComponentLoader):
    """Loader for the wav2vec2 speech encoder used by audio-driven pipelines.

    Loaded straight from transformers rather than reimplemented: it is small
    (~300M), runs once per generation rather than once per denoising step, and
    is not tensor-parallel sensitive, so a native port would add risk and no
    throughput.
    """

    def load(self, model_path: str, fastvideo_args: FastVideoArgs):
        from transformers import Wav2Vec2Model

        logger.info("Loading audio encoder from %s", model_path)
        encoder = Wav2Vec2Model.from_pretrained(
            model_path, torch_dtype=PRECISION_TO_TYPE[fastvideo_args.pipeline_config.audio_encoder_precision])
        encoder = encoder.eval().to(get_local_torch_device())
        encoder.requires_grad_(False)
        logger.info("Loaded audio encoder: %s", encoder.__class__.__name__)
        return encoder


class AudioProcessorLoader(ComponentLoader):
    """Loader for the wav2vec2 feature extractor.

    Deliberately not ``AutoProcessor``: the bundled wav2vec2-large-xlsr-53-english
    ships an ``alphabet.json`` and a ``language_model/`` folder, so AutoProcessor
    resolves ``Wav2Vec2ProcessorWithLM`` and then requires pyctcdecode + kenlm --
    neither of which we depend on, and neither of which we need. Only the feature
    extractor's ``input_values`` is ever used.
    """

    def load(self, model_path: str, fastvideo_args: FastVideoArgs):
        from transformers import Wav2Vec2FeatureExtractor

        logger.info("Loading audio feature extractor from %s", model_path)
        extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_path)
        logger.info("Loaded audio feature extractor: %s", extractor.__class__.__name__)
        return extractor


class ImageProcessorLoader(ComponentLoader):
    """Loader for image processor."""

    def load(self, model_path: str, fastvideo_args: FastVideoArgs):
        logger.info("Loading image processor from %s", model_path)
        image_processor = AutoImageProcessor.from_pretrained(model_path)
        logger.info("Loaded image processor: %s", image_processor.__class__.__name__)
        return image_processor


class TokenizerLoader(ComponentLoader):
    """Loader for tokenizers."""

    @staticmethod
    def _load_processor(source: str, log_source: str, **kwargs):
        processor = AutoProcessor.from_pretrained(source, **kwargs)
        logger.info("Loaded tokenizer/processor from %s: %s", log_source, processor.__class__.__name__)
        return processor

    def load(self, model_path: str, fastvideo_args: FastVideoArgs):
        """Load the tokenizer based on the model path, and inference args."""
        logger.info("Loading tokenizer from %s", model_path)
        resolved_model_path = model_path

        # LTX2 checkpoints may not ship a top-level tokenizer/ directory.
        # In that case, tokenizer assets live under text_encoder/gemma/.
        if not os.path.isdir(resolved_model_path):
            ltx2_gemma_path = os.path.normpath(os.path.join(resolved_model_path, "..", "text_encoder", "gemma"))
            if os.path.isdir(ltx2_gemma_path):
                logger.info("Tokenizer directory %s missing; falling back to %s", resolved_model_path, ltx2_gemma_path)
                resolved_model_path = ltx2_gemma_path

        # Cosmos2.5 stores an AutoProcessor config in `tokenizer/config.json` (not a tokenizer
        # config). Use its `_name_or_path` (e.g. Qwen/Qwen2.5-VL-7B-Instruct) as the source.
        tokenizer_cfg_path = os.path.join(resolved_model_path, "config.json")
        if os.path.exists(tokenizer_cfg_path):
            try:
                with open(tokenizer_cfg_path) as f:
                    tokenizer_cfg = json.load(f)
                if isinstance(tokenizer_cfg, dict) and (tokenizer_cfg.get("_class_name") == "AutoProcessor"
                                                        or "processor_type" in tokenizer_cfg):
                    src = tokenizer_cfg.get("_name_or_path", "")
                    if isinstance(src, str) and src.strip():
                        return self._load_processor(src.strip(), src, trust_remote_code=True)
            except Exception:
                # If parsing or loading fails, fall through to AutoTokenizer below.
                pass

        # Only Flux2 full's Mistral3 (require_processor=True) must load via
        # AutoProcessor. Gate the processor_config.json shortcut on that flag so
        # existing encoders (e.g. HunyuanVideo 1.5 / Qwen2.5-VL) stay on the
        # historical AutoTokenizer path below even if their tokenizer dir happens
        # to ship a processor_config.json.
        encoder_configs = getattr(fastvideo_args.pipeline_config, "text_encoder_configs", None)
        try:
            require_processor = any(
                getattr(getattr(cfg, "arch_config", None), "require_processor", False) for cfg in encoder_configs)
        except Exception:
            require_processor = False

        is_local = os.path.isdir(resolved_model_path)

        def load_local_processor():
            return self._load_processor(resolved_model_path,
                                        resolved_model_path,
                                        local_files_only=is_local,
                                        trust_remote_code=fastvideo_args.trust_remote_code)

        if require_processor and os.path.exists(os.path.join(resolved_model_path, "processor_config.json")):
            return load_local_processor()

        try:
            # TODO(will): pass these tokenizer kwargs from inference args? Maybe other method of config?
            tokenizer = AutoTokenizer.from_pretrained(resolved_model_path, local_files_only=is_local)
        except (OSError, ValueError):
            return load_local_processor()
        try:
            padding_side = getattr(encoder_configs[0].arch_config, "padding_side", None)
        except Exception:
            padding_side = None
        if padding_side:
            tokenizer.padding_side = padding_side
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        logger.info("Loaded tokenizer: %s", tokenizer.__class__.__name__)
        return tokenizer


class VAELoader(ComponentLoader):
    """Loader for VAE."""

    @staticmethod
    def _find_gen3c_tokenizer_checkpoint(model_path: str) -> str | None:
        """Locate tokenizer-backed VAE checkpoint used by GEN3C integration."""
        for candidate in (os.path.join(model_path, "tokenizer.pth"),
                          os.path.join(os.path.dirname(model_path), "tokenizer", "tokenizer.pth")):
            if os.path.exists(candidate):
                return candidate
        return None

    @staticmethod
    def _find_gen3c_jit_tokenizer_dir(model_path: str) -> str | None:
        """Locate official tokenizer JIT assets (encoder/decoder/mean_std)."""
        for directory in (model_path, os.path.join(os.path.dirname(model_path), "tokenizer")):
            if all(os.path.exists(os.path.join(directory, name))
                   for name in ("encoder.jit", "decoder.jit", "mean_std.pt")):
                return directory
        return None

    @staticmethod
    def _h3_nvfp4_decoder_path(class_name: str | None, fastvideo_args: FastVideoArgs) -> str | None:
        """The NVFP4 decoder to swap in: the serve-config field, else ``FASTVIDEO_H3_VAE_NVFP4_DECODER``."""
        if class_name != "AutoencoderKLMiniMaxH3":
            return None
        return getattr(fastvideo_args, "h3_vae_nvfp4_decoder", None) or envs.FASTVIDEO_H3_VAE_NVFP4_DECODER.get()

    @staticmethod
    def _apply_h3_nvfp4_decoder(vae: nn.Module, path: str, target_device: torch.device) -> None:
        """Swap in an exported NVFP4 MiniMax-H3 decoder (``h3_vae_nvfp4_decoder``)."""
        from fastvideo.models.vaes.minimax_h3_nvfp4_decoder import (
            apply_nvfp4_decoder_checkpoint,
            freeze_nvfp4_linears,
            load_nvfp4_decoder_checkpoint,
        )

        if not os.path.isfile(path):
            raise FileNotFoundError(f"NVFP4 H3 decoder {path} does not exist")
        loaded_blocks = len(vae.decoder.transformer_blocks)
        # The swap runs where the VAE was built (the CPU, see ``_h3_nvfp4_decoder_path``); a pre-packed
        # file never allocates the quantized linears' full-precision weights, a bf16 file packs on the GPU.
        device = next(vae.parameters()).device
        checkpoint = load_nvfp4_decoder_checkpoint(path, device)
        student_layers = int(checkpoint["metadata"].get("student_layers", loaded_blocks))
        if student_layers > loaded_blocks:
            # A complete decoder export can also replace a shallower light VAE.
            # Build its topology from the host geometry; strict loading below
            # requires every exported weight and rejects incompatible widths.
            from fastvideo.models.vaes.minimax_h3_video import MiniMaxH3VideoViTDecoder3d

            arch = vae.config
            decoder_kwargs = {
                name: getattr(arch, "decoder_" + name)
                for name in ("num_attention_heads", "attention_head_dim", "num_register_tokens", "ffn_mult",
                             "rope_theta", "rope_dim_ratio", "norm_eps")
            }
            with torch.device(device):
                vae.decoder = MiniMaxH3VideoViTDecoder3d(in_channels=arch.latent_channels,
                                                         out_channels=arch.out_channels,
                                                         patch_size=vae.spatial_compression_ratio,
                                                         patch_size_t=vae.temporal_compression_ratio,
                                                         num_layers=student_layers,
                                                         **decoder_kwargs).eval()
        metadata = apply_nvfp4_decoder_checkpoint(vae, checkpoint, freeze=False)
        vae.to(target_device)
        if target_device.type == "cuda":
            # Frozen layers hold only packed FP4 weights; packing needs the CUDA FP4 kernels.
            freeze_nvfp4_linears(vae.decoder)
        logger.info("MiniMax-H3 VAE decoder: NVFP4 %s (%d blocks, original %d, act_scale=%s), bf16 decode autocast", path,
                    len(vae.decoder.transformer_blocks), loaded_blocks, metadata.get("act_scale"))

    @staticmethod
    def _quantize_h3_dense_decoder(vae: nn.Module) -> None:
        """Quantize the original full-depth decoder in memory; leave the checkpoint untouched."""
        from fastvideo.models.vaes.minimax_h3_nvfp4_decoder import (
            convert_decoder_to_nvfp4,
            freeze_nvfp4_linears_on_device,
        )

        # Fused-state caching reads input_amax._version. Even an outer inference
        # context must create ordinary version-tracked buffers during conversion.
        with torch.inference_mode(False), torch.no_grad():
            names = convert_decoder_to_nvfp4(vae.decoder, compute_dtype=torch.bfloat16, act_scale="unit")
            freeze_nvfp4_linears_on_device(vae.decoder)
        vae.requires_grad_(False)
        vae.decode_autocast_dtype = torch.bfloat16
        logger.info("MiniMax-H3 VAE decoder: runtime NVFP4 quantization of %d original block linears "
                    "(%d blocks, unit activation scale), bf16 decode autocast", len(names),
                    len(vae.decoder.transformer_blocks))

    def _load_gen3c(self, model_path: str, class_name: str, target_device: torch.device,
                    pipeline_config) -> nn.Module | None:
        """Load the tokenizer-backed GEN3C VAE, or ``None`` when no tokenizer checkpoint is present."""
        from fastvideo.models.vaes.gen3c_tokenizer_vae import AutoencoderKLGen3CTokenizer

        dtype = PRECISION_TO_TYPE[pipeline_config.vae_precision]
        num_frames = int(getattr(pipeline_config, "num_frames", 121))
        state_t = int(getattr(pipeline_config, "state_t", 16))
        target_temporal = max(1, (num_frames - 1) // (state_t - 1)) if state_t > 1 and num_frames > 1 else 8
        vae_kwargs = {
            "device": target_device,
            "dtype": dtype,
            "target_temporal_compression": target_temporal,
            "pixel_chunk_duration": num_frames,
        }

        jit_dir = self._find_gen3c_jit_tokenizer_dir(model_path)
        if jit_dir is not None:
            vae = AutoencoderKLGen3CTokenizer.from_jit_tokenizer(jit_dir, **vae_kwargs)
            logger.info("Loaded GEN3C tokenizer VAE from JIT assets in %s (target temporal compression=%d)", jit_dir,
                        target_temporal)
            return vae.eval()
        tokenizer_ckpt = self._find_gen3c_tokenizer_checkpoint(model_path)
        if tokenizer_ckpt is not None:
            vae = AutoencoderKLGen3CTokenizer.from_tokenizer_checkpoint(tokenizer_ckpt, **vae_kwargs)
            logger.info("Loaded GEN3C tokenizer VAE from %s (target temporal compression=%d)", tokenizer_ckpt,
                        target_temporal)
            return vae.eval()
        logger.warning("GEN3C tokenizer VAE checkpoint not found near %s; falling back to configured class %s.",
                       model_path, class_name)
        return None

    def load(self, model_path: str, fastvideo_args: FastVideoArgs):
        """Load the VAE based on the model path, and inference args."""
        config = get_diffusers_config(model=model_path)
        class_name = _pop_class_name(config, fastvideo_args, "vae")
        config.pop("_name_or_path", None)
        assert class_name is not None, _MISSING_CLASS_MSG
        fastvideo_args.model_paths["vae"] = model_path
        is_h3 = class_name == "AutoencoderKLMiniMaxH3"
        nvfp4_decoder = self._h3_nvfp4_decoder_path(class_name, fastvideo_args)
        quantize_dense = is_h3 and getattr(fastvideo_args, "h3_vae_nvfp4_quantize_dense", False)
        if quantize_dense and nvfp4_decoder:
            raise ValueError("h3_vae_nvfp4_quantize_dense and an exported NVFP4 decoder are mutually exclusive")

        target_device = _offload_device() if fastvideo_args.vae_cpu_offload else get_local_torch_device()
        pipeline_config = fastvideo_args.pipeline_config
        precision = pipeline_config.vae_precision
        # LTX-2 uses CausalVideoAutoencoder with nested "vae" config
        is_ltx2 = class_name == "CausalVideoAutoencoder" and "vae" in config

        with set_default_torch_dtype(PRECISION_TO_TYPE[precision] if precision else torch.bfloat16):
            pipeline_name = pipeline_config.__class__.__name__

            # GEN3C: prefer tokenizer-backed VAE checkpoint when available.
            # This aligns latent conditioning with the GEN3C temporal contract.
            if pipeline_name.startswith("Gen3C") and class_name in ("AutoencoderKLWan", "AutoencoderKLGen3CTokenizer"):
                vae = self._load_gen3c(model_path, class_name, target_device, pipeline_config)
                if vae is not None:
                    return vae

            # Cosmos2.5 uses a Wan2.1 VAE stored as `tokenizer.safetensors` under the VAE folder.
            if class_name == "AutoencoderKLWan" and pipeline_name == "Cosmos25Config":
                from fastvideo.models.vaes.cosmos25wanvae import Cosmos25WanVAE

                vae = Cosmos25WanVAE(device=target_device, dtype=PRECISION_TO_TYPE[precision])
                weight_path = os.path.join(model_path, "tokenizer.safetensors")
                if not os.path.exists(weight_path):
                    raise FileNotFoundError(f"Missing Cosmos2.5 VAE weights: {weight_path}")
                vae.load_state_dict(safetensors_load_file(weight_path), strict=False)
                return vae.eval()

            if class_name == "LingBotWorld2WanVAE":
                dtype = PRECISION_TO_TYPE[precision]
                vae_config = pipeline_config.vae_config
                vae_config.update_model_arch(config)
                vae_cls, _ = ModelRegistry.resolve_model_cls(class_name)
                weight_path = os.path.join(model_path, "Wan2.1_VAE.pth")
                if not os.path.exists(weight_path):
                    raise FileNotFoundError(f"Missing LingBot World 2 VAE weights: {weight_path}")
                return vae_cls(vae_config, checkpoint_path=weight_path, dtype=dtype).to(target_device).eval()

            if is_ltx2:
                vae_cls, _ = ModelRegistry.resolve_model_cls(class_name)
                vae = vae_cls(config).to(target_device)
                if hasattr(vae, "set_tiling_config"):
                    vae_config = pipeline_config.vae_config
                    vae.set_tiling_config(
                        spatial_tile_size_in_pixels=getattr(vae_config, "ltx2_spatial_tile_size_in_pixels", 512),
                        spatial_tile_overlap_in_pixels=getattr(vae_config, "ltx2_spatial_tile_overlap_in_pixels", 64),
                        temporal_tile_size_in_frames=getattr(vae_config, "ltx2_temporal_tile_size_in_frames", 64),
                        temporal_tile_overlap_in_frames=getattr(vae_config, "ltx2_temporal_tile_overlap_in_frames", 24),
                    )
            else:
                vae_config = pipeline_config.vae_config
                vae_config.update_model_arch(config)
                vae_cls, _ = ModelRegistry.resolve_model_cls(class_name)
                vae = vae_cls(vae_config)
                # An NVFP4 H3 decoder is swapped in on the CPU first, so the dense decoder it replaces
                # never reaches the GPU; the VAE moves to the target device after the swap.
                if not nvfp4_decoder:
                    vae = vae.to(target_device)

        safetensors_list = _safetensors_in(model_path)
        int8_convrot_path = None
        if is_h3:
            from fastvideo.models.vaes.minimax_h3_int8_convrot import (
                dense_vae_safetensors,
                int8_convrot_overlay_to_apply,
                overlay_minimax_h3_int8_convrot_decoder,
            )
            int8_convrot_path = int8_convrot_overlay_to_apply(model_path)
            if int8_convrot_path is not None and (quantize_dense or nvfp4_decoder):
                logger.info("Skipping MiniMax-H3 INT8 ConvRot VAE overlay %s: the NVFP4 decoder replaces the "
                            "decoder execution", int8_convrot_path)
                int8_convrot_path = None
            safetensors_list = dense_vae_safetensors(safetensors_list)
        loaded = _merge_safetensors(safetensors_list, required_in=model_path)

        # LTX-2 CausalVideoAutoencoder needs per_channel_statistics remapping
        if is_ltx2:
            for key, tensor in list(loaded.items()):
                for prefix in ("per_channel_statistics.", "vae.per_channel_statistics."):
                    if key.startswith(prefix):
                        for module in ("encoder", "decoder"):
                            loaded.setdefault(f"{module}.per_channel_statistics.{key[len(prefix):]}", tensor)
                        break

        vae.load_state_dict(loaded, strict=class_name in _STRICT_VAE_CLASSES)
        del loaded
        if int8_convrot_path is not None:
            overlay_minimax_h3_int8_convrot_decoder(vae, int8_convrot_path)
        if nvfp4_decoder:
            self._apply_h3_nvfp4_decoder(vae, nvfp4_decoder, target_device)
        elif quantize_dense:
            self._quantize_h3_dense_decoder(vae)
        if (class_name == "AutoencoderKLWan" and getattr(vae.config, "use_light_vae", False)
                and target_device.type == "cuda" and hasattr(vae, "optimize_memory_format")):
            vae.optimize_memory_format()

        return vae.eval()


def _load_fp32_normalized(model_cls, config: dict, model_path: str, target_device: torch.device, precision: str,
                          bundled_mmaudio: bool = False) -> nn.Module:
    """Build an MMAudio VAE or BigVGAN vocoder on the CPU in fp32, normalize its weights, then cast it.

    MMAudio normalizes its magnitude-preserving convolution weights in fp32 and only then casts the whole feature
    utility module to bf16; canonical BigVGAN likewise removes parametrized weight norm in fp32. Constructing/loading
    directly in bf16 quantizes the unnormalized checkpoint first and changes the decoded mel trajectory.
    """
    with set_default_torch_dtype(torch.float32):
        model = model_cls(config).to(torch.device("cpu"))
    loaded = _merge_safetensors(_safetensors_in(model_path))
    if bundled_mmaudio:
        loaded = {k: v for k, v in loaded.items() if not k.startswith("vocoder.")}
    model.load_state_dict(loaded, strict=True)
    if bundled_mmaudio:
        # Diffusers removes MPConv normalization before saving this export.
        model.vae._weights_normalized = True
    else:
        model.remove_weight_norm()
    return model.to(device=target_device, dtype=PRECISION_TO_TYPE[precision]).eval()


class AudioDecoderLoader(ComponentLoader):
    """Loader for full audio VAEs and legacy decode-only audio components."""

    def load(self, model_path: str, fastvideo_args: FastVideoArgs):
        config = get_diffusers_config(model=model_path)
        class_name = (config.pop("_class_name", None) or _index_class_name(fastvideo_args, "audio_vae")
                      or "LTX2AudioDecoder")
        # The K6 Diffusers MMAudioVAE's config.json still nests a `vocoder_config` (checked here, not
        # used for construction -- Kandinsky6AudioVAE itself has no vocoder submodule; the pipeline
        # loads a separate `vocoder` component instead, see Kandinsky6AudioDecodingStage). The
        # checkpoint's audio_vae/*.safetensors correspondingly still bundles a redundant `vocoder.*`
        # copy of those weights for backward compatibility with pre-split code; filtered out on load.
        bundled_mmaudio = class_name == "MMAudioVAE" and "vocoder_config" in config
        if bundled_mmaudio:
            class_name = "Kandinsky6AudioVAE"
            config["need_vae_encoder"] = True
        model_cls, _ = ModelRegistry.resolve_model_cls(class_name)
        target_device = get_local_torch_device()
        pipeline_config = fastvideo_args.pipeline_config

        if class_name == "AutoencoderKLMiniMaxH3Audio":
            configured_audio_vae = getattr(pipeline_config, "audio_vae_config", None)
            if configured_audio_vae is None:
                raise ValueError("MiniMax H3 requires audio_vae_config.")
            config.pop("_name_or_path", None)
            audio_vae_config = deepcopy(configured_audio_vae)
            audio_vae_config.update_model_arch(config)
            if getattr(fastvideo_args, "vae_cpu_offload", False):
                target_device = _offload_device()
            with set_default_torch_dtype(torch.float32):
                audio_vae = model_cls(audio_vae_config).to(device=target_device, dtype=torch.float32)
            audio_vae.load_state_dict(_merge_safetensors(_safetensors_in(model_path), required_in=model_path),
                                      strict=True)
            return audio_vae.eval()

        # A preprocessing component may carry the MMAudio encoder in addition
        # to the inference decoder. Feature extraction is defined in fp32 by
        # the published recipe; do not quantize it to decoder inference dtype.
        if config.get("need_encoder", False):
            precision = getattr(pipeline_config, "audio_encoder_precision", "fp32")
        else:
            precision = getattr(pipeline_config, "audio_decoder_precision", "bf16")
        # Kandinsky6AudioVAE wraps MMAudioVAE internally (self.vae), so the same precision constraint applies to it.
        if class_name in ("MMAudioVAE", "Kandinsky6AudioVAE"):
            return _load_fp32_normalized(model_cls, config, model_path, target_device, precision, bundled_mmaudio)

        with set_default_torch_dtype(PRECISION_TO_TYPE[precision]):
            audio_decoder = model_cls(config).to(target_device)
        decoder_state = {}
        for name, tensor in _merge_safetensors(_safetensors_in(model_path)).items():
            if name.startswith("decoder."):
                decoder_state[name.replace("decoder.", "")] = tensor
            elif name.startswith("per_channel_statistics."):
                decoder_state[name] = tensor
        getattr(audio_decoder, "model", audio_decoder).load_state_dict(decoder_state, strict=False)
        return audio_decoder.eval()


def _mmaudio_vocoder_to_bigvgan(class_name: str, config: dict) -> tuple[str, dict]:
    """Diffusers' standalone MMAudioVocoder is BigVGAN-v2. Its config.json omits a few hyperparameters
    that Diffusers' fixed-architecture reimplementation hardcodes instead of exposing (resblock type "1",
    snakebeta activation with log-scale, no output bias/tanh); fill them in. A no-op for any other
    class_name.
    """
    if class_name != "MMAudioVocoder":
        return class_name, config
    # The checkpoint's vocoder/*.safetensors is saved with weight_norm already removed (plain
    # `conv_pre.weight`, not `conv_pre.parametrizations.weight.original0/1`). BigVGANV2's constructor
    # applies weight_norm parametrization by default; `weight_norm_removed` strips it during construction
    # (before VocoderLoader's load_state_dict(strict=True)) so the fresh module's keys match what's on disk.
    defaults = {
        "resblock": "1",
        "activation": "snakebeta",
        "snake_logscale": True,
        "use_bias_at_final": False,
        "use_tanh_at_final": False,
        "weight_norm_removed": True,
    }
    return "BigVGANV2", {**defaults, **config}


class VocoderLoader(ComponentLoader):
    """Loader for native vocoders."""

    def load(self, model_path: str, fastvideo_args: FastVideoArgs):
        config = get_diffusers_config(model=model_path)
        class_name = config.pop("_class_name", None) or "LTX2Vocoder"
        class_name, config = _mmaudio_vocoder_to_bigvgan(class_name, config)
        model_cls, _ = ModelRegistry.resolve_model_cls(class_name)
        target_device = get_local_torch_device()
        precision = getattr(fastvideo_args.pipeline_config, "vocoder_precision", "bf16")
        if class_name == "BigVGANV2":
            return _load_fp32_normalized(model_cls, config, model_path, target_device, precision)

        with set_default_torch_dtype(PRECISION_TO_TYPE[precision]):
            vocoder = model_cls(config).to(target_device)
        loaded = _merge_safetensors(_safetensors_in(model_path))
        getattr(vocoder, "model", vocoder).load_state_dict(loaded, strict=False)
        return vocoder.eval()


def _collect_safetensors_keys(safetensors_list: list) -> set:
    """Collect all weight keys from safetensors files."""
    all_keys: set[str] = set()
    for path in safetensors_list:
        try:
            with safe_open(path, framework="pt") as f:
                all_keys.update(f.keys())
        except Exception as e:
            logger.warning("Could not read keys from %s: %s", path, e)
    return all_keys


class TransformerLoader(ComponentLoader):
    """Loader for transformer."""

    def load(self, model_path: str, fastvideo_args: FastVideoArgs):
        """Load the transformer based on the model path, and inference args."""
        config = get_diffusers_config(model=model_path)
        hf_config = deepcopy(config)
        cls_name = _pop_class_name(config, fastvideo_args, "transformer")
        config.pop("_name_or_path", None)
        if cls_name is None:
            raise ValueError(_MISSING_CLASS_MSG)

        logger.info("transformer cls_name: %s", cls_name)
        if fastvideo_args.override_transformer_cls_name is not None:
            cls_name = fastvideo_args.override_transformer_cls_name
            logger.info("Overriding transformer cls_name to %s", cls_name)

        fastvideo_args.model_paths["transformer"] = model_path
        pipeline_config = fastvideo_args.pipeline_config

        # Config from Diffusers supersedes fastvideo's model config
        dit_config = deepcopy(pipeline_config.dit_config)
        dit_config.update_model_arch(config)
        if getattr(fastvideo_args, "h3_vsa_fp4", None):
            from fastvideo.configs.models.dits.minimax_h3 import MiniMaxH3Config
            if not isinstance(dit_config, MiniMaxH3Config):
                raise ValueError("h3_vsa_fp4 is only supported by MiniMax-H3")
            dit_config.vsa_fp4 = dict(fastvideo_args.h3_vsa_fp4)
        token_reduction = getattr(fastvideo_args, "h3_token_reduction", None)
        if token_reduction and token_reduction.get("enabled"):
            from fastvideo.configs.models.dits.minimax_h3 import MiniMaxH3Config
            from fastvideo.configs.pipelines.minimax_h3_token_reduction import MiniMaxH3TokenReductionSchedule
            if not isinstance(dit_config, MiniMaxH3Config):
                raise ValueError("h3_token_reduction is only supported by MiniMax-H3")
            # The checkpoint's own config fixes the DiT depth; reject intervals past it before any weight loads.
            MiniMaxH3TokenReductionSchedule.from_options(token_reduction, num_blocks=dit_config.arch_config.num_layers)

        # Generator-only QAT for DMD distillation: the teacher (real_score) and
        # critic (fake_score) transformers load with this flag set and must stay
        # full precision. Drop the nvfp4_qat quant from their copied config, and
        # build their attention under a scope that ignores any process-wide
        # ATTN_QAT_TRAIN request so it falls back to dense. The generator loads
        # without the flag and keeps both. The scope is exception-safe and
        # needs no env mutation or selector cache flush (the request is part
        # of the resolution cache key).
        qat_generator_only = hasattr(fastvideo_args, "_loading_teacher_critic_model")
        attention_context: Any = nullcontext()
        if qat_generator_only:
            dit_config.quant_config = None
            attention_context = _component_attention_backend_scope(None, component="transformer")

        model_cls, _ = ModelRegistry.resolve_model_cls(cls_name)
        safetensors_list = _safetensors_in(model_path)
        if not safetensors_list:
            raise ValueError(f"No safetensors files found in {model_path}")
        from fastvideo.layers.quantization.nvfp4_config import dense_transformer_safetensors
        safetensors_list = dense_transformer_safetensors(safetensors_list)

        # arch_config can infer architecture from weight keys (e.g. Flux2 layer counts)
        update_fn = getattr(dit_config.arch_config, "update_from_weight_keys", None)
        if callable(update_fn):
            update_fn(_collect_safetensors_keys(safetensors_list))

        # Check if we should use custom initialization weights
        custom_weights_path = getattr(fastvideo_args, "init_weights_from_safetensors", None)
        if custom_weights_path and os.path.exists(custom_weights_path) and not qat_generator_only:
            if "transformer_2" in model_path:
                custom_weights_path = getattr(fastvideo_args, "init_weights_from_safetensors_2", None)
            assert custom_weights_path is not None, "Custom initialization weights must be provided"
            if os.path.isdir(custom_weights_path):
                safetensors_list = _safetensors_in(custom_weights_path)
            else:
                assert custom_weights_path.endswith(".safetensors"), (
                    "Custom initialization weights must be a safetensors file")
                safetensors_list = [custom_weights_path]
        logger.info("Loading model from %s safetensors files: %s", len(safetensors_list), safetensors_list)

        default_dtype = PRECISION_TO_TYPE[pipeline_config.dit_precision]
        logger.info("Loading model from %s, default_dtype: %s", cls_name, default_dtype)
        assert fastvideo_args.hsdp_shard_dim is not None
        # Cosmos2.5 checkpoints can include extra entries not present in the
        # instantiated model (e.g. pos_embedder ranges / *_extra_state). Load
        # non-strictly for Cosmos2.5 only; keep upstream strict behavior for others.
        strict_load = not (cls_name.startswith("Cosmos25") or getattr(pipeline_config, "prefix", "") == "Cosmos25")
        # MiniMax-H3 encoder split: the DiT only exists on the denoise ranks, so
        # FSDP has to shard over them instead of over the world group.
        device_mesh = None
        if (getattr(fastvideo_args, "h3_encoder_split", False)
                and (fastvideo_args.use_fsdp_inference or fastvideo_args.training_mode)):
            from fastvideo.pipelines.basic.minimax_h3.encoder_split import h3_denoise_device_mesh

            device_mesh = h3_denoise_device_mesh(fastvideo_args)
        with attention_context:
            # dit_config is what the model is handed and keeps as `self.config`,
            # so recording here makes the decision readable from the loaded
            # transformer — and records the narrowed one for teacher/critic.
            resolved = record_resolved_attention_backend(dit_config)
            # Every worker records its resolved backend so distributed profile
            # snapshots can prove that all ranks use the requested kernels.
            logger.info("Worker %s transformer attention backend: %s",
                        os.environ.get("RANK", "0"),
                        resolved.name if resolved else "automatic selection",
                        local_main_process_only=False)
            unsharded_inference = fastvideo_args.inference_mode and not fastvideo_args.use_fsdp_inference
            # Layerwise offload keeps every block's weights in pinned host memory, so load them on the CPU and
            # attach the hooks before anything moves to the GPU; loading on the GPU first would need the whole
            # DiT resident once, which is exactly what offload exists to avoid on small cards.
            packed_kandinsky6 = (cls_name == "Kandinsky6Transformer3DModel"
                                 and getattr(dit_config.quant_config, "layer_profile", None) == "kandinsky6")
            layerwise_load = ((cls_name.startswith("MiniMaxH3") or packed_kandinsky6) and unsharded_inference
                              and fastvideo_args.dit_layerwise_offload)
            # The AdaLN host cache also needs the projection weights to stay off the device from the start.
            adaln_table = envs.FASTVIDEO_H3_ADALN_TABLE.get() or None
            adaln_host_cache = (unsharded_inference
                                and (envs.FASTVIDEO_H3_ADALN_CACHE.get() or adaln_table is not None))
            from fastvideo.platforms import current_platform
            adaln_resident_cache = (adaln_host_cache and adaln_table is None
                                    and not fastvideo_args.dit_layerwise_offload
                                    and current_platform.has_unified_memory())
            # Tables skip the projections; unified-memory caches reuse the device allocation.
            layerwise_load = layerwise_load or (adaln_host_cache and adaln_table is None and not adaln_resident_cache)
            model = maybe_load_fsdp_model(
                model_cls=model_cls,
                init_params={
                    "config": dit_config,
                    "hf_config": hf_config
                },
                weight_dir_list=safetensors_list,
                device=torch.device("cpu") if layerwise_load else get_local_torch_device(),
                hsdp_replicate_dim=fastvideo_args.hsdp_replicate_dim,
                hsdp_shard_dim=fastvideo_args.hsdp_shard_dim,
                strict=strict_load,
                cpu_offload=fastvideo_args.dit_cpu_offload,
                pin_cpu_memory=fastvideo_args.pin_cpu_memory,
                fsdp_inference=fastvideo_args.use_fsdp_inference,
                device_mesh=device_mesh,
                # TODO(will): make these configurable
                default_dtype=default_dtype,
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                output_dtype=None,
                training_mode=fastvideo_args.training_mode,
                enable_torch_compile=fastvideo_args.enable_torch_compile,
                torch_compile_kwargs=fastvideo_args.torch_compile_kwargs,
                inference_regional_compile=fastvideo_args.inference_torch_compile,
                inference_vsa_tile_size=fastvideo_args.VSA_tile_size,
                # Only the whole-parameter half of the adapter is applied here, while
                # tensors are still unsharded; LoRAPipeline merges the low-rank half
                # once the module tree exists.
                lora_path=getattr(fastvideo_args, "lora_path", None),
                lora_strength=getattr(fastvideo_args, "lora_strength", 1.0),
                regional_compile=getattr(fastvideo_args, "regional_compile", False),
                # Training adapters must be installed before FSDP establishes the
                # module's sharding topology.
                pre_fsdp_model_transform=getattr(fastvideo_args, "_pre_fsdp_model_transform", None),
                pre_fsdp_transform=getattr(fastvideo_args, "_pre_fsdp_transform", None),
            )

        logger.info("Loaded model with %.2fB parameters", sum(p.numel() for p in model.parameters()) / 1e9)

        first_name, first_parameter = next(model.named_parameters())
        dtype_selector = getattr(model, "_get_parameter_dtype", None)
        expected_dtype = dtype_selector(first_name, default_dtype) if callable(dtype_selector) else default_dtype
        assert first_parameter.dtype == expected_dtype, "Model dtype does not match the configured parameter dtype"

        model = model.eval()

        if adaln_host_cache and hasattr(model, "enable_adaln_host_cache"):
            model.enable_adaln_host_cache(adaln_table, keep_resident=adaln_resident_cache)
            logger.info("AdaLN modulation: %s", "precomputed tables from " + adaln_table if adaln_table
                        else "resident per-timestep cache" if adaln_resident_cache
                        else "projections in pinned host memory behind a per-timestep cache")
        if layerwise_load and not fastvideo_args.dit_layerwise_offload:
            model = model.to(get_local_torch_device())

        if fastvideo_args.inference_mode and fastvideo_args.dit_layerwise_offload:
            # Check if model has nn.ModuleList for layerwise offload compatibility
            if any(isinstance(m, nn.ModuleList) for m in model.children()):
                enable_layerwise_offload(model)
                # Blocks now hold placeholders; the remaining (non-block) weights and buffers belong on the GPU.
                model = model.to(get_local_torch_device())
            else:
                logger.warning(
                    "Layerwise offload requested but model %s does not have "
                    "nn.ModuleList structure. Skipping layerwise offload.", cls_name)
                if layerwise_load:
                    model = model.to(get_local_torch_device())

        # FASTVIDEO_H3_SPLICE_TRANSFORMER=<transformer dir>: a second checkpoint of the same architecture
        # runs denoising steps FASTVIDEO_H3_SPLICE_FROM_STEP (default 4) onward.
        # Only the primary ``transformer`` component splices; the spliced load itself never does.
        splice_path = envs.FASTVIDEO_H3_SPLICE_TRANSFORMER.get()
        if (splice_path and not getattr(self, "_loading_splice", False) and hasattr(model, "attach_step_splice")
                and os.path.basename(os.path.normpath(model_path)) == "transformer"):
            self._loading_splice = True
            try:
                late = self.load(splice_path, fastvideo_args)
            finally:
                self._loading_splice = False
            from_step = envs.FASTVIDEO_H3_SPLICE_FROM_STEP.get()
            model.attach_step_splice(late, from_step)
            logger.info("Step splice: steps >= %d run the transformer from %s", from_step, splice_path)
        return model


class SchedulerLoader(ComponentLoader):
    """Loader for scheduler."""

    def load(self, model_path: str, fastvideo_args: FastVideoArgs):
        """Load the scheduler based on the model path, and inference args."""
        config = get_diffusers_config(model=model_path)
        class_name = _pop_class_name(config, fastvideo_args, "scheduler")
        assert class_name is not None, _MISSING_CLASS_MSG
        scheduler_cls, _ = ModelRegistry.resolve_model_cls(class_name)

        pipeline_config = fastvideo_args.pipeline_config
        if getattr(scheduler_cls, "is_piflow", False):
            overrides = {
                name: value
                for name in ("eps", "final_step_size_scale", "num_policy_substeps")
                if (value := getattr(pipeline_config, "piflow_" + name, None)) is not None
            }
            # Retain the checkpoint shift, not the base K6 pipeline default.
            return scheduler_cls.from_config(config, **overrides)

        scheduler = scheduler_cls(**config)
        if pipeline_config.flow_shift is not None:
            scheduler.set_shift(pipeline_config.flow_shift)
        return scheduler


class ConditionerLoader(ComponentLoader):
    """Loader for multi-conditioner components (e.g. Stable Audio's
    `StableAudioMultiConditioner`, which bundles T5 + NumberConditioners
    and is neither a pure text encoder nor a Diffusers-shaped module).
    """

    def load(self, model_path: str, fastvideo_args: FastVideoArgs):
        config = get_diffusers_config(model=model_path)
        class_name = config.pop("_class_name", None)
        config.pop("_name_or_path", None)
        if class_name is None:
            raise ValueError(f"Conditioner config at {model_path} is missing the "
                             f"`_class_name` attribute required to resolve a model class.")
        model_cls, _ = ModelRegistry.resolve_model_cls(class_name)

        target_device = get_local_torch_device()
        precision = getattr(fastvideo_args.pipeline_config, "precision", "fp16")
        target_dtype = PRECISION_TO_TYPE.get(precision, torch.float16)

        model_args = ()
        if model_cls.__name__ == "StableAudioMultiConditioner":
            # Without this merge the model falls back to its dataclass
            # defaults (e.g. SA-1.0's 3-conditioner spec — wrong for SA-small).
            from fastvideo.configs.models.encoders import StableAudioConditionerConfig

            cond_config = StableAudioConditionerConfig()
            # `update_model_arch` is strict (raises on unknown keys); the
            # converter writes a few non-arch keys (`_class_name`,
            # `_diffusers_version`, `_name_or_path`) that must be filtered
            # out first.
            valid = {f.name for f in dataclasses.fields(cond_config.arch_config)}
            cond_config.update_model_arch({k: v for k, v in config.items() if k in valid})
            model_args = (cond_config, )
        with set_default_torch_dtype(target_dtype):
            model = model_cls(*model_args)

        weights = os.path.join(str(model_path), "diffusion_pytorch_model.safetensors")
        if not os.path.isfile(weights):
            raise FileNotFoundError(f"Conditioner weights not found: {weights}")
        # Non-strict: T5 weights live outside this checkpoint (fetched in
        # the conditioner's `__init__` from the standard HF repo).
        model.load_state_dict(safetensors_load_file(weights), strict=False)
        return model.to(device=target_device, dtype=target_dtype).eval()


class UpsamplerLoader(ComponentLoader):
    """Loader for upsamplers (incl. LTX-2 spatial/temporal upsamplers)."""

    def load(self, model_path: str, fastvideo_args: FastVideoArgs):
        """Load the upsampler based on the model path, and inference args."""
        config_dict = get_diffusers_config(model=model_path)
        # Some bundles (e.g. Kandinsky6 SR's latent_upscaler) declare the class only in model_index.json, whose
        # entries are keyed by the component directory name.
        component_name = os.path.basename(os.path.normpath(str(model_path)))
        class_name = config_dict.pop("_class_name", None) or _index_class_name(fastvideo_args, component_name)
        if class_name is None:
            raise ValueError(_MISSING_CLASS_MSG)

        # The base PipelineConfig declares ``upsampler_config`` as a
        # single ``UpsamplerConfig`` instance, but Hunyuan15 narrows it
        # to a tuple of two configs (one per SR target). We only treat
        # the attribute as a multi-config when it actually is one.
        pipeline_config = fastvideo_args.pipeline_config
        upsampler_config_attr = getattr(pipeline_config, "upsampler_config", None)
        single_config = False
        if isinstance(upsampler_config_attr, list | tuple):
            try:
                upsampler_cfg = deepcopy(upsampler_config_attr[0])
                upsampler_cfg.update_model_config(config_dict)
            except Exception:
                upsampler_cfg = deepcopy(upsampler_config_attr[1])
                upsampler_cfg.update_model_config(config_dict)
        elif class_name == "LTX2LatentUpsampler":
            # LTX-2 pipeline_config does not declare upsampler_config; the
            # `LTX2LatentUpsampler` wrapper takes the raw diffusers config
            # dict directly via LatentUpsamplerConfigurator.
            upsampler_cfg = deepcopy(config_dict)
        elif isinstance(upsampler_config_attr, UpsamplerConfig) and type(upsampler_config_attr) is not UpsamplerConfig:
            # A pipeline that declares one concrete upsampler config: fill it from the component's config.json.
            config_dict.pop("_name_or_path", None)
            upsampler_cfg = deepcopy(upsampler_config_attr)
            upsampler_cfg.update_model_config(config_dict)
            single_config = True
        else:
            raise AttributeError("pipeline_config.upsampler_config is missing; cannot build "
                                 f"upsampler config for class {class_name}")

        model_cls, _ = ModelRegistry.resolve_model_cls(class_name)
        precision = getattr(pipeline_config, "upsampler_precision", "bf16")
        # Build directly in the target precision: large upsamplers (the Kandinsky6 SR bank has 3.7B parameters)
        # would otherwise be materialised and initialised in fp32 first.
        with set_default_torch_dtype(PRECISION_TO_TYPE[precision]) if single_config else nullcontext():
            model = model_cls(upsampler_cfg)
        model = model.to(get_local_torch_device(), dtype=PRECISION_TO_TYPE[precision])

        loaded = _merge_safetensors(_safetensors_in(model_path), required_in=model_path)
        # The LTX-2 latent upsampler wrapper exposes the actual conv
        # stack at ``self.model``; checkpoint state_dicts may be saved
        # without the ``model.`` prefix when the inner module was
        # serialised directly. Strip it when every key has it so both
        # layouts load cleanly.
        if loaded and all(k.startswith("model.") for k in loaded):
            loaded = {k[len("model."):]: v for k, v in loaded.items()}
        getattr(model, "model", model).load_state_dict(loaded, strict=True)

        if single_config:
            model.requires_grad_(False)
        return model.eval()


class GenericComponentLoader(ComponentLoader):
    """Generic loader for components that don't have a specific loader."""

    def __init__(self, library="transformers") -> None:
        super().__init__()
        self.library = library

    def load(self, model_path: str, fastvideo_args: FastVideoArgs):
        """Load a generic component based on the model path, and inference args."""
        logger.warning("Using generic loader for %s with library %s", model_path, self.library)

        if self.library == "transformers":
            from transformers import AutoModel

            model = AutoModel.from_pretrained(
                model_path,
                trust_remote_code=fastvideo_args.trust_remote_code,
                revision=fastvideo_args.revision,
            )
            logger.info("Loaded generic transformers model: %s", model.__class__.__name__)
            return model
        if self.library == "diffusers":
            logger.warning("Generic loading for diffusers components is not fully implemented")
            logger.info("Diffusers Model config: %s", get_diffusers_config(model=model_path))
            # This is a placeholder - in a real implementation, you'd need to handle this properly
            return None
        raise ValueError(f"Unsupported library: {self.library}")


class PipelineComponentLoader:
    """Utility class for loading pipeline components."""

    @staticmethod
    def load_module(
        module_name: str,
        component_model_path: str,
        transformers_or_diffusers: str,
        fastvideo_args: FastVideoArgs,
    ):
        """Load one pipeline module; ``transformers_or_diffusers`` is the library its model index declares."""
        logger.info("Loading %s using %s from %s", module_name, transformers_or_diffusers, component_model_path)
        module_name = module_name.rsplit("/", 1)[-1]
        loader = ComponentLoader.for_module_type(module_name, transformers_or_diffusers)

        # Resolve this component's attention backend ONCE, here, from the
        # explicit request and the environment. A per-role request already
        # resolved upstream (the train stack's moduleloader) wins; otherwise
        # fastvideo_args.attention_backend is the process-wide default, applied
        # per component.
        #
        # The loaders record the decision on their own config rather than this
        # function doing it after the fact, because a loader may narrow it for
        # one component: the DMD teacher/critic transformers build dense inside
        # a nested scope (see `record_resolved_attention_backend`).
        attention_context: Any = nullcontext()
        if _active_component_attention_backend_scope() is None:
            resolved = coerce_attn_backend(getattr(fastvideo_args, "attention_backend", None))
            if resolved is not None:
                attention_context = _component_attention_backend_scope(resolved, component=module_name)

        with attention_context:
            return loader.load(component_model_path, fastvideo_args)
