# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/model_executor/models/registry.py

import ast
import importlib
import os
import pickle
import subprocess
import sys
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Callable, Set
from dataclasses import dataclass, field
from functools import cache, lru_cache
from typing import NoReturn, TypeVar, cast

import cloudpickle
from torch import nn

from fastvideo.logger import init_logger

logger = init_logger(__name__)

# huggingface class name: (component_name, fastvideo module name, fastvideo class name)
_TEXT_TO_VIDEO_DIT_MODELS = {
    "MMAudioTransformer": ("dits", "mmaudio", "MMAudioTransformer"),
    "HunyuanVideoTransformer3DModel": ("dits", "hunyuanvideo", "HunyuanVideoTransformer3DModel"),
    "HunyuanVideo15Transformer3DModel": ("dits", "hunyuanvideo15", "HunyuanVideo15Transformer3DModel"),
    "HYWorldTransformer3DModel": ("dits", "hyworld", "HYWorldTransformer3DModel"),
    "WanTransformer3DModel": ("wan", "transformer", "WanTransformer3DModel"),
    "WanModel_S2V": ("dits", "wan_s2v", "WanS2VTransformer3DModel"),
    "CausalWanTransformer3DModel": ("wan", "causal_transformer", "CausalWanTransformer3DModel"),
    "CosmosTransformer3DModel": ("dits", "cosmos", "CosmosTransformer3DModel"),
    "Cosmos25Transformer3DModel": ("dits", "cosmos2_5", "Cosmos25Transformer3DModel"),
    "LTX2Transformer3DModel": ("dits", "ltx2", "LTX2Transformer3DModel"),
    "SD3Transformer2DModel": ("dits", "sd3", "SD3Transformer2DModel"),
    "LingBotWorldTransformer3DModel": ("dits", "lingbotworld", "LingBotWorldTransformer3DModel"),
    "LingBotWorld2CausalFastTransformer3DModel": ("dits", "lingbotworld2", "LingBotWorld2CausalFastTransformer3DModel"),
    "Gen3CTransformer3DModel": ("dits", "gen3c", "Gen3CTransformer3DModel"),
    "Kandinsky5Transformer3DModel": ("dits", "kandinsky5", "Kandinsky5Transformer3DModel"),
    "Kandinsky6Transformer3DModel": ("dits", "kandinsky6", "Kandinsky6Transformer3DModel"),
    "Flux2Transformer2DModel": ("dits", "flux_2", "Flux2Transformer2DModel"),
    "PAN2Transformer3DModel": ("dits", "pan2", "PAN2Transformer3DModel"),
}

_IMAGE_TO_VIDEO_DIT_MODELS = {
    "WanTransformer3DModel": ("wan", "transformer", "WanTransformer3DModel"),
    "WanModel_S2V": ("dits", "wan_s2v", "WanS2VTransformer3DModel"),
    "CausalWanTransformer3DModel": ("wan", "causal_transformer", "CausalWanTransformer3DModel"),
    "LingBotWorld2CausalFastTransformer3DModel": ("dits", "lingbotworld2", "LingBotWorld2CausalFastTransformer3DModel"),
    # LingBot-World-Fast ships this class name; its tensor layout is identical
    # to the LingBot World 2 causal-fast DiT.
    "CausalLingBotWorldTransformer3DModel": ("dits", "lingbotworld2", "LingBotWorld2CausalFastTransformer3DModel"),
    "MatrixGame2WanModel": ("dits", "matrixgame2", "MatrixGame2WanModel"),
    "CausalMatrixGame2WanModel": ("dits", "matrixgame2", "CausalMatrixGame2WanModel"),
    # Legacy aliases for older HF model_index.json files
    "MatrixGameWanModel": ("dits", "matrixgame2", "MatrixGame2WanModel"),
    "CausalMatrixGameWanModel": ("dits", "matrixgame2", "CausalMatrixGame2WanModel"),
    "MatrixGame3WanModel": ("dits", "matrixgame3", "MatrixGame3WanModel"),
}

_TEXT_TO_IMAGE_DIT_MODELS = {
    "QwenImage21Transformer2DModel": ("dits", "qwen_image21", "QwenImage21Transformer2DModel"),
}

_TEXT_ENCODER_MODELS = {
    "QwenImage21Qwen3VLConditioner": ("encoders", "qwen_image21", "QwenImage21Qwen3VLConditioner"),
    "MMAudioDFNCLIPTextEncoder": ("encoders", "mmaudio_clip", "MMAudioDFNCLIPTextEncoder"),
    "CLIPTextModel": ("encoders", "clip", "CLIPTextModel"),
    "CLIPTextModelWithProjection": ("encoders", "clip", "CLIPTextModelWithProjection"),
    "LlamaModel": ("encoders", "llama", "LlamaModel"),
    "UMT5EncoderModel": ("encoders", "t5", "UMT5EncoderModel"),
    "LingBotWorld2T5EncoderModel": ("encoders", "lingbotworld2_t5", "LingBotWorld2T5EncoderModel"),
    "T5EncoderModel": ("encoders", "t5_hf", "T5EncoderModel"),
    "BertModel": ("encoders", "clip", "CLIPTextModel"),
    "Qwen2_5_VLTextModel": ("encoders", "qwen2_5", "Qwen2_5_VLTextModel"),
    "Reason1TextEncoder": ("encoders", "reason1", "Reason1TextEncoder"),
    "Qwen2_5_VLForConditionalGeneration": ("encoders", "reason1", "Reason1TextEncoder"),
    "LTX2GemmaTextEncoderModel": ("encoders", "gemma", "LTX2GemmaTextEncoderModel"),
    "Qwen3ForCausalLM": ("encoders", "qwen3", "Qwen3ForCausalLM"),
    "Mistral3ForConditionalGeneration": ("encoders", "mistral3", "Mistral3ForConditionalGeneration"),
    "Qwen3_5TextModel": ("encoders", "qwen3_5", "Qwen3_5TextModel"),
}

_IMAGE_ENCODER_MODELS: dict[str, tuple] = {
    "MMAudioDFNCLIPVisionEncoder": ("encoders", "mmaudio_clip", "MMAudioDFNCLIPVisionEncoder"),
    "MMAudioSynchformerVisualEncoder": ("encoders", "mmaudio_synchformer", "MMAudioSynchformerVisualEncoder"),
    "CLIPVisionModelWithProjection": ("encoders", "clip", "CLIPVisionModel"),
    "CLIPVisionModel": ("encoders", "clip", "CLIPVisionModel"),
    "SiglipVisionModel": ("encoders", "siglip", "SiglipVisionModel"),
}

_VAE_MODELS = {
    "AutoencoderKLHunyuanVideo": ("vaes", "hunyuanvae", "AutoencoderKLHunyuanVideo"),
    "AutoencoderKLHYWorld": ("vaes", "hyworldvae", "AutoencoderKLHYWorld"),
    "AutoencoderKLHunyuanVideo15": ("vaes", "hunyuan15vae", "AutoencoderKLHunyuanVideo15"),
    "AutoencoderKLWan": ("wan", "vae", "AutoencoderKLWan"),
    "LingBotWorld2WanVAE": ("vaes", "lingbotworld2_wanvae", "LingBotWorld2WanVAE"),
    "AutoencoderKL": ("vaes", "autoencoder_kl", "AutoencoderKL"),
    "AutoencoderKLQwenImage21": ("vaes", "qwen_image21", "AutoencoderKLQwenImage21"),
    "AutoencoderKLGen3CTokenizer": ("vaes", "gen3c_tokenizer_vae", "AutoencoderKLGen3CTokenizer"),
    "CausalVideoAutoencoder": ("vaes", "ltx2vae", "LTX2CausalVideoAutoencoder"),
    "AutoencoderKLFlux2": ("vaes", "flux2vae", "AutoencoderKLFlux2"),
    # `stable-audio-open-1.0/vae/config.json` ships `_class_name="AutoencoderOobleck"`
    # (Diffusers' name); FastVideo's class is `OobleckVAE`.
    "AutoencoderOobleck": ("vaes", "oobleck", "OobleckVAE"),
}

_AUDIO_MODELS = {
    "MMAudioVAE": ("audio", "mmaudio_vae", "MMAudioVAE"),
    "BigVGANV2": ("audio", "bigvgan", "BigVGANV2"),
    "Kandinsky6AudioVAE": ("audio", "kandinsky6_audio_vae", "Kandinsky6AudioVAE"),
    "LTX2AudioEncoder": ("audio", "ltx2_audio_vae", "LTX2AudioEncoder"),
    "LTX2AudioDecoder": ("audio", "ltx2_audio_vae", "LTX2AudioDecoder"),
    "LTX2Vocoder": ("audio", "ltx2_audio_vae", "LTX2Vocoder"),
}

_SCHEDULERS = {
    "FlowMatchEulerDiscreteScheduler": ("schedulers", "scheduling_flow_match_euler_discrete", "FlowMatchEulerDiscreteScheduler"),
    "UniPCMultistepScheduler": ("schedulers", "scheduling_unipc_multistep", "UniPCMultistepScheduler"),
    "FlowUniPCMultistepScheduler": ("schedulers", "scheduling_flow_unipc_multistep", "FlowUniPCMultistepScheduler"),
    "SelfForcingFlowMatchScheduler": ("schedulers", "scheduling_self_forcing_flow_match", "SelfForcingFlowMatchScheduler"),
    "HeliosDMDScheduler": ("schedulers", "scheduling_helios_dmd", "HeliosDMDScheduler"),
    "Cosmos25DistilledScheduler": ("schedulers", "scheduling_cosmos25_distilled", "Cosmos25DistilledScheduler"),
    "Cosmos25DFDScheduler": ("schedulers", "scheduling_cosmos25_dfd", "Cosmos25DFDScheduler"),
}

_UPSAMPLERS = {
    "SRTo720pUpsampler": ("upsamplers", "hunyuan15", "SRTo720pUpsampler"),
    "SRTo1080pUpsampler": ("upsamplers", "hunyuan15", "SRTo1080pUpsampler"),
    "LTX2LatentUpsampler": ("upsamplers", "ltx2_upsampler", "LTX2LatentUpsampler"),
}

_LEGACY_FAST_VIDEO_MODELS = {
    **_TEXT_TO_VIDEO_DIT_MODELS,
    **_IMAGE_TO_VIDEO_DIT_MODELS,
    **_TEXT_TO_IMAGE_DIT_MODELS,
    **_TEXT_ENCODER_MODELS,
    **_IMAGE_ENCODER_MODELS,
    **_VAE_MODELS,
    **_AUDIO_MODELS,
    **_SCHEDULERS,
    **_UPSAMPLERS,
}

MODELS_PATH = os.path.dirname(__file__)


def _extract_entry_classes(tree: ast.AST) -> list[str]:
    """Class names assigned to ``EntryClass`` in a module that also defines a class."""
    val = None
    has_cls = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            has_cls = True
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "EntryClass" for t in node.targets
        ):
            val = node.value
    if not has_cls or val is None:
        return []
    if isinstance(val, ast.Name):
        return [val.id]
    if isinstance(val, (ast.List, ast.Tuple)):
        return [
            e.value if isinstance(e, ast.Constant) and isinstance(e.value, str) else e.id
            for e in val.elts
            if (isinstance(e, ast.Constant) and isinstance(e.value, str)) or isinstance(e, ast.Name)
        ]
    return []


@cache
def _discover_and_register_models() -> dict[str, tuple[str, str, str]]:
    found: dict[str, tuple[str, str, str]] = {}
    for root, dirs, files in os.walk(MODELS_PATH):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
        rel_dir = os.path.relpath(root, MODELS_PATH)
        comp, *nested = rel_dir.split(os.sep)
        for fname in files:
            if not fname.endswith(".py"):
                continue
            fpath = os.path.join(root, fname)
            try:
                with open(fpath, encoding="utf-8") as fh:
                    names = _extract_entry_classes(ast.parse(fh.read(), filename=fname))
            except Exception as exc:
                logger.warning("Could not parse %s to find models: %s", fpath, exc)
                continue
            if rel_dir == ".":
                continue
            mod_rel = ".".join(nested if fname == "__init__.py" else [*nested, fname[:-3]])
            for name in names:
                if name in found:
                    logger.warning("Duplicate architecture found: %s. Overwriting.", name)
                found[name] = (comp, mod_rel, name)
    return found


_DISCOVERED_MODELS = _discover_and_register_models()
# Discovered models take priority over the hardcoded entries.
_FAST_VIDEO_MODELS = dict(_DISCOVERED_MODELS)
for model_arch, spec in _LEGACY_FAST_VIDEO_MODELS.items():
    _FAST_VIDEO_MODELS.setdefault(model_arch, spec)

_SUBPROCESS_COMMAND = [sys.executable, "-m", "fastvideo.models.dits.registry"]

_T = TypeVar("_T")


@dataclass(frozen=True)
class _ModelInfo:
    architecture: str

    @staticmethod
    def from_model_cls(model: type[nn.Module]) -> "_ModelInfo":
        return _ModelInfo(architecture=model.__name__)


class _BaseRegisteredModel(ABC):

    @abstractmethod
    def inspect_model_cls(self) -> _ModelInfo:
        raise NotImplementedError

    @abstractmethod
    def load_model_cls(self) -> type[nn.Module]:
        raise NotImplementedError


@dataclass(frozen=True)
class _RegisteredModel(_BaseRegisteredModel):
    """Represents a model that has already been imported in the main process."""

    interfaces: _ModelInfo
    model_cls: type[nn.Module]

    @staticmethod
    def from_model_cls(model_cls: type[nn.Module]):
        return _RegisteredModel(interfaces=_ModelInfo.from_model_cls(model_cls), model_cls=model_cls)

    def inspect_model_cls(self) -> _ModelInfo:
        return self.interfaces

    def load_model_cls(self) -> type[nn.Module]:
        return self.model_cls


def _run_in_subprocess(fn: Callable[[], _T]) -> _T:
    # NOTE: We use a temporary directory instead of a temporary file to avoid
    # issues like https://stackoverflow.com/questions/23212435/permission-denied-to-write-to-my-temporary-file
    with tempfile.TemporaryDirectory() as tempdir:
        output_filepath = os.path.join(tempdir, "registry_output.tmp")

        # cannot use `sys.executable __file__` here because the script contains relative imports
        returned = subprocess.run(_SUBPROCESS_COMMAND,
                                  input=cloudpickle.dumps((fn, output_filepath)),
                                  capture_output=True)
        try:
            returned.check_returncode()
        except Exception as e:
            raise RuntimeError(f"Error raised in subprocess:\n{returned.stderr.decode()}") from e

        with open(output_filepath, "rb") as f:
            return cast(_T, pickle.load(f))


@dataclass(frozen=True)
class _LazyRegisteredModel(_BaseRegisteredModel):
    """Represents a model that has not been imported in the main process."""
    module_name: str
    component_name: str
    class_name: str

    # Performed in another process to avoid initializing CUDA
    def inspect_model_cls(self) -> _ModelInfo:
        return _run_in_subprocess(lambda: _ModelInfo.from_model_cls(self.load_model_cls()))

    def load_model_cls(self) -> type[nn.Module]:
        return cast(type[nn.Module], getattr(importlib.import_module(self.module_name), self.class_name))


@lru_cache(maxsize=128)
def _try_load_model_cls(model_arch: str, model: _BaseRegisteredModel) -> type[nn.Module] | None:
    from fastvideo.platforms import current_platform
    current_platform.verify_model_arch(model_arch)
    try:
        return model.load_model_cls()
    except Exception:
        logger.exception("Error in loading model architecture '%s'", model_arch)
        return None


@lru_cache(maxsize=128)
def _try_inspect_model_cls(model_arch: str, model: _BaseRegisteredModel) -> _ModelInfo | None:
    try:
        return model.inspect_model_cls()
    except Exception:
        logger.exception("Error in inspecting model architecture '%s'", model_arch)
        return None


@dataclass
class _ModelRegistry:
    # Keyed by model_arch
    models: dict[str, _BaseRegisteredModel] = field(default_factory=dict)

    def get_supported_archs(self) -> Set[str]:
        return self.models.keys()

    def register_model(self, model_arch: str, model_cls: type[nn.Module] | str) -> None:
        """Register an external model.

        :code:`model_cls` is either a :class:`torch.nn.Module` class or a string in the format
        :code:`<module>:<class>`, which is imported lazily to avoid initializing CUDA on import and the related error
        :code:`RuntimeError: Cannot re-initialize CUDA in forked subprocess`.
        """
        if model_arch in self.models:
            logger.warning(
                "Model architecture %s is already registered, and will be "
                "overwritten by the new model class %s.", model_arch, model_cls)

        if isinstance(model_cls, str):
            split_str = model_cls.split(":")
            if len(split_str) != 2:
                raise ValueError("Expected a string in the format `<module>:<class>`")
            self.models[model_arch] = _LazyRegisteredModel(*split_str)
        else:
            self.models[model_arch] = _RegisteredModel.from_model_cls(model_cls)

    def _raise_for_unsupported(self, architectures: list[str]) -> NoReturn:
        all_supported_archs = self.get_supported_archs()
        if any(arch in all_supported_archs for arch in architectures):
            raise ValueError(f"Model architectures {architectures} failed "
                             "to be inspected. Please check the logs for more details.")

        raise ValueError(f"Model architectures {architectures} are not supported for now. "
                         f"Supported architectures: {all_supported_archs}")

    def _normalize_archs(self, architectures: str | list[str]) -> list[str]:
        if isinstance(architectures, str):
            architectures = [architectures]
        if not architectures:
            logger.warning("No model architectures are specified")
        return [arch if arch in self.models else "TransformersModel" for arch in architectures]

    def _first_match(self, architectures: str | list[str],
                     fn: Callable[[str, _BaseRegisteredModel], _T | None]) -> tuple[_T, str]:
        """Return the first non-``None`` ``fn(arch, model)`` with its architecture, or raise ``ValueError``."""
        architectures = self._normalize_archs(architectures)
        for arch in architectures:
            result = fn(arch, self.models[arch]) if arch in self.models else None
            if result is not None:
                return (result, arch)
        return self._raise_for_unsupported(architectures)

    def inspect_model_cls(self, architectures: str | list[str]) -> tuple[_ModelInfo, str]:
        return self._first_match(architectures, _try_inspect_model_cls)

    def resolve_model_cls(self, architectures: str | list[str]) -> tuple[type[nn.Module], str]:
        return self._first_match(architectures, _try_load_model_cls)


ModelRegistry = _ModelRegistry({
    model_arch:
    _LazyRegisteredModel(
        module_name=(f"fastvideo.models.{component_name}.{mod_relname}"
                     if mod_relname else f"fastvideo.models.{component_name}"),
        component_name=component_name,
        class_name=cls_name,
    )
    for model_arch, (component_name, mod_relname, cls_name) in _FAST_VIDEO_MODELS.items()
})
