# SPDX-License-Identifier: Apache-2.0
from collections import defaultdict
from collections.abc import Callable, Generator, Hashable, Iterable
from contextlib import nullcontext
import math
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from safetensors.torch import load_file
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor

from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs, TrainingArgs
from fastvideo.hooks.hooks import ModuleHookManager
from fastvideo.hooks.layerwise_offload import LayerwiseOffloadHook
from fastvideo.layers.lora.linear import BaseLayerWithLoRA, get_lora_layer, replace_submodule
from fastvideo.logger import init_logger
from fastvideo.models.loader.lora_patch import DenseLoRAPatch, normalize_lora_key
from fastvideo.models.loader.utils import get_param_names_mapping
from fastvideo.pipelines.composed_pipeline_base import ComposedPipelineBase
from fastvideo.pipelines.lazy_module import is_lazy_module
from fastvideo.utils import maybe_download_lora

logger = init_logger(__name__)


def _get_hook_ctx(module: nn.Module | None):
    hook_mgr = ModuleHookManager.get_from(module) if module is not None else None
    offload_hook = hook_mgr.forward_hooks.get(LayerwiseOffloadHook.name()) if hook_mgr is not None else None
    return offload_hook.mutate_params_scope() if offload_hook is not None else nullcontext()  # type: ignore


def _awaits_packing(layer: nn.Module) -> bool:
    """Return whether a deferred NVFP4/MXFP8 linear still holds only its dense weight, never yet packed."""
    from fastvideo.layers.quantization.mxfp8_config import MXFP8QuantizeMethod
    from fastvideo.layers.quantization.nvfp4_config import NVFP4QuantizeMethod

    packed_buffers = ((NVFP4QuantizeMethod, "_nvfp4_weight"), (MXFP8QuantizeMethod, "_mxfp8_weight"))
    for submodule in getattr(layer, "base_layer", layer).modules():
        quant_method = getattr(submodule, "quant_method", None)
        if getattr(submodule, "weight", None) is not None and any(
                isinstance(quant_method, method) and getattr(submodule, packed, None) is None
                for method, packed in packed_buffers):
            return True
    return False


def _all_side_branch(layers: Iterable[nn.Module], scope: Iterable[nn.Module] = ()) -> bool:
    """Return whether every LoRA layer left its base weights untouched and nothing in ``scope`` awaits packing.

    A side-branch layer never changes its base weight, but with ``FASTVIDEO_LORA_SIDE_BRANCH=1`` over a dense
    checkpoint the base weight has not been packed yet (packing is deferred until after LoRA loading), so the
    first pass must still pack it. ``scope`` is what the repack will walk (a whole block); it also holds linears
    the adapter does not wrap, such as the FFN of an attention-only adapter.
    """
    layers = list(layers)
    return bool(layers) and all(
        getattr(layer, "side_branch", False) and not _awaits_packing(layer)
        for layer in layers) and not any(_awaits_packing(module) for module in scope)


def _convert_quantized_weights_after_lora_change(modules: Iterable[nn.Module], skip: bool = False) -> None:
    """Repack deferred NVFP4 or MXFP8 weights after any LoRA weight change.

    Only *modules* and their children are walked, so a caller can repack one offloaded
    block while its parameters are resident. Outside the block's offload scope those
    parameters are 0-size placeholders, and repacking them would leave the packed
    buffers empty.
    """
    if skip:
        return
    from fastvideo.layers.quantization.mxfp8_config import MXFP8QuantizeMethod, convert_model_to_mxfp8
    from fastvideo.layers.quantization.nvfp4_config import NVFP4QuantizeMethod, convert_model_to_nvfp4

    for module in modules:
        for submodule in module.modules():
            quant_method = getattr(submodule, "quant_method", None)
            if isinstance(quant_method, NVFP4QuantizeMethod):
                convert_model_to_nvfp4(module)
                break
            if isinstance(quant_method, MXFP8QuantizeMethod):
                convert_model_to_mxfp8(module)
                break


def _named_module_by_prefix(module: nn.Module,
                            prefixes: list[str]) -> list[tuple[str | None, list[tuple[str, nn.Module]]]]:
    none_list: list[tuple[str, nn.Module]] = []
    by_prefix: dict[str, list[tuple[str, nn.Module]]] = {prefix: [] for prefix in prefixes}
    for name, submodule in module.named_modules():
        for prefix, members in by_prefix.items():
            # the dot keeps block.1 from claiming block.12.attn
            if name.startswith(prefix + "."):
                members.append((name, submodule))
                break
        else:
            none_list.append((name, submodule))
    return [*by_prefix.items(), (None, none_list)]


class LoRAModelLayers:

    def __init__(self, block_list: list[tuple[str, nn.Module]]) -> None:
        # block_name -> {layer_name -> layer}
        self.block_to_lora_layers: dict[str, dict[str, BaseLayerWithLoRA]] = {}
        # layer_name -> block_name
        self.lora_layers_to_block: dict[str, str | None] = {}
        self.other_lora_layers: dict[str, BaseLayerWithLoRA] = {}
        self.block_mapping = dict(block_list)

    def add_lora_layer(self, block_name: str | None, layer_name: str, layer: BaseLayerWithLoRA):
        self.lora_layers_to_block[layer_name] = block_name
        if block_name is None:
            self.other_lora_layers[layer_name] = layer
        else:
            self.block_to_lora_layers.setdefault(block_name, {})[layer_name] = layer

    def all_lora_layers(self) -> Generator[tuple[str, BaseLayerWithLoRA], Any, None]:
        for block_layers in self.block_to_lora_layers.values():
            yield from block_layers.items()
        yield from self.other_lora_layers.items()

    def lora_layers_by_block(self) -> Generator[tuple[nn.Module | None, dict[str, BaseLayerWithLoRA]], Any, None]:
        for block_name, layers in self.block_to_lora_layers.items():
            yield self.block_mapping[block_name], layers
        yield None, self.other_lora_layers


def _on_unified_memory(device: torch.device | None) -> bool:
    """Whether ``device`` is a CUDA device whose memory is shared with the host (DGX Spark, GB10)."""
    if device is None or device.type != "cuda":
        return False
    try:
        from fastvideo.platforms import current_platform
        return bool(current_platform.has_unified_memory(device.index or 0))
    except Exception:  # a platform probe must never break adapter loading
        return False


def _for_each_lora_block(lora_layers: dict[str, LoRAModelLayers], change: Callable[[dict[str, BaseLayerWithLoRA]],
                                                                                   None]) -> None:
    """Run ``change`` on each block's LoRA layers, then repack that block's quantized buffers."""
    for transformer_lora_layers in lora_layers.values():
        for module, layers in transformer_lora_layers.lora_layers_by_block():
            with _get_hook_ctx(module):
                change(layers)
                # Repack inside the offload scope, while the block's parameters are resident.
                repack_scope = [module] if module is not None else list(layers.values())
                _convert_quantized_weights_after_lora_change(repack_scope,
                                                             skip=_all_side_branch(layers.values(), repack_scope))


class LoRAPipeline(ComposedPipelineBase):
    """
    Pipeline that supports injecting LoRA adapters into the diffusion transformer.
    TODO: support training.
    """

    # nickname -> loaded adapter state dict (lora_A, lora_B, and lora_alpha)
    lora_adapters: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    cur_adapter_name: str = ""
    cur_adapter_path: str = ""
    cur_adapter_strength: float = 1.0
    lora_adapter_paths: dict[str, str] = {}
    # model_name -> layers
    lora_layers: dict[str, LoRAModelLayers] = {}
    fastvideo_args: FastVideoArgs | TrainingArgs
    exclude_lora_layers: dict[str, list[str]] = {}
    device: torch.device = get_local_torch_device()
    lora_target_modules: list[str] | None = None
    lora_path: str | None = None
    lora_nickname: str = "default"
    lora_strength: float = 1.0
    lora_rank: int | None = None
    lora_alpha: int | None = None
    lora_initialized: bool = False
    # Pipelines whose adapters are published in foreign layouts opt in to failing when an adapter reaches
    # fewer than ``lora_min_match_fraction`` of its modules, rather than running a mostly unadapted model.
    lora_strict_coverage: bool = False
    lora_min_match_fraction: float = 0.5
    _constructor_dense_lora_path: str | None = None
    _setting_constructor_adapter: bool = False
    # The adapter and strength last set at runtime; a released lazy transformer gets it back when it loads again.
    _runtime_adapter: tuple[str, float] | None = None
    # Sequential load (the 32 GB and other cards that cannot hold the text encoder and the DiT at once) omits
    # the transformer from the first load. The adapter is applied when that module arrives.
    _constructor_adapter_pending: bool = False
    # Set once inference LoRA state exists, so ``add_module`` wraps a transformer that arrives later.
    _tracks_late_transformers: bool = False
    # Adapters loaded while the transformer was not in memory; their coverage is checked when it loads.
    _coverage_deferred: set[str]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.device = get_local_torch_device()
        # Adapter tensors and wrapped model layers belong to this pipeline's module
        # instances. Sharing either cache across two generators can apply one model's
        # adapter to another model's layers.
        self.trainable_transformer_modules = {}
        self.lora_adapters = defaultdict(dict)
        self.lora_adapter_paths = {}
        self.lora_layers = {}
        self.exclude_lora_layers = {}
        self.cur_adapter_name = ""
        self.cur_adapter_path = ""
        self.cur_adapter_strength = 1.0
        self._coverage_deferred = set()
        for transformer_name in self.trainable_transformer_names:
            if transformer_name.endswith("_2"):
                raise ValueError(
                    f"trainable_transformer_name override in pipelines should not include _2 suffix: {transformer_name}"
                )
            # transformer_2 is Wan2.2 MoE; there is also fake_score_transformer_2
            for name in (transformer_name, transformer_name + "_2"):
                if self.modules.get(name) is not None:
                    self.trainable_transformer_modules[name] = self.modules[name]

        logger.info("trainable_transformer_modules: %s", self.trainable_transformer_modules.keys())

        # Only override the pipeline class's own default when the caller actually set
        # one. Assigning unconditionally erases per-model defaults, and a model that
        # declares one usually does so because wrapping every linear breaks its forward.
        if self.fastvideo_args.lora_target_modules is not None:
            self.lora_target_modules = self.fastvideo_args.lora_target_modules
        self.lora_path = self.fastvideo_args.lora_path
        self.lora_nickname = self.fastvideo_args.lora_nickname
        self.lora_strength = self.fastvideo_args.lora_strength
        constructor_patch = DenseLoRAPatch.from_adapter(self.lora_path) if self.lora_path else None
        self._constructor_dense_lora_path = self.lora_path if constructor_patch is not None else None
        self.training_mode = self.fastvideo_args.training_mode
        if self.training_mode and getattr(self.fastvideo_args, "lora_training", False):
            assert isinstance(self.fastvideo_args, TrainingArgs)
            if self.fastvideo_args.lora_alpha is None:
                self.fastvideo_args.lora_alpha = self.fastvideo_args.lora_rank
            self.lora_rank = self.fastvideo_args.lora_rank  # type: ignore
            self.lora_alpha = self.fastvideo_args.lora_alpha  # type: ignore
            logger.info("Using LoRA training with rank %d and alpha %d", self.lora_rank, self.lora_alpha)
            if self.lora_target_modules is None:
                self.lora_target_modules = [
                    "q_proj", "k_proj", "v_proj", "o_proj", "to_q", "to_k", "to_v", "to_out", "to_qkv",
                    "to_gate_compress"
                ]
                logger.info("Using default lora_target_modules for all transformers: %s", self.lora_target_modules)
            else:
                logger.warning("Using custom lora_target_modules for all transformers, which may not be intended: %s",
                               self.lora_target_modules)
            self.convert_to_lora_layers()
        # Inference
        elif not self.training_mode and self.lora_path is not None:
            self._constructor_adapter_pending = False
            if not self.trainable_transformer_modules:
                # The DiT is not in memory yet. ``add_module`` applies the adapter when sequential load brings it in.
                self._constructor_adapter_pending = True
                logger.info("LoRA %s waits until the transformer is loaded", self.lora_path)
            else:
                self.convert_to_lora_layers()
                if not any(is_lazy_module(module) for module in self.trainable_transformer_modules.values()):
                    self._apply_constructor_adapter()
        self._tracks_late_transformers = not self.training_mode

    def add_module(self, module_name: str, module: Any) -> None:
        super().add_module(module_name, module)
        if module is None or module_name not in self.trainable_transformer_names:
            return
        if not (self._tracks_late_transformers or self._constructor_adapter_pending):
            return
        if self.trainable_transformer_modules.get(module_name) is module:
            return
        # Sequential load brings the DiT in after construction, and an adapter may already have been set.
        self.trainable_transformer_modules[module_name] = module
        if not self.lora_initialized and not self._constructor_adapter_pending:
            # The first ``set_lora_adapter`` wraps it.
            return
        if not self.lora_initialized:
            self.convert_to_lora_layers()
        elif is_lazy_module(module):
            self._defer_lora_until_loaded(module_name, module)
        else:
            self._convert_one_transformer(module_name, module)
        if is_lazy_module(module):
            # Its materialize transform applies the adapters when it loads.
            return
        self._apply_constructor_adapter()
        self._reapply_runtime_adapter()
        if self._constructor_adapter_pending:
            self._constructor_adapter_pending = False
            logger.info("LoRA %s attached to %s after it loaded", self.lora_path, module_name)

    def is_target_layer(self, module_name: str) -> bool:
        return self.lora_target_modules is None or any(name in module_name for name in self.lora_target_modules)

    def convert_adapter_state_dict(self, state_dict: dict[str, torch.Tensor],
                                   lora_path: str) -> dict[str, torch.Tensor]:
        """Rewrite a foreign-layout adapter into the layout the model's name mapping speaks.

        The default leaves the adapter alone. Pipelines override it for model families whose published
        adapters use another naming or fusion scheme, and raise when the adapter is unusable.
        """
        del lora_path
        return state_dict

    def _check_adapter_coverage(self, lora_nickname: str, lora_path: str | None) -> bool:
        """Fail before merging when an adapter reaches no layer, or too few of them.

        Without this the adapter loads, generation runs, and the result is an unadapted model with a
        warning per layer buried in the log. Returns False when the check must wait for the transformer to load.
        """
        adapter = self.lora_adapters[lora_nickname]
        if not adapter and lora_path is not None and lora_path == self._constructor_dense_lora_path:
            # A dense-only adapter (.diff/.set_weight) has no low-rank layers; DenseLoRAPatch applied it at load.
            return True
        released = sorted((set(self.trainable_transformer_modules) | set(self.trainable_transformer_names)) -
                          set(self.lora_layers))
        if released:
            # A released or not yet loaded transformer has no LoRA layers, so nothing can be matched yet.
            logger.info("Deferring the LoRA coverage check for %r: %s not loaded", lora_path, ", ".join(released))
            return False
        lora_a = {key.removesuffix(".lora_A") for key in adapter if key.endswith(".lora_A")}
        lora_b = {key.removesuffix(".lora_B") for key in adapter if key.endswith(".lora_B")}
        # A module with only one factor is never applied, so it counts as unmatched, not as covered.
        adapter_modules = lora_a | lora_b
        complete = lora_a & lora_b
        layer_names = {name for layers in self.lora_layers.values() for name, _ in layers.all_lora_layers()}
        unmatched = sorted(adapter_modules - (complete & layer_names))
        matched = len(adapter_modules) - len(unmatched)
        fraction = matched / len(adapter_modules) if adapter_modules else 0.0
        if fraction >= self.lora_min_match_fraction and matched > 0:
            return True
        shown = unmatched[:20]
        more = f" (+{len(unmatched) - len(shown)} more)" if len(unmatched) > len(shown) else ""
        raise ValueError(
            f"LoRA adapter {lora_path!r} reaches {matched} of {len(adapter_modules)} adapter modules "
            f"({len(layer_names)} layers are LoRA-capable in the model); at least "
            f"{self.lora_min_match_fraction:.0%} must match. Unmatched modules: {shown}{more}. The adapter is "
            "probably for a different model or layout.")

    def set_trainable(self) -> None:
        if not (self.training_mode and getattr(self.fastvideo_args, "lora_training", False)):
            super().set_trainable()
            return

        device_mesh: DeviceMesh = init_device_mesh("cuda", (dist.get_world_size(), 1),
                                                   mesh_dim_names=["fake", "replicate"])
        for transformer_name, transformer_module in self.trainable_transformer_modules.items():
            transformer_module.train()
            transformer_module.requires_grad_(False)
            if transformer_name not in self.lora_layers:
                raise ValueError(f"Transformer {transformer_name} should be trainable but not found in lora_layers")
            for _, layer in self.lora_layers[transformer_name].all_lora_layers():
                layer.lora_A.requires_grad_(True)
                layer.lora_B.requires_grad_(True)
                layer.base_layer.requires_grad_(False)
                layer.lora_A = nn.Parameter(DTensor.from_local(layer.lora_A, device_mesh=device_mesh))
                layer.lora_B = nn.Parameter(DTensor.from_local(layer.lora_B, device_mesh=device_mesh))

    def _exclude_lora_layers_for(self, transformer_name: str, transformer_module: Any) -> list[str]:
        excluded = self.exclude_lora_layers.get(transformer_name)
        if excluded is not None:
            return excluded
        # Prefer the pipeline config so a LazyModule is not materialized just to
        # read a list of layer name fragments.
        dit_config = getattr(getattr(self.fastvideo_args, "pipeline_config", None), "dit_config", None)
        arch = getattr(dit_config, "arch_config", None)
        if arch is not None and hasattr(arch, "exclude_lora_layers"):
            excluded = list(arch.exclude_lora_layers)
        elif is_lazy_module(transformer_module):
            excluded = []
        else:
            excluded = list(transformer_module.config.arch_config.exclude_lora_layers)
        self.exclude_lora_layers[transformer_name] = excluded
        return excluded

    def _apply_constructor_adapter(self) -> None:
        if self.lora_path is None:
            return
        self.cur_adapter_name = ""
        self.cur_adapter_path = ""
        self._setting_constructor_adapter = True
        try:
            self.set_lora_adapter(self.lora_nickname, self.lora_path, strength=self.lora_strength)
        finally:
            self._setting_constructor_adapter = False

    def _reapply_runtime_adapter(self) -> None:
        """Apply the runtime adapter, from memory, to the fresh LoRA layers of a reloaded lazy transformer."""
        if self._runtime_adapter is None:
            return
        name, strength = self._runtime_adapter
        if name not in self.lora_adapters:
            return
        if self.lora_strict_coverage and name in self._coverage_deferred:
            path = self.lora_adapter_paths.get(name)
            try:
                checked = self._check_adapter_coverage(name, path)
            except ValueError:
                # Drop it so a later request reloads and checks it again instead of silently running without it.
                self.lora_adapters.pop(name, None)
                self.lora_adapter_paths.pop(name, None)
                self._coverage_deferred.discard(name)
                self._runtime_adapter = None
                raise
            if checked:
                self._coverage_deferred.discard(name)
        self.cur_adapter_name = ""
        self.cur_adapter_path = ""
        self.set_lora_adapter(name, strength=strength)

    def _transformer_name_mappings(self) -> tuple[dict, dict]:
        """The transformer's checkpoint and LoRA key mappings, read without loading it.

        A deferred transformer, or one sequential load has not brought in yet, is read from the DiT arch config,
        which the model class mirrors, so loading an adapter never loads the transformer early.
        """
        transformer = self.modules.get("transformer")
        if transformer is not None and not (is_lazy_module(transformer) and not transformer.is_materialized):
            return transformer.param_names_mapping, transformer.lora_param_names_mapping
        arch_config = self.fastvideo_args.pipeline_config.dit_config.arch_config
        return arch_config.param_names_mapping, arch_config.lora_param_names_mapping

    def _convert_one_transformer(self, transformer_name: str, transformer_module: nn.Module) -> None:
        excluded_lora_layers = self._exclude_lora_layers_for(transformer_name, transformer_module)
        # Fresh instance after a lazy rematerialize must not keep the previous
        # block mapping — those modules pin the released DiT and never get freed.
        block_list = []
        for name, submodule in transformer_module.named_children():
            if isinstance(submodule, nn.ModuleList):
                block_list = [(f"{name}.{i}", m) for i, m in enumerate(submodule)]
                break
        lora_layers = self.lora_layers[transformer_name] = LoRAModelLayers(block_list)
        logger.info("Converting %s to LoRA Transformer", transformer_name)
        converted_count = 0
        for block_name, block_modules in _named_module_by_prefix(transformer_module, list(lora_layers.block_mapping)):
            if block_name is not None and (not self.fastvideo_args.training_mode
                                           and self.fastvideo_args.dit_layerwise_offload):
                scope_ctx = _get_hook_ctx(lora_layers.block_mapping[block_name])
            else:
                scope_ctx = nullcontext()
            with scope_ctx:
                for name, layer in block_modules:
                    if not self.is_target_layer(name) or any(excluded in name for excluded in excluded_lora_layers):
                        continue
                    layer = get_lora_layer(layer,
                                           lora_rank=self.lora_rank,
                                           lora_alpha=self.lora_alpha,
                                           training_mode=self.training_mode)
                    if layer is None:
                        continue
                    parts = name.split(".", 2)
                    owner = f"{parts[0]}.{parts[1]}" if len(parts) > 2 else None
                    lora_layers.add_lora_layer(owner if owner in lora_layers.block_mapping else None, name, layer)
                    replace_submodule(transformer_module, name, layer)
                    converted_count += 1
        logger.info("Converted %d layers to LoRA layers", converted_count)

    def _defer_lora_until_loaded(self, transformer_name: str, transformer_module: Any) -> None:
        """Wrap a lazy transformer and apply the adapters each time it loads; drop its layers when it is released."""

        def _drop_lora_refs(*, _name: str = transformer_name) -> None:
            self.lora_layers.pop(_name, None)
            self.cur_adapter_name = ""
            self.cur_adapter_path = ""

        def _lora_after_load(module: nn.Module, *, _name: str = transformer_name) -> nn.Module:
            try:
                self._convert_one_transformer(_name, module)
                self._apply_constructor_adapter()
                self._reapply_runtime_adapter()
            except Exception:
                # A failed materialize runs no release callback, and these layers would keep the transformer alive.
                _drop_lora_refs()
                raise
            return module

        transformer_module.add_release_callback(_drop_lora_refs)
        transformer_module.set_materialize_transform(_lora_after_load)

    def convert_to_lora_layers(self) -> None:
        if self.lora_initialized:
            return
        self.lora_initialized = True
        for transformer_name, transformer_module in self.trainable_transformer_modules.items():
            if is_lazy_module(transformer_module):
                self._defer_lora_until_loaded(transformer_name, transformer_module)
            else:
                self._convert_one_transformer(transformer_name, transformer_module)

    def set_lora_adapter(self,
                         lora_nickname: str,
                         lora_path: str | None = None,
                         strength: float = 1.0,
                         accumulate: bool = False):  # type: ignore
        """
        Load a LoRA adapter into the pipeline and merge it into the transformer.
        Args:
            lora_nickname: The "nick name" of the adapter when referenced in the pipeline.
            lora_path: The path to the adapter, either a local path or a Hugging Face repo id.
            strength: Scale for the low-rank adapter. Hybrid adapters must set this at construction
                so their dense payload receives the same scale.
            accumulate: Add this adapter to an already merged pure low-rank adapter.
        """
        if not math.isfinite(strength):
            raise ValueError(f"LoRA strength must be finite, got {strength}")

        requested_path = lora_path or self.lora_adapter_paths.get(lora_nickname)
        if (self.cur_adapter_name == lora_nickname and self.cur_adapter_path == requested_path
                and self.cur_adapter_strength == strength and not accumulate):
            return

        if not self.lora_initialized:
            self.convert_to_lora_layers()

        if not self._setting_constructor_adapter:
            if self._constructor_dense_lora_path is not None:
                raise RuntimeError(
                    "The active LoRA contains a constructor-time dense additive/replacement payload. "
                    "Changing its adapter or strength at runtime would leave that dense payload stale; "
                    "create a new VideoGenerator with ComponentConfig(lora_path=..., lora_strength=...).")
            if requested_path is not None and DenseLoRAPatch.from_adapter(requested_path) is not None:
                raise RuntimeError(
                    "Adapters containing dense additive/replacement payloads must be supplied when VideoGenerator is "
                    "constructed with ComponentConfig(lora_path=..., lora_strength=...).")

        if lora_nickname not in self.lora_adapters and lora_path is None:
            raise ValueError(f"Adapter {lora_nickname} not found in the pipeline. Please provide lora_path to load it.")
        adapter_updated = False
        rank = dist.get_rank()
        if lora_path is not None and self.lora_adapter_paths.get(lora_nickname) != lora_path:
            previous_adapter = self.lora_adapters.get(lora_nickname)
            try:
                self.lora_adapters[lora_nickname] = {}
                lora_local_path = maybe_download_lora(lora_path)
                # On unified-memory GPUs (DGX Spark) a CPU staging dict is a full second copy of the adapter
                # in the same physical memory the DiT already occupies (a 12 GB merged adapter is what pushes
                # the 2K refine over the cap), so load it straight onto the device there.
                device = getattr(self, "device", None)
                raw_state_dict = (load_file(lora_local_path, device=str(device))
                                  if _on_unified_memory(device) else load_file(lora_local_path))
                lora_state_dict = self.convert_adapter_state_dict(raw_state_dict, lora_path)

                # Map the hf layer names to our custom layer names
                param_names_mapping, lora_param_names_mapping = self._transformer_name_mappings()
                param_names_mapping_fn = get_param_names_mapping(param_names_mapping)
                lora_param_names_mapping_fn = get_param_names_mapping(lora_param_names_mapping)

                to_merge_params: defaultdict[Hashable, dict[Any, Any]] = defaultdict(dict)
                for name, weight in lora_state_dict.items():
                    normalized = normalize_lora_key(name)
                    if normalized is None:
                        continue
                    name = normalized.replace(".weight", "")

                    if "lora_alpha" in name:
                        # Mapped like its lora_A/lora_B, so all three share one target name.
                        layer_name, _, _ = lora_param_names_mapping_fn(name.replace(".lora_alpha", ""))
                        target_name, _, _ = param_names_mapping_fn(layer_name)
                        alpha = weight.item() if weight.numel() == 1 else float(weight.mean())
                        self.lora_adapters[lora_nickname][target_name + ".lora_alpha"] = alpha
                        continue

                    name, _, _ = lora_param_names_mapping_fn(name)
                    target_name, merge_index, num_params_to_merge = param_names_mapping_fn(name)
                    # for (in_dim, r) @ (r, out_dim), we only merge (r, out_dim * n) where n is the number of linear layers to fuse
                    # see param mapping in HunyuanVideoArchConfig
                    if merge_index is not None and "lora_B" in name:
                        to_merge_params[target_name][merge_index] = weight
                        if len(to_merge_params[target_name]) != num_params_to_merge:
                            continue
                        # cat at output dim according to the merge_index order
                        parts = to_merge_params.pop(target_name)
                        weight = torch.cat([parts[i] for i in range(num_params_to_merge)], dim=1)

                    if target_name in self.lora_adapters[lora_nickname]:
                        raise ValueError(f"Target name {target_name} already exists in lora_adapters[{lora_nickname}]")
                    self.lora_adapters[lora_nickname][target_name] = weight.to(self.device)
                if self.lora_strict_coverage and not self._check_adapter_coverage(lora_nickname, lora_path):
                    self._coverage_deferred.add(lora_nickname)
                else:
                    self._coverage_deferred.discard(lora_nickname)
            except Exception:
                if previous_adapter is None:
                    self.lora_adapters.pop(lora_nickname, None)
                else:
                    self.lora_adapters[lora_nickname] = previous_adapter
                raise
            adapter_updated = True
            self.cur_adapter_path = lora_path
            self.lora_adapter_paths[lora_nickname] = lora_path
            logger.info("Rank %d: loaded LoRA adapter %s", rank, lora_path)

        if (not adapter_updated and self.cur_adapter_name == lora_nickname and self.cur_adapter_strength == strength
                and not accumulate):
            return
        # Recorded only once every layer holds it, so retrying after a failure part-way through changes them again.
        self.cur_adapter_name = ""

        adapted_count = 0
        consumed: set[str] = set()
        untouched: list[str] = []

        def apply_adapter(layers: dict[str, BaseLayerWithLoRA]) -> None:
            nonlocal adapted_count
            for name, layer in layers.items():
                adapter = self.lora_adapters[lora_nickname]
                lora_A_name, lora_B_name, lora_alpha_name = (f"{name}.lora_{part}" for part in ("A", "B", "alpha"))
                if lora_A_name in adapter and lora_B_name in adapter:
                    try:
                        layer.set_lora_weights(
                            adapter[lora_A_name],
                            adapter[lora_B_name],
                            lora_alpha=adapter.get(lora_alpha_name),
                            training_mode=self.fastvideo_args.training_mode,
                            lora_path=lora_path,
                            strength=strength,
                            accumulate=accumulate,
                        )
                    except Exception as e:
                        logger.error("Error setting LoRA weights for layer %s: %s", name, str(e))
                        raise e
                    adapted_count += 1
                    consumed.update((lora_A_name, lora_B_name, lora_alpha_name))
                    continue
                untouched.append(name)
                if not accumulate:
                    # An earlier adapter may be merged here; disabling alone would keep its delta.
                    # unmerge_lora_weights is a no-op on a disabled layer.
                    layer.disable_lora = False
                    layer.unmerge_lora_weights()
                    layer._clear_lora_history()
                    layer.disable_lora = True
                elif not layer._active_loras:
                    layer.disable_lora = True

        _for_each_lora_block(self.lora_layers, apply_adapter)
        self.cur_adapter_name = lora_nickname
        self.cur_adapter_strength = strength
        if untouched and rank == 0:
            logger.warning("LoRA adapter %s has no weights for %d wrapped layers; LoRA is disabled on them (e.g. %s).",
                           lora_path, len(untouched), ", ".join(untouched[:5]))
        logger.info("Rank %d: LoRA adapter %s applied to %d layers", rank, lora_path, adapted_count)
        # The other direction: adapter weights that reached no layer leave the model only partially adapted.
        if rank == 0:
            unmatched = sorted(set(self.lora_adapters[lora_nickname]) - consumed)
            for target in unmatched:
                logger.warning("LoRA key not loaded: %s (adapter %s has no matching layer in the model)", target,
                               lora_path)
            if unmatched:
                logger.warning("LoRA adapter %s: %d weights did not reach a layer", lora_path, len(unmatched))
        if not self._setting_constructor_adapter and not accumulate:
            self._runtime_adapter = (lora_nickname, strength)

    def merge_lora_weights(self) -> None:
        """Merge LoRA weights, then repack the packed quantized buffers for the merged state."""

        def merge(layers: dict[str, BaseLayerWithLoRA]) -> None:
            for layer in layers.values():
                layer.merge_lora_weights()

        _for_each_lora_block(self.lora_layers, merge)

    def clear_lora_adapter(self) -> None:
        """Return every LoRA layer to its base weights without reading an adapter, then restore the constructor adapter.

        Merged layers get back the weights snapshotted when they were wrapped, and side-branch layers drop their
        factors, so the result does not depend on which adapter, if any, the layers hold or how a change failed.
        Loaded adapters stay in memory for a later ``set_lora_adapter``.
        """

        def clear(layers: dict[str, BaseLayerWithLoRA]) -> None:
            for layer in layers.values():
                layer.disable_lora = False
                layer.unmerge_lora_weights()
                layer.lora_A = None
                layer.lora_B = None
                layer._clear_lora_history()

        _for_each_lora_block(self.lora_layers, clear)
        self.cur_adapter_name = ""
        self.cur_adapter_path = ""
        self._runtime_adapter = None
        self._apply_constructor_adapter()

    def unmerge_lora_weights(self) -> None:
        """Unmerge LoRA weights, then repack the packed quantized buffers for the unmerged state."""

        def unmerge(layers: dict[str, BaseLayerWithLoRA]) -> None:
            for layer in layers.values():
                layer.unmerge_lora_weights()

        _for_each_lora_block(self.lora_layers, unmerge)
