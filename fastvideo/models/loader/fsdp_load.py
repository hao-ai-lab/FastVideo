# SPDX-License-Identifier: Apache-2.0

# Adapted from torchtune
# Copyright 2024 The TorchTune Authors.
# Copyright 2025 The FastVideo Authors.
from __future__ import annotations

import contextlib
import copy
import re
from collections import Counter
from collections.abc import Callable, Generator
from itertools import chain
from types import FunctionType, MethodType
from typing import Any

import torch
from torch import nn
from torch.distributed import DeviceMesh, init_device_mesh
from torch.distributed._tensor import distribute_tensor
from torch.distributed.fsdp import CPUOffloadPolicy, FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.nn.modules.module import _IncompatibleKeys

import fastvideo.envs as envs
from fastvideo.logger import init_logger
from fastvideo.models.loader.lora_patch import DenseLoRAPatch
from fastvideo.models.loader.utils import get_param_names_mapping, hf_to_custom_state_dict
from fastvideo.models.loader.weight_utils import safetensors_weights_iterator
from fastvideo.utils import is_pin_memory_available, set_mixed_precision_policy

logger = init_logger(__name__)

_PACKED_NVFP4_PROFILES = ("h3_dit", "h3_dit_ffn", "h3_dit_vsa", "kandinsky6")
_ALLOWED_NEW_PARAM_PATTERNS = ["gate_compress", "proj_l"]
_ADALN_PARAM_RE = re.compile(r"transformer_blocks\.\d+\.adaln_proj\.linear\.(weight|bias)")


def _strip_checkpoint_wrapper_prefix(name: str) -> str:
    return name.replace("._checkpoint_wrapped_module.", ".").removeprefix("_checkpoint_wrapped_module.")


def _summarize_param_names(names: set[str]) -> str:
    counts = Counter(re.sub(r"\.\d+\.", ".*.", n) for n in names)
    return ", ".join(f"{fam} x{cnt}" if cnt > 1 else fam for fam, cnt in sorted(counts.items()))


def _mixed_precision_module_groups(
    model: nn.Module,
    default_param_dtype: torch.dtype | None,
) -> tuple[list[tuple[str, nn.Module]], set[nn.Parameter]]:
    selector = getattr(model, "_get_parameter_dtype", None)
    if not callable(selector) or default_param_dtype is None:
        return [], set()

    mixed = {
        p
        for name, p in model.named_parameters()
        if selector(_strip_checkpoint_wrapper_prefix(name), default_param_dtype) != default_param_dtype
    }
    declared = set(getattr(model, "_keep_in_fp32_modules", ()))
    groups: list[tuple[str, nn.Module]] = []
    covered: set[nn.Parameter] = set()

    for raw_name, mod in model.named_modules():
        clean = _strip_checkpoint_wrapper_prefix(raw_name)
        if clean not in declared or any(clean.startswith(f"{p}.") for p, _ in groups):
            continue
        mod_params = list(mod.named_parameters())
        if not mod_params:
            continue
        if all(
            selector(_strip_checkpoint_wrapper_prefix(f"{clean}.{cn}"), default_param_dtype) == torch.float32
            for cn, _ in mod_params
        ):
            groups.append((clean, mod))
            covered.update(p for _, p in mod_params)

    return groups, mixed - covered


def _should_stage_transformer_weights_on_cpu(
    *,
    cpu_offload: bool,
    fsdp_inference: bool,
    has_unified_memory: bool,
) -> bool:
    return cpu_offload or (fsdp_inference and not has_unified_memory)


def _prequantized_fp8_prefixes(weight_files: list[str]) -> list[str]:
    from safetensors import safe_open

    weights: set[str] = set()
    scales: set[str] = set()
    for path in weight_files:
        with safe_open(path, framework="pt", device="cpu") as reader:
            for key in reader.keys():  # noqa: SIM118
                if key.endswith(".weight") and reader.get_slice(key).get_dtype() == "F8_E4M3":
                    weights.add(key[: -len(".weight")])
                elif key.endswith(".weight_scale") and reader.get_slice(key).get_dtype() == "F32":
                    scales.add(key[: -len(".weight_scale")])
    missing = weights - scales
    if missing:
        raise ValueError(f"FP8 checkpoint weights without a weight_scale: {sorted(missing)[:4]}")
    return sorted(weights)


def _load_prequantized_fp8(
    model: nn.Module,
    weight_files: list[str],
    targets: dict[str, str],
    device: torch.device,
) -> None:
    from safetensors import safe_open

    from fastvideo.layers.linear import UnquantizedLinearMethod
    from fastvideo.layers.quantization.fp8_config import FP8QuantizeMethod

    modules = dict(model.named_modules())
    needed = {f"{pfx}.{sfx}" for pfx in targets for sfx in ("weight", "weight_scale")}
    loaded: dict[str, torch.Tensor] = {}
    for path in weight_files:
        with safe_open(path, framework="pt", device="cpu") as reader:
            for key in needed.intersection(reader.keys()):
                loaded[key] = reader.get_tensor(key)

    packed_mod_names: set[str] = set()
    for pfx, target in targets.items():
        mod_name = target[: -len(".weight")]
        mod = modules.get(mod_name)
        qm = getattr(mod, "quant_method", None)
        if not isinstance(qm, FP8QuantizeMethod):
            raise RuntimeError(
                f"Pre-quantized FP8 weight {pfx!r} maps to {target!r}, which is not an FP8 linear; "
                "load the checkpoint with an FP8 quant_config covering it."
            )
        qm.granularity = "channel"
        mod.register_buffer("_fp8_weight", loaded[f"{pfx}.weight"].to(device).contiguous(), persistent=False)
        mod.register_buffer(
            "_fp8_weight_scale",
            loaded[f"{pfx}.weight_scale"].reshape(-1).to(device=device, dtype=torch.float32),
            persistent=False,
        )
        mod._parameters.pop("weight", None)
        packed_mod_names.add(mod_name)

    dense_kept = 0
    for name, mod in modules.items():
        if (
            name not in packed_mod_names
            and isinstance(getattr(mod, "quant_method", None), FP8QuantizeMethod)
            and getattr(mod, "weight", None) is not None
        ):
            mod.quant_method = UnquantizedLinearMethod()
            dense_kept += 1
    logger.info("Loaded %d pre-quantized FP8 linears; preserved %d dense linears", len(targets), dense_kept)


def _maybe_quantize_model(model: nn.Module, *, defer_weight_conversion_until_lora_merge: bool = False) -> None:
    from fastvideo.layers.linear import LinearBase
    from fastvideo.layers.quantization.fp8_config import FP8QuantizeMethod, convert_model_to_fp8
    from fastvideo.layers.quantization.mxfp8_config import MXFP8QuantizeMethod, convert_model_to_mxfp8
    from fastvideo.layers.quantization.nvfp4_config import NVFP4QuantizeMethod, convert_model_to_nvfp4
    from fastvideo.layers.quantization.nvfp4_qat_config import NVFP4QATQuantizeMethod, convert_model_to_fp4
    from fastvideo.layers.quantization.nvfp4_qat_train_config import NVFP4QATTrainQuantizeMethod

    mods = list(model.modules())
    nvfp4_mods = [m for m in mods if isinstance(getattr(m, "quant_method", None), NVFP4QuantizeMethod)]
    if nvfp4_mods:
        has_fp8 = any(isinstance(getattr(m, "quant_method", None), FP8QuantizeMethod) for m in mods)
        if any(getattr(m, "_nvfp4_weight", None) is not None for m in nvfp4_mods):
            logger.info("NVFP4 packed export already populated; skipping runtime weight conversion")
        elif defer_weight_conversion_until_lora_merge:
            logger.info("Deferring NVFP4 weight conversion until the inference LoRA merge completes")
            return
        else:
            logger.info("Converting loaded model weights for NVFP4 linear layers")
            convert_model_to_nvfp4(model)
        if has_fp8:
            logger.info("Converting the FP8 linears of a mixed NVFP4/FP8 model")
            convert_model_to_fp8(model)
        return

    qat_attached = 0
    qat_skipped = 0
    for mod in mods:
        qm = getattr(mod, "quant_method", None)
        if isinstance(qm, NVFP4QATQuantizeMethod):
            logger.info("Converting loaded model weights for NVFP4-QAT linear layers")
            convert_model_to_fp4(model)
            return
        if isinstance(qm, FP8QuantizeMethod):
            logger.info("Converting loaded model weights for FP8 linear layers")
            convert_model_to_fp8(model)
            return
        if isinstance(qm, MXFP8QuantizeMethod):
            if defer_weight_conversion_until_lora_merge:
                logger.info("Deferring MXFP8 weight conversion until the inference LoRA merge completes")
                return
            logger.info("Converting loaded model weights for MXFP8 linear layers")
            convert_model_to_mxfp8(model)
            return
        if isinstance(qm, NVFP4QATTrainQuantizeMethod):
            qat_attached += 1
        elif isinstance(mod, LinearBase):
            qat_skipped += 1

    if qat_attached:
        logger.info("NVFP4 QAT: attached %d linears (%d skipped by prefix filter)", qat_attached, qat_skipped)


@contextlib.contextmanager
def set_default_dtype(dtype: torch.dtype) -> Generator[None, None, None]:
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


def _prepare_model_for_compile(model: nn.Module, *, regional: bool) -> str | None:
    hook_name = "prepare_for_regional_compile" if regional else "prepare_for_compile"
    hook = getattr(model, hook_name, None)
    if not callable(hook) and regional:
        hook_name = "prepare_for_compile"
        hook = getattr(model, hook_name, None)
    if not callable(hook):
        return None
    logger.info("Running %s for %s", hook_name, type(model).__name__)
    reason = hook()
    return reason if isinstance(reason, str) and reason else None


def _adopt_nvfp4_export_skip_blocks(
    init_params: dict[str, Any],
    quant_config: Any,
    export_path: str,
) -> dict[str, Any]:
    from fastvideo.layers.quantization.nvfp4_config import read_minimax_h3_nvfp4_dit_skip_blocks

    export_blocks = read_minimax_h3_nvfp4_dit_skip_blocks(export_path)
    cfg_blocks = tuple(getattr(quant_config, "skip_blocks", ()) or ())
    if export_blocks == cfg_blocks:
        return init_params
    if cfg_blocks:
        raise ValueError(
            f"NVFP4Config.skip_blocks={list(cfg_blocks)} but the packed export {export_path} keeps "
            f"blocks {list(export_blocks)} in bf16; drop skip_blocks to follow the export."
        )
    logger.info(
        "Packed NVFP4 DiT export keeps blocks %s in bf16; leaving their linears unquantized",
        list(export_blocks),
    )
    updated_cfg = copy.copy(init_params["config"])
    updated_cfg.quant_config = quant_config.with_skip_blocks(export_blocks)
    return {**init_params, "config": updated_cfg}


def _validate_fsdp_inference_quantization(init_params: dict[str, Any], fsdp_inference: bool) -> None:
    quant_config = getattr(init_params.get("config"), "quant_config", None)
    if not fsdp_inference or quant_config is None:
        return
    from fastvideo.layers.quantization.nvfp4_qat_train_config import NVFP4QATTrainConfig

    if not isinstance(quant_config, NVFP4QATTrainConfig):
        raise NotImplementedError(
            "FSDP inference supports unquantized transformers and NVFP4QATTrainConfig only; "
            f"got {type(quant_config).__name__}."
        )


def _create_hsdp_mesh(hsdp_replicate_dim: int, hsdp_shard_dim: int, *, cpu_ctx_for_npu: bool) -> DeviceMesh:
    from fastvideo.platforms import current_platform

    shape = (hsdp_replicate_dim, hsdp_shard_dim)
    names = ("replicate", "shard")
    if current_platform.is_npu():
        if cpu_ctx_for_npu:
            with torch.device("cpu"):
                return init_device_mesh("npu", mesh_shape=shape, mesh_dim_names=names)
        return init_device_mesh("npu", mesh_shape=shape, mesh_dim_names=names)
    return init_device_mesh("cuda", mesh_shape=shape, mesh_dim_names=names)


def maybe_load_fsdp_model(
    model_cls: type[nn.Module],
    init_params: dict[str, Any],
    weight_dir_list: list[str],
    device: torch.device,
    hsdp_replicate_dim: int,
    hsdp_shard_dim: int,
    default_dtype: torch.dtype,
    param_dtype: torch.dtype,
    reduce_dtype: torch.dtype,
    strict: bool = True,
    cpu_offload: bool = False,
    fsdp_inference: bool = False,
    device_mesh: DeviceMesh | None = None,
    output_dtype: torch.dtype | None = None,
    training_mode: bool = True,
    pin_cpu_memory: bool = True,
    enable_torch_compile: bool = False,
    torch_compile_kwargs: dict[str, Any] | None = None,
    inference_regional_compile: bool = False,
    inference_vsa_tile_size: int | None = None,
    lora_path: str | None = None,
    lora_strength: float = 1.0,
    pre_fsdp_model_transform: Callable[[nn.Module], None] | None = None,
    pre_fsdp_transform: Callable[[nn.Module], nn.Module] | None = None,
    regional_compile: bool = False,
) -> torch.nn.Module:
    _validate_fsdp_inference_quantization(init_params, fsdp_inference)

    from fastvideo.layers.quantization.nvfp4_config import (
        dense_transformer_safetensors,
        find_minimax_h3_nvfp4_dit_export,
        load_minimax_h3_nvfp4_dit_export,
        nvfp4_linear_weight_param_names,
    )

    packed_cand = find_minimax_h3_nvfp4_dit_export(weight_dir_list)
    weight_dir_list = dense_transformer_safetensors(weight_dir_list)
    quant_config = getattr(init_params.get("config"), "quant_config", None)
    layer_profile = getattr(quant_config, "layer_profile", None)
    packed_export = packed_cand if layer_profile in _PACKED_NVFP4_PROFILES else None
    if layer_profile == "kandinsky6" and packed_export is None:
        raise ValueError("Kandinsky6 NVFP4 requires a packed nvfp4_weights.safetensors file.")
    if packed_cand is not None and packed_export is None:
        raise ValueError(
            f"{packed_cand} is a packed MiniMax-H3 NVFP4 export, which keeps the quantized linears out of "
            f"the dense shards, but the quantization profile is {layer_profile!r}. Load it with an NVFP4 "
            f"config (layer_profile one of {', '.join(_PACKED_NVFP4_PROFILES)}), or point the run at a dense export."
        )
    if packed_export is not None:
        init_params = _adopt_nvfp4_export_skip_blocks(init_params, quant_config, packed_export)

    mp_policy = MixedPrecisionPolicy(param_dtype, reduce_dtype, output_dtype, cast_forward_inputs=False)
    set_mixed_precision_policy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        output_dtype=output_dtype,
        mp_policy=mp_policy,
    )

    logger.info("Loading model with default_dtype: %s", default_dtype)
    with set_default_dtype(default_dtype), torch.device("meta"):
        model = model_cls(**init_params)

    if pre_fsdp_model_transform is not None:
        logger.info("Applying pre-FSDP model transform to %s", type(model).__name__)
        pre_fsdp_model_transform(model)
    if pre_fsdp_transform is not None:
        model = pre_fsdp_transform(model)

    _, ungrouped_mixed = _mixed_precision_module_groups(model, param_dtype)
    if training_mode and ungrouped_mixed:
        raise NotImplementedError(
            "FSDP training with model-selected mixed parameter dtypes requires "
            "separate gradient synchronization for replicated parameters or declared FP32 module groups."
        )

    from fastvideo.platforms import current_platform

    use_fsdp = training_mode or fsdp_inference
    if current_platform.is_mps():
        use_fsdp = False
        logger.info("Disabling FSDP for MPS platform as it's not compatible")

    if use_fsdp:
        eff_pin = pin_cpu_memory and is_pin_memory_available()
        if device_mesh is None:
            device_mesh = _create_hsdp_mesh(hsdp_replicate_dim, hsdp_shard_dim, cpu_ctx_for_npu=True)
        shard_model(
            model,
            cpu_offload=cpu_offload,
            reshard_after_forward=True,
            mp_policy=mp_policy,
            mesh=device_mesh,
            fsdp_shard_conditions=model._fsdp_shard_conditions,
            pin_cpu_memory=eff_pin,
        )

    nvfp4_skip: set[str] = set()
    if packed_export is not None:
        nvfp4_skip = nvfp4_linear_weight_param_names(model)
        if not nvfp4_skip:
            logger.warning(
                "Found %s next to the transformer shards but no NVFP4 linears; "
                "ignoring the packed export. Set NVFP4Config(layer_profile='h3_dit').",
                packed_export,
            )
            packed_export = None

    has_unified = (
        current_platform.has_unified_memory(device.index if device.index is not None else 0)
        if (fsdp_inference and not cpu_offload)
        else False
    )
    to_cpu = (
        device.type == "cpu"
        or _should_stage_transformer_weights_on_cpu(
            cpu_offload=cpu_offload,
            fsdp_inference=fsdp_inference,
            has_unified_memory=has_unified,
        )
        or packed_export is not None
    )
    weight_iter = safetensors_weights_iterator(weight_dir_list, to_cpu=to_cpu)
    logger.info("Loading transformer weights with to_cpu=%s", to_cpu)

    param_mapper = get_param_names_mapping(model.param_names_mapping)
    dense_lora: DenseLoRAPatch | None = None
    if lora_path:
        lora_map = getattr(model, "lora_param_names_mapping", None)
        dense_lora = DenseLoRAPatch.from_adapter(
            lora_path,
            param_mapper,
            lora_param_names_mapping=get_param_names_mapping(lora_map) if lora_map else None,
            strength=lora_strength,
        )
    if dense_lora is not None and packed_export is not None:
        raise ValueError(
            "Packed MiniMax-H3 NVFP4 DiT export cannot take an adapter with dense "
            "(.diff/.set_weight) payloads: they would have to be merged into the packed weights. "
            "Merge the adapter before exporting, or load without the packed file."
        )
    if dense_lora is not None:
        model_param_names = {_strip_checkpoint_wrapper_prefix(n) for n, _ in model.named_parameters()}
        missing_gates = sorted(
            n for n in dense_lora.replacement_parameters if "gate_compress" in n and n not in model_param_names
        )
        if missing_gates:
            tail = " ..." if len(missing_gates) > 3 else ""
            raise ValueError(
                "This LoRA adapter provides MiniMax H3 VSA compression gates, but the selected attention backend "
                "did not construct them. Use attention_backend='VIDEO_SPARSE_ATTN_H3'. Missing parameters: "
                + ", ".join(missing_gates[:3])
                + tail
            )

    skip_names = set(nvfp4_skip)
    fp8_targets: dict[str, str] = {}
    fp8_prefixes = _prequantized_fp8_prefixes(weight_dir_list) if type(model).__name__.startswith("MiniMaxH3") else []
    if fp8_prefixes:
        fp8_targets = {pfx: param_mapper(f"{pfx}.weight")[0] for pfx in fp8_prefixes}
        skip_names.update(fp8_targets.values())
        fp8_keys = {f"{pfx}.{sfx}" for pfx in fp8_prefixes for sfx in ("weight", "weight_scale")}
        weight_iter = ((k, v) for k, v in weight_iter if k not in fp8_keys)
    if envs.FASTVIDEO_H3_ADALN_TABLE.get():
        adaln_skipped = {
            clean
            for raw, _ in model.named_parameters()
            if _ADALN_PARAM_RE.fullmatch(clean := _strip_checkpoint_wrapper_prefix(raw))
        }
        skip_names.update(adaln_skipped)
        logger.info(
            "Skipping %d AdaLN projection tensors (precomputed modulation tables)",
            sum("adaln_proj" in n for n in skip_names),
        )

    load_model_from_full_model_state_dict(
        model,
        weight_iter,
        device,
        default_dtype,
        strict=strict,
        cpu_offload=cpu_offload,
        param_names_mapping=param_mapper,
        training_mode=training_mode,
        dense_lora_patch=dense_lora,
        skip_param_names=skip_names or None,
    )
    if packed_export is not None:
        load_minimax_h3_nvfp4_dit_export(model, packed_export, device=device)
    if fp8_targets:
        _load_prequantized_fp8(model, weight_dir_list, fp8_targets, device=device)
    if hasattr(model, "materialize_non_persistent_buffers"):
        model.materialize_non_persistent_buffers(device=device, dtype=default_dtype)

    for pname, tensor in chain(model.named_parameters(), model.named_buffers()):
        if tensor.is_meta:
            raise RuntimeError(f"Unexpected param or buffer {pname} on meta device.")
        if isinstance(tensor, torch.nn.Parameter):
            tensor.requires_grad = False

    _maybe_quantize_model(model, defer_weight_conversion_until_lora_merge=lora_path is not None)

    if enable_torch_compile and training_mode:
        if not regional_compile:
            reason = _prepare_model_for_compile(model, regional=False)
            if reason is not None:
                logger.warning("Training torch.compile requested but disabled: %s. Model stays eager.", reason)
            else:
                ckwargs = torch_compile_kwargs or {}
                logger.info("Enabling whole-model torch.compile with kwargs=%s", ckwargs)
                model = torch.compile(model, **ckwargs)
        else:
            reason = _regional_compile_unsupported_reason(
                init_params, model=model, training=True, vsa_tile_size=inference_vsa_tile_size
            ) or _prepare_model_for_compile(model, regional=False)
            if reason is not None:
                model._fastvideo_regional_compile_count = 0
                model._fastvideo_regional_compile_skip_reason = reason
                logger.warning(
                    "enable_torch_compile requested but disabled: %s. Training continues in eager mode.", reason
                )
            else:
                attn_cnt = _enable_regional_attention_compile(model)
                logger.info("Enabled attention tracing for %d modules in %s", attn_cnt, type(model).__name__)
                model._fastvideo_regional_compile_count = _compile_model_regions(model, torch_compile_kwargs or {})
                model._fastvideo_regional_compile_skip_reason = None
    elif inference_regional_compile and not training_mode:
        reason = _regional_compile_unsupported_reason(
            init_params, model=model, vsa_tile_size=inference_vsa_tile_size
        ) or _prepare_model_for_compile(model, regional=True)
        if reason is not None:
            logger.warning(
                "inference_torch_compile requested but disabled: %s. Inference continues in eager mode.", reason
            )
        else:
            attn_cnt = _enable_regional_attention_compile(model)
            logger.info("Enabled attention tracing for %d modules in %s", attn_cnt, type(model).__name__)
            _compile_model_regions(model, torch_compile_kwargs or {}, isolate_regions=lora_path is not None)
    return model


def build_fsdp_model_from_scratch(
    model_cls: type[nn.Module],
    init_params: dict[str, Any],
    device: torch.device,
    hsdp_replicate_dim: int,
    hsdp_shard_dim: int,
    default_dtype: torch.dtype,
    param_dtype: torch.dtype,
    reduce_dtype: torch.dtype,
    *,
    seed: int,
    cpu_offload: bool = False,
    output_dtype: torch.dtype | None = None,
    pin_cpu_memory: bool = True,
) -> torch.nn.Module:
    mp_policy = MixedPrecisionPolicy(param_dtype, reduce_dtype, output_dtype, cast_forward_inputs=False)
    set_mixed_precision_policy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        output_dtype=output_dtype,
        mp_policy=mp_policy,
    )

    fork_devs = (
        [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    )
    with torch.random.fork_rng(devices=fork_devs):
        torch.manual_seed(int(seed))
        with set_default_dtype(default_dtype), torch.device(device):
            model = model_cls(**init_params)

    from fastvideo.platforms import current_platform

    if not current_platform.is_mps():
        eff_pin = pin_cpu_memory and is_pin_memory_available()
        mesh = _create_hsdp_mesh(hsdp_replicate_dim, hsdp_shard_dim, cpu_ctx_for_npu=False)
        shard_model(
            model,
            cpu_offload=cpu_offload,
            reshard_after_forward=True,
            mp_policy=mp_policy,
            mesh=mesh,
            fsdp_shard_conditions=model._fsdp_shard_conditions,
            pin_cpu_memory=eff_pin,
        )

    for p in model.parameters():
        p.requires_grad = False
    return model


def _regional_compile_unsupported_reason(
    init_params: dict[str, Any],
    *,
    model: nn.Module | None = None,
    training: bool = False,
    vsa_tile_size: int | None = None,
) -> str | None:
    try:
        from fastvideo.attention.layer import _attention_compile_explicitly_disabled
    except Exception:
        pass
    else:
        if _attention_compile_explicitly_disabled():
            return (
                "FASTVIDEO_DISABLE_ATTENTION_COMPILE=1 keeps attention "
                "forwards out of compiled graphs via torch.compiler."
                "disable, which fullgraph regional compile cannot trace; "
                "this model stays eager"
            )

    backends: set[str] = set()
    if model is not None:
        from fastvideo.attention.layer import DistributedAttention, LocalAttention

        for sub in model.modules():
            if isinstance(sub, (DistributedAttention, LocalAttention)):
                bname = getattr(getattr(sub, "backend", None), "name", "")
                if bname:
                    backends.add(bname)
    if not backends:
        resolved = getattr(init_params.get("config"), "_resolved_attention_backend", None)
        bname = getattr(resolved, "name", "")
        if bname:
            backends.add(bname)

    if training and "FLASH_ATTN" in backends:
        try:
            from fastvideo.attention.utils.flash_attn_default import fa_version
        except Exception:
            pass
        else:
            if fa_version == "3":
                return (
                    "model uses FLASH_ATTN with flash-attn 3, "
                    "whose grad-enabled path graph-breaks (incompatible with "
                    "fullgraph regional compile); use FA2, FA4 (FASTVIDEO_FA4=1), "
                    "or TORCH_SDPA for compiled training"
                )
    if "VIDEO_SPARSE_ATTN_H3" in backends:
        if training:
            return "VIDEO_SPARSE_ATTN_H3 regional compile is supported only for inference; compiled training stays eager"
        if envs.FASTVIDEO_H3_VSA_PROBE.get():
            return (
                "FASTVIDEO_H3_VSA_PROBE records tensors and files from the VSA-H3 attention body, which "
                "regional fullgraph compile cannot capture; this model stays eager"
            )
        if not envs.FASTVIDEO_VSA_PTX_BLACKWELL.get():
            return (
                "VIDEO_SPARSE_ATTN_H3 regional compile requires the compile-safe ptx_blackwell route "
                "(FASTVIDEO_VSA_PTX_BLACKWELL=1); Triton/CuTe VSA stays eager"
            )
        if vsa_tile_size != 64:
            return (
                "VIDEO_SPARSE_ATTN_H3 regional compile requires VSA_tile_size=64; "
                f"got {vsa_tile_size!r}, so tile-256/CuTe VSA stays eager"
            )
    if "VIDEO_SPARSE_ATTN" in backends:
        return (
            "attention backend resolved to VIDEO_SPARSE_ATTN, whose Triton "
            "kernels, sequence-parallel collectives, and sync metadata "
            "guard graph-break (incompatible with fullgraph regional "
            "compile); this model stays eager"
        )
    return None


def _enable_regional_attention_compile(model: nn.Module) -> int:
    from fastvideo.attention.layer import DistributedAttention

    count = 0
    for sub in model.modules():
        if isinstance(sub, DistributedAttention):
            sub._set_compile_forward_enabled(True)
            count += 1
    return count


def _compile_model_regions(
    model: nn.Module,
    compile_kwargs: dict[str, Any],
    *,
    isolate_regions: bool = False,
) -> int:
    conditions = getattr(model, "_compile_conditions", None)
    if not conditions:
        raise ValueError(f"{type(model).__name__} does not declare _compile_conditions")
    if compile_kwargs.get("fullgraph", True) is not True:
        raise ValueError("Regional compile requires fullgraph=True")
    if "mode" in compile_kwargs:
        raise ValueError(
            "Regional compile sets inductor options (emulate_precision_casts) and cannot be combined "
            "with torch_compile_kwargs['mode']. Remove 'mode' or express its effect via "
            "torch_compile_kwargs['options']."
        )

    opts = {"emulate_precision_casts": True, **(compile_kwargs.get("options") or {})}
    eff_kwargs = {**compile_kwargs, "fullgraph": True, "options": opts}
    compiled = 0
    for name, sub in list(model.named_modules()):
        if not name or not any(cond(name, sub) for cond in conditions):
            continue
        target = getattr(sub, "_checkpoint_wrapped_module", sub)
        fn = target.forward
        if isolate_regions:
            raw_fn = fn.__func__
            cloned = FunctionType(
                raw_fn.__code__.replace(co_name=f"{raw_fn.__name__}_{name}"),
                raw_fn.__globals__,
                raw_fn.__name__,
                raw_fn.__defaults__,
                raw_fn.__closure__,
            )
            cloned.__kwdefaults__ = raw_fn.__kwdefaults__
            fn = MethodType(cloned, fn.__self__)
        target.forward = torch.compile(fn, **eff_kwargs)
        compiled += 1

    if compiled == 0:
        raise ValueError(f"No submodules in {type(model).__name__} matched _compile_conditions")
    from fastvideo.fastvideo_args import DIT_COMPILE_CUDAGRAPHS_ATTR, compile_kwargs_record_cudagraphs

    setattr(model, DIT_COMPILE_CUDAGRAPHS_ATTR, compile_kwargs_record_cudagraphs(eff_kwargs))
    logger.info(
        "Enabled regional torch.compile for %d submodules in %s after FSDP setup with kwargs=%s",
        compiled,
        type(model).__name__,
        eff_kwargs,
    )
    return compiled


def shard_model(
    model,
    *,
    cpu_offload: bool,
    reshard_after_forward: bool = True,
    mp_policy: MixedPrecisionPolicy | None = MixedPrecisionPolicy(),  # noqa: B008
    mesh: DeviceMesh | None = None,
    fsdp_shard_conditions: list[Callable[[str, nn.Module], bool]] = [],  # noqa: B006
    pin_cpu_memory: bool = True,
) -> None:
    if not fsdp_shard_conditions:
        logger.warning("No FSDP shard conditions provided; nothing will be sharded.")
        return

    use_autowrap = envs.FASTVIDEO_FSDP2_AUTOWRAP.get()
    min_params = envs.FASTVIDEO_FSDP2_MIN_PARAMS.get() if use_autowrap else 0
    if use_autowrap:
        logger.info("Using size-based filtering with threshold: %.2fM", min_params / 1e6)

    fp32_groups, ignored = _mixed_precision_module_groups(model, getattr(mp_policy, "param_dtype", None))
    all_mods = list(model.named_modules())
    fp32_ids = {id(m) for _, m in fp32_groups}
    fp32_params = {p for _, m in fp32_groups for p in m.parameters()}
    ignored_by_mod = {id(m): ignored.intersection(m.parameters()) for _, m in all_mods}

    base_kwargs: dict[str, Any] = {
        "reshard_after_forward": reshard_after_forward,
        "mesh": mesh,
        "mp_policy": mp_policy,
    }
    if cpu_offload:
        base_kwargs["offload_policy"] = CPUOffloadPolicy(pin_memory=pin_cpu_memory)

    sharded_count = 0
    for name, mod in reversed(all_mods):
        if not any(cond(name, mod) for cond in fsdp_shard_conditions):
            continue
        if id(mod) in fp32_ids:
            continue
        if fp32_params.intersection(mod.parameters()):
            raise ValueError(f"FSDP shard condition for {name!r} contains a declared FP32 compute group")
        if use_autowrap:
            n_params = sum(p.numel() for p in mod.parameters(recurse=True))
            if n_params < min_params:
                logger.info("Skipping module %s (%.2fM params < %.2fM threshold)", name, n_params / 1e6, min_params / 1e6)
                continue
            logger.info("Sharding module %s (%.2fM params)", name, n_params / 1e6)
        local_ignored = ignored_by_mod[id(mod)]
        call_kwargs = {**base_kwargs, "ignored_params": local_ignored} if local_ignored else base_kwargs
        fully_shard(mod, **call_kwargs)
        sharded_count += 1

    if not use_autowrap and sharded_count == 0:
        raise ValueError("No layer modules were sharded. Please check if shard conditions are working as expected.")

    if fp32_groups:
        fp32_kwargs = {
            **base_kwargs,
            "mp_policy": MixedPrecisionPolicy(
                param_dtype=torch.float32,
                reduce_dtype=mp_policy.reduce_dtype,
                output_dtype=mp_policy.output_dtype,
                cast_forward_inputs=mp_policy.cast_forward_inputs,
            ),
        }
        for _, mod in fp32_groups:
            fully_shard(mod, **fp32_kwargs)
        logger.info("Sharded FP32 compute modules: %s", [name for name, _ in fp32_groups])

    root_kwargs = {**base_kwargs, "ignored_params": ignored} if ignored else base_kwargs
    fully_shard(model, **root_kwargs)


def _drop_state_dict_parameter(model: nn.Module, param_name: str) -> None:
    parent_name, _, attr = param_name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    parent.register_parameter(attr, None)


def _place_tensor_like_meta(
    tensor: torch.Tensor,
    meta_param: torch.Tensor,
    device: torch.device,
    cpu_offload: bool,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    on_dev = tensor.to(device=device) if dtype is None else tensor.to(device=device, dtype=dtype)
    if not hasattr(meta_param, "device_mesh"):
        return on_dev
    sharded = distribute_tensor(on_dev, meta_param.device_mesh, meta_param.placements)
    return sharded.cpu() if cpu_offload else sharded


def load_model_from_full_model_state_dict(
    model: FSDPModule | torch.nn.Module,
    full_sd_iterator: Generator[tuple[str, torch.Tensor], None, None],
    device: torch.device,
    param_dtype: torch.dtype,
    strict: bool = False,
    cpu_offload: bool = False,
    param_names_mapping: Callable[[str], tuple[str, Any, Any]] | None = None,
    training_mode: bool = True,
    dense_lora_patch: DenseLoRAPatch | None = None,
    skip_param_names: set[str] | None = None,
) -> _IncompatibleKeys:
    meta_sd = model.state_dict()
    named_params = {_strip_checkpoint_wrapper_prefix(k): v for k, v in model.named_parameters()}
    named_bufs = {_strip_checkpoint_wrapper_prefix(k): v for k, v in model.named_buffers()}

    mapper = param_names_mapping or (lambda n: (n, None, None))
    custom_sd, reverse_map = hf_to_custom_state_dict(full_sd_iterator, mapper, skip_names=skip_param_names)
    preprocess_fn = getattr(model, "preprocess_loaded_weight", None)
    if training_mode and callable(preprocess_fn):
        custom_sd = {k: preprocess_fn(k, v) for k, v in custom_sd.items()}

    aliases = getattr(model, "_fastvideo_checkpoint_key_aliases", {})
    for orig_key, new_key in aliases.items():
        if orig_key not in custom_sd:
            continue
        if new_key in custom_sd:
            raise ValueError(f"Checkpoint transform maps multiple tensors to {new_key!r}")
        custom_sd[new_key] = custom_sd.pop(orig_key)
        reverse_map[new_key] = reverse_map.pop(orig_key)

    dtype_selector = getattr(model, "_get_parameter_dtype", None)
    sharded_sd: dict[str, torch.Tensor] = {}

    # Pop entries as we go to drop references to source storage early.
    for pname in list(custom_sd):
        full_t = custom_sd.pop(pname)
        if skip_param_names and pname in skip_param_names:
            continue
        if "::" in pname:
            logger.warning("Skipping packed NVFP4 export key mixed into dense shards: %s", pname)
            continue
        meta_param = meta_sd.get(pname)
        if meta_param is None:
            if pname.endswith("_extra_state"):
                logger.warning("Skipping non-parameter checkpoint key: %s", pname)
                continue
            if not strict:
                logger.warning("Skipping unexpected checkpoint key (not present in model): %s", pname)
                continue
            raise ValueError(
                f"Parameter {pname} not found in custom model state dict. The hf to custom mapping may be incorrect."
            )

        dst_dtype = dtype_selector(pname, param_dtype) if callable(dtype_selector) else param_dtype
        if dense_lora_patch is not None:
            full_t = dense_lora_patch.apply_to(pname, full_t)

        if not hasattr(meta_param, "device_mesh"):
            full_t = full_t.to(device=device, dtype=dst_dtype)
            orig_param = named_params.get(pname)
            loader = getattr(orig_param, "weight_loader", None)
            if orig_param is not None and callable(loader) and tuple(orig_param.shape) != tuple(full_t.shape):
                loaded_p = nn.Parameter(
                    torch.empty(tuple(orig_param.shape), device=device, dtype=dst_dtype),
                    requires_grad=False,
                )
                for ak, av in vars(orig_param).items():
                    setattr(loaded_p, ak, av)
                loader(loaded_p, full_t)
                placed = loaded_p.data
            else:
                placed = full_t
        else:
            placed = _place_tensor_like_meta(full_t, meta_param, device, cpu_offload, dtype=dst_dtype)

        sharded_sd[pname] = placed if pname in named_bufs else nn.Parameter(placed)

    model.reverse_param_names_mapping = reverse_map
    unused = set(meta_sd) - set(sharded_sd)
    skipped_unused = (unused & skip_param_names) if skip_param_names else set()
    for skipped_name in skipped_unused:
        _drop_state_dict_parameter(model, skipped_name)
    unused -= skipped_unused
    if skipped_unused:
        logger.info(
            "Deferred %d NVFP4 linear weights to the packed DiT export (%s)",
            len(skipped_unused),
            _summarize_param_names(skipped_unused),
        )

    missing_init_fn = getattr(model, "_fastvideo_missing_parameter_initializer", None)
    from_adapter: set[str] = set()
    from_model: set[str] = set()
    zero_inited: set[str] = set()

    for pname in sorted(unused):
        meta_param = meta_sd.get(pname)
        if meta_param is None:
            raise RuntimeError(f"Missing meta state for unloaded parameter {pname!r}")
        dst_dtype = dtype_selector(pname, param_dtype) if callable(dtype_selector) else param_dtype

        adapter_val = dense_lora_patch.replacement_for(pname) if dense_lora_patch is not None else None
        init_val = adapter_val
        if init_val is not None:
            from_adapter.add(pname)
        elif callable(missing_init_fn):
            init_val = missing_init_fn(pname, meta_param.shape, dst_dtype)
            if init_val is not None:
                from_model.add(pname)

        if init_val is None:
            if not any(pat in pname for pat in _ALLOWED_NEW_PARAM_PATTERNS):
                logger.error("Unsupported new parameter: %s. Allowed patterns: %s", pname, _ALLOWED_NEW_PARAM_PATTERNS)
                raise ValueError(
                    f"New parameter '{pname}' is not supported. "
                    f"Currently only parameters containing {_ALLOWED_NEW_PARAM_PATTERNS} are allowed."
                )
            init_val = torch.zeros(tuple(meta_param.shape), device="cpu", dtype=dst_dtype)
            zero_inited.add(pname)
        else:
            if tuple(init_val.shape) != tuple(meta_param.shape):
                if adapter_val is not None:
                    raise ValueError(
                        f"LoRA replacement for {pname} has shape {tuple(init_val.shape)}, "
                        f"but the parameter is {tuple(meta_param.shape)}"
                    )
                raise ValueError(
                    f"Initializer returned shape {tuple(init_val.shape)} for {pname!r}; "
                    f"expected {tuple(meta_param.shape)}"
                )
            init_val = init_val.to(dtype=dst_dtype)

        placed = _place_tensor_like_meta(init_val, meta_param, device, cpu_offload)
        sharded_sd[pname] = nn.Parameter(placed)

    if from_adapter:
        logger.info(
            "Parameters absent from the checkpoint and supplied by the LoRA adapter: %d (%s)",
            len(from_adapter),
            _summarize_param_names(from_adapter),
        )
    if from_model:
        logger.info(
            "Parameters absent from the checkpoint and supplied by the model initializer: %d (%s)",
            len(from_model),
            _summarize_param_names(from_model),
        )
    if zero_inited:
        logger.warning(
            "Found unloaded parameters in meta state dict, zero-initializing: %d (%s)",
            len(zero_inited),
            _summarize_param_names(zero_inited),
        )
    if dense_lora_patch is not None:
        dense_lora_patch.report_unapplied()

    return model.load_state_dict(sharded_sd, strict=strict, assign=True)
