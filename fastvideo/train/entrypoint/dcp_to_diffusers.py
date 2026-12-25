# SPDX-License-Identifier: Apache-2.0
"""Convert a DCP training checkpoint to a diffusers-style model directory.

The converter can reshard a distributed checkpoint onto one GPU, but exporting
a full model is a high-memory operation: rank 0 temporarily owns both the live
model and its gathered CPU state.  Use a machine with enough CPU or unified
memory for both copies plus runtime overhead.

Usage (no torchrun needed, ``torchrun --nproc_per_node=1`` also works)::

    python -m fastvideo.train.entrypoint.dcp_to_diffusers \
        --checkpoint /path/to/checkpoint-1000 \
        --output-dir /path/to/diffusers_output

The checkpoint must contain ``metadata.json`` (written by
``CheckpointManager``).  If the checkpoint predates metadata
support, pass ``--config`` explicitly to provide the training
YAML.

Model plugins select the physical component name (for example H3 Ref2VA uses
``transformer_ref``). Training LoRA wrappers are exported as merged native
weights because the public inference pipeline cannot consume those wrappers or
a standalone H3 adapter.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import fastvideo.envs as envs
from fastvideo.logger import init_logger

logger = init_logger(__name__)

_CHECKPOINT_WRAPPER_SEGMENT = "_checkpoint_wrapped_module"
_EXPORT_MAX_SHARD_SIZE = "5GB"
_STALE_WEIGHT_PATTERNS = ("*.safetensors", "*.safetensors.index.json", "diffusion_pytorch_model*.bin",
                          "diffusion_pytorch_model.bin.index.json")


def _canonical_state_prefix(module_name: str) -> str:
    """Map a module traversal name to its checkpoint state-dict prefix.

    PyTorch's ``CheckpointWrapper`` hides its ``_checkpoint_wrapped_module``
    segment from state-dict keys, while ``named_modules()`` still exposes it.
    """
    return ".".join(segment for segment in module_name.split(".") if segment != _CHECKPOINT_WRAPPER_SEGMENT)


def _transformer_component_name(model: Any) -> str:
    """Return the physical Diffusers component owned by a training model."""
    component_name = str(getattr(model, "transformer_module_type", "transformer"))
    if not component_name or component_name in {".", ".."} or os.path.basename(component_name) != component_name:
        raise ValueError(f"Invalid transformer component name: {component_name!r}")
    return component_name


def _native_export_state_dict(
    module: Any,
    state_dict: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str], bool]:
    """Merge training LoRA wrappers into the native transformer key surface.

    H3 inference has no public adapter-loading API, so each adapter is merged
    into ``weight`` and every ``base_layer``/``lora_*`` key removed. The returned
    alias map lets reverse HF-name mapping still consult the checkpoint mapping
    recorded for ``base_layer.weight``.
    """
    import torch

    from fastvideo.layers.lora.linear import BaseLayerWithLoRA

    wrappers: dict[str, BaseLayerWithLoRA] = {}
    for module_name, child in module.named_modules():
        if not module_name or not isinstance(child, BaseLayerWithLoRA):
            continue
        prefix = _canonical_state_prefix(module_name)
        if not prefix:
            raise ValueError(f"LoRA module {module_name!r} has an empty canonical state prefix")
        if prefix in wrappers:
            raise ValueError(f"LoRA modules collide at canonical state prefix {prefix!r}")
        wrappers[prefix] = child

    # Consume the gathered state in place. H3's target projections account for
    # tens of GiB; keeping the original base tensors alive in a second mapping
    # while materializing every merged tensor would nearly duplicate them.
    exported = state_dict
    aliases: dict[str, str] = {}
    for prefix, wrapper in wrappers.items():
        base_weight_key = f"{prefix}.base_layer.weight"
        native_weight_key = f"{prefix}.weight"
        keys = (f"{prefix}.lora_A", f"{prefix}.lora_B", base_weight_key)
        missing = [key for key in keys if key not in exported]
        if missing:
            raise KeyError(f"LoRA export is missing state for {prefix!r}: {missing}")

        lora_a, lora_b, base_weight = (exported.pop(key) for key in keys)
        if not all(isinstance(value, torch.Tensor) for value in (lora_a, lora_b, base_weight)):
            raise TypeError(f"LoRA export expected tensor state for {prefix!r}")
        if wrapper.lora_rank is None or wrapper.lora_rank <= 0:
            raise ValueError(f"LoRA export has invalid rank for {prefix!r}: {wrapper.lora_rank!r}")
        alpha = wrapper.lora_alpha if wrapper.lora_alpha is not None else wrapper.lora_rank
        scale = (float(alpha) / float(wrapper.lora_rank)) * float(wrapper.lora_strength)
        exported[native_weight_key] = torch.addmm(
            base_weight,
            wrapper.slice_lora_b_weights(lora_b.to(base_weight)),
            wrapper.slice_lora_a_weights(lora_a.to(base_weight)),
            alpha=scale,
        )
        aliases[native_weight_key] = base_weight_key

        base_prefix = f"{prefix}.base_layer."
        for key in [name for name in exported if name.startswith(base_prefix)]:
            native_key = f"{prefix}.{key[len(base_prefix):]}"
            if native_key in exported:
                raise ValueError(f"LoRA export key collision at {native_key!r}")
            exported[native_key] = exported.pop(key)
            aliases[native_key] = key

    leftover = [name for name in exported if ".base_layer." in name or name.endswith((".lora_A", ".lora_B"))]
    if leftover:
        raise ValueError(f"LoRA export left wrapper-only keys: {leftover[:10]}")
    return exported, aliases, bool(wrappers)


def _save_diffusers_safetensors(
    tensor_state: dict[str, Any],
    module_dir: Any,
    *,
    max_shard_size: int | str = _EXPORT_MAX_SHARD_SIZE,
) -> list[str]:
    """Write a canonical Diffusers safetensors component, releasing each shard as it is saved."""
    import torch
    from diffusers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFETENSORS_WEIGHTS_NAME
    from huggingface_hub import split_torch_state_dict_into_shards
    from safetensors.torch import save_file

    destination = Path(module_dir)
    split = split_torch_state_dict_into_shards(
        tensor_state,
        filename_pattern=SAFETENSORS_WEIGHTS_NAME.replace(".safetensors", "{suffix}.safetensors"),
        max_shard_size=max_shard_size,
    )
    written: list[str] = []
    for filename, tensor_names in split.filename_to_tensors.items():
        shard: dict[str, torch.Tensor] = {}
        for name in tensor_names:
            value = tensor_state.pop(name)
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"Expected tensor for {name!r}, got {type(value).__name__}")
            shard[name] = value
        save_file(shard, str(destination / filename))
        written.append(filename)
        del shard

    if tensor_state:
        raise RuntimeError(f"Safetensors shard plan left unsaved keys: {list(tensor_state)[:10]}")
    if split.is_sharded:
        index = {"metadata": split.metadata, "weight_map": split.tensor_to_filename}
        (destination / SAFE_WEIGHTS_INDEX_NAME).write_text(json.dumps(index, indent=2, sort_keys=True) + "\n",
                                                           encoding="utf-8")
        written.append(SAFE_WEIGHTS_INDEX_NAME)
    return written


def _ensure_distributed() -> None:
    """Fill in the env vars ``init_process_group`` needs for world_size=1 when not under ``torchrun``."""
    envs.setdefault_external("RANK", "0")
    envs.setdefault_external("LOCAL_RANK", "0")
    envs.setdefault_external("WORLD_SIZE", "1")
    envs.setdefault_external("MASTER_ADDR", "127.0.0.1")
    envs.setdefault_external("MASTER_PORT", "29500")


def _copy_or_link(src: str, dest: str) -> None:
    # Resolve symlinks ourselves: os.link's follow_symlinks=True
    # default isn't honored on all filesystems (e.g. some
    # network/overlay mounts), which can silently hard-link to
    # the symlink itself instead of its target.
    real_src = os.path.realpath(src)
    try:
        os.link(real_src, dest)
    except OSError:
        shutil.copy2(real_src, dest)


def _hf_named_tensors(module: Any, module_name: str, state: dict[str, Any], aliases: dict[str, str]) -> dict[str, Any]:
    """Convert internal parameter names back to HF format as detached CPU tensors.

    load_model_from_full_model_state_dict stores reverse_param_names_mapping
    (internal_key → hf_key) on the module.  Without this, the exported
    safetensors would have internal keys (e.g. "patch_embedding.proj.bias") and
    the next load would double-map them (e.g. → "patch_embedding.proj.proj.bias").
    """
    import torch

    reverse_mapping: dict = getattr(module, "reverse_param_names_mapping", {})
    tensor_state: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Expected tensor in state_dict for {module_name}.{key}, got {type(value).__name__}")
        reverse_key = aliases.get(key, key)
        if reverse_key not in reverse_mapping and key in reverse_mapping:
            # Plugins that enable LoRA after loading (e.g. Wan) record the
            # mapping under the pre-LoRA name, not ``base_layer.weight``.
            reverse_key = key
        if reverse_key in reverse_mapping:
            hf_key, merge_index, _ = reverse_mapping[reverse_key]
            if merge_index is None:
                key = hf_key
            else:
                logger.warning(
                    "Skipping reverse-mapping for merged param %s (merge_index=%s); saving under internal key.", key,
                    merge_index)
        tensor_state[key] = value.detach().cpu()
    return tensor_state


# ``transformer/``, ``vae/``, etc. copied from
def _save_role_pretrained(
    *,
    role: str,
    base_model_path: str,
    output_dir: str,
    module_names: list[str] | None = None,
    overwrite: bool = False,
    model: Any,
    inference_contract: dict[str, Any] | None = None,
) -> str:
    """Export a role's modules into a diffusers-style model dir.

    Everything but the exported weights is copied from ``base_model_path``;
    ``inference_contract`` becomes the export's ``fastvideo_inference.json``.
    """
    import torch
    import torch.distributed as dist
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

    from fastvideo.utils import maybe_download_model

    distributed = dist.is_available() and dist.is_initialized()
    is_main = not distributed or int(dist.get_rank()) == 0

    def _barrier() -> None:
        if distributed:
            dist.barrier()

    local_base = Path(maybe_download_model(str(base_model_path))).resolve()
    dst = Path(os.path.expanduser(str(output_dir))).resolve()

    if is_main:
        if dst.exists():
            if not overwrite:
                raise FileExistsError(f"Refusing to overwrite existing directory: {dst}. "
                                      "Pass --overwrite to replace it.")
            shutil.rmtree(dst, ignore_errors=True)
        logger.info("Creating pretrained export dir at %s (base=%s)", dst, local_base)
        shutil.copytree(local_base, dst, symlinks=False, copy_function=_copy_or_link)
    _barrier()

    transformer_component = _transformer_component_name(model)
    use_diffusers_weight_layout = bool(getattr(model, "export_diffusers_weight_layout", False))
    modules: dict[str, torch.nn.Module] = {}
    if model.transformer is not None:
        modules[transformer_component] = model.transformer

    for module_name in sorted(modules) if module_names is None else module_names:
        if module_name not in modules:
            raise KeyError(f"Role {role!r} does not have module {module_name!r}. Available: {sorted(modules)}")
        module = modules[module_name]
        module_dir = dst / module_name
        if not module_dir.is_dir():
            raise FileNotFoundError(f"Export directory missing component dir {module_name!r}: {module_dir}")

        state_dict = get_model_state_dict(module, options=StateDictOptions(full_state_dict=True, cpu_offload=True))

        if is_main:
            for pattern in _STALE_WEIGHT_PATTERNS:
                for path in module_dir.glob(pattern):
                    path.unlink(missing_ok=True)

            native_state, aliases, merged_lora = _native_export_state_dict(module, state_dict)
            tensor_state = _hf_named_tensors(module, module_name, native_state, aliases)
            logger.info("Saving %s weights to %s (%s tensors, max shard %s)", module_name, module_dir,
                        len(tensor_state), _EXPORT_MAX_SHARD_SIZE)
            # ``native_state`` aliases the gathered DCP mapping. Clear that
            # mapping before writing so it does not retain the CPU snapshot.
            native_state.clear()
            if use_diffusers_weight_layout:
                written_weights = _save_diffusers_safetensors(tensor_state, module_dir)
            else:
                # Preserve the global converter's established contract for
                # QAT/KD and other model plugins whose scripts consume this
                # exact path as a transformer override.
                from safetensors.torch import save_file
                written_weights = ["model.safetensors"]
                save_file(tensor_state, str(module_dir / written_weights[0]))
                tensor_state.clear()
            logger.info("Saved %s weight artifacts: %s", module_name, written_weights)

            config_overrides = getattr(module, "inference_config_overrides", None)
            overrides = config_overrides() if callable(config_overrides) else None
            if overrides:
                from fastvideo.train.utils.inference_checkpoint import _apply_config_overrides
                _apply_config_overrides(module_dir / "config.json", overrides)

            metadata = {
                "format_version": 1,
                "role": role,
                "transformer_component": transformer_component,
                "lora": "merged" if merged_lora else "none",
            }
            (dst / "fastvideo_training_export.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n",
                                                                encoding="utf-8")
        _barrier()

    if is_main:
        from fastvideo.train.utils.inference_checkpoint import INFERENCE_CONTRACT_FILE, replace_json_file

        contract_path = dst / INFERENCE_CONTRACT_FILE
        if inference_contract is not None:
            replace_json_file(contract_path, inference_contract)
        elif contract_path.exists() or contract_path.is_symlink():
            # A copied base contract describes the initialization checkpoint,
            # not this export; drop only this export's link to it.
            contract_path.unlink()
    _barrier()

    return str(dst)


def _strict_reload_verify(*, output_dir: str, training_config: Any, module_type: str) -> None:
    """Strictly reload the just-exported transformer so a key-mapping bug fails here, not in a later launch."""
    from fastvideo.train.utils.moduleloader import load_module_from_path

    logger.info("Verifying export: strictly reloading %s from %s", module_type, output_dir)
    load_module_from_path(model_path=output_dir, module_type=module_type, training_config=training_config)
    logger.info("Strict reload verification passed.")


def _resolve_export_checkpoint(checkpoint_dir: str) -> Path:
    """A DCP image directory, including a tagged weights-only one, or a regular checkpoint path."""
    raw_path = Path(os.path.expanduser(checkpoint_dir)).resolve()
    if (raw_path / "dcp" / ".metadata").is_file():
        return raw_path
    from fastvideo.train.utils.checkpoint import _resolve_resume_checkpoint
    return _resolve_resume_checkpoint(checkpoint_dir, output_dir=checkpoint_dir)


def convert(
    *,
    checkpoint_dir: str,
    output_dir: str,
    config_path: str | None = None,
    role: str = "student",
    overwrite: bool = False,
    verify: bool = False,
    base_model_revision: str | None = None,
) -> str:
    """Load a DCP checkpoint, export it as a diffusers model and return the exported path."""
    _ensure_distributed()

    from fastvideo.distributed import maybe_init_distributed_environment_and_model_parallel
    from fastvideo.train.utils.builder import build_from_config
    from fastvideo.train.utils.checkpoint import CheckpointManager
    from fastvideo.train.utils.config import load_run_config

    import torch.distributed.checkpoint as dcp

    resolved = _resolve_export_checkpoint(checkpoint_dir)
    dcp_dir = resolved / "dcp"
    if not dcp_dir.is_dir():
        raise FileNotFoundError(f"Missing dcp/ under {resolved}")
    metadata = CheckpointManager.load_metadata(resolved) if (resolved / "metadata.json").is_file() else {}

    if config_path is not None:
        cfg = load_run_config(config_path)
    else:
        raw_config = metadata.get("config")
        if raw_config is None:
            raise ValueError("Checkpoint metadata.json does not contain 'config'. Pass --config explicitly.")
        cfg = _run_config_from_raw(raw_config)

    tc = cfg.training
    if base_model_revision is not None:
        from fastvideo.configs.pipelines.minimax_h3 import parse_base_model_revision
        parse_base_model_revision(base_model_revision)
        tc.checkpoint.inference_base_model_revision = base_model_revision

    # DCP can reshard onto this one-rank export process, but full-state
    # gathering still requires substantial memory.
    maybe_init_distributed_environment_and_model_parallel(tp_size=1, sp_size=1)
    for field in ("tp_size", "sp_size", "num_gpus", "hsdp_replicate_dim", "hsdp_shard_dim"):
        setattr(tc.distributed, field, 1)

    _, method, _, _ = build_from_config(cfg)

    states = method.checkpoint_state()
    if metadata.get("weights_only", False):
        states = {key: value for key, value in states.items() if key.startswith("roles.")}
    logger.info("Loading DCP checkpoint from %s", resolved)
    dcp.load(states, checkpoint_id=str(dcp_dir))

    model = method._role_models[role]
    base_model_path = str(tc.model_path)
    if not base_model_path:
        raise ValueError("Cannot determine base_model_path from config. Ensure models.student.init_from is set.")

    logger.info("Exporting role=%s to %s (base=%s)", role, output_dir, base_model_path)
    transformer_component = _transformer_component_name(model)
    contract_hook = getattr(method, "inference_checkpoint_contract", None)
    result = _save_role_pretrained(
        role=role,
        base_model_path=base_model_path,
        output_dir=output_dir,
        overwrite=overwrite,
        model=model,
        inference_contract=contract_hook(role) if callable(contract_hook) else None,
    )
    logger.info("Export complete: %s", result)

    if verify:
        # Do not keep the live FSDP training graph and DCP state mapping alive
        # while loading a second full transformer for strict verification.
        del states, model, method
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _strict_reload_verify(output_dir=result, training_config=tc, module_type=transformer_component)

    return result


def _run_config_from_raw(raw: dict[str, Any]) -> Any:
    """Mirror ``load_run_config`` for an already-parsed dict (from metadata.json)."""
    from fastvideo.train.utils.config import (
        RunConfig,
        _build_training_config,
        _parse_pipeline_config,
        _require_mapping,
        _require_str,
    )

    models: dict[str, dict[str, Any]] = {}
    for role_key, model_cfg in _require_mapping(raw.get("models"), where="models").items():
        role = _require_str(role_key, where="models.<role>")
        models[role] = dict(_require_mapping(model_cfg, where=f"models.{role}"))
    method = dict(_require_mapping(raw.get("method"), where="method"))
    callbacks = raw.get("callbacks")
    callbacks = {} if callbacks is None else _require_mapping(callbacks, where="callbacks")
    pipeline_config = _parse_pipeline_config(raw, models=models)
    training = _build_training_config(dict(_require_mapping(raw.get("training"), where="training")),
                                      models=models,
                                      pipeline_config=pipeline_config)
    return RunConfig(models=models, method=method, training=training, callbacks=callbacks, raw=raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a DCP training checkpoint to a diffusers-style model "
                                     "directory. DCP can reshard onto one GPU, but full-model export requires memory "
                                     "for the live model and a gathered CPU state.")
    parser.add_argument("--checkpoint",
                        type=str,
                        required=True,
                        help="Path to checkpoint-<step> dir, its dcp/ subdir, or an output_dir (auto-picks latest).")
    parser.add_argument("--output-dir", type=str, required=True, help="Destination for the diffusers model.")
    parser.add_argument("--config",
                        type=str,
                        default=None,
                        help="Training YAML config. If omitted, read from checkpoint metadata.json.")
    parser.add_argument("--role", type=str, default="student", help="Role to export (default: student).")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output-dir if it exists.")
    parser.add_argument("--verify",
                        action="store_true",
                        help="After exporting, strictly reload the transformer from the exported directory to catch "
                        "key-mapping bugs immediately.")
    parser.add_argument("--base-model-revision",
                        type=str,
                        default=None,
                        help="hf://<repo id>@<revision> of the base MiniMax-H3 snapshot that a FastH3 PDD student "
                        "export's fastvideo_inference.json names; overrides "
                        "training.checkpoint.inference_base_model_revision.")
    args = parser.parse_args(sys.argv[1:])

    convert(
        checkpoint_dir=args.checkpoint,
        output_dir=args.output_dir,
        config_path=args.config,
        role=args.role,
        overwrite=args.overwrite,
        verify=args.verify,
        base_model_revision=args.base_model_revision,
    )


if __name__ == "__main__":
    main()
