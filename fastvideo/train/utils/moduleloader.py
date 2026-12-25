# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
from collections.abc import Callable
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

import torch

from fastvideo.attention.selector import _component_attention_backend_scope, coerce_attn_backend
from fastvideo.configs.pipelines.base import PipelineConfig
from fastvideo.fastvideo_args import ExecutionMode, TrainingArgs
from fastvideo.models.loader.component_loader import PipelineComponentLoader
from fastvideo.platforms import AttentionBackendEnum
from fastvideo.utils import maybe_download_model, verify_model_config_and_directory

if TYPE_CHECKING:
    from fastvideo.train.utils.training_config import TrainingConfig

_TRANSFORMER_COMPONENTS = frozenset({"transformer", "transformer_ref"})


# The TrainingArgs builders below are the only place that creates FastVideoArgs.
def _make_training_args(tc: TrainingConfig, *, model_path: str) -> TrainingArgs:
    """Build a TrainingArgs for PipelineComponentLoader."""
    pipeline_config = tc.pipeline_config or PipelineConfig()
    # TransformerLoader.load() takes its default_dtype (e.g. fp32 master
    # weights for training) from the pipeline config.
    if tc.dit_precision and tc.dit_precision != pipeline_config.dit_precision:
        pipeline_config.dit_precision = tc.dit_precision
    return TrainingArgs(
        model_path=model_path,
        mode=ExecutionMode.DISTILLATION,
        inference_mode=False,
        pipeline_config=pipeline_config,
        num_gpus=tc.distributed.num_gpus,
        tp_size=tc.distributed.tp_size,
        sp_size=tc.distributed.sp_size,
        hsdp_replicate_dim=tc.distributed.hsdp_replicate_dim,
        hsdp_shard_dim=tc.distributed.hsdp_shard_dim,
        pin_cpu_memory=tc.distributed.pin_cpu_memory,
        dit_cpu_offload=False,
        dit_layerwise_offload=False,
        vae_cpu_offload=False,
        text_encoder_cpu_offload=False,
        image_encoder_cpu_offload=False,
        use_fsdp_inference=False,
        enable_torch_compile=tc.model.enable_torch_compile,
        # Modular stack opts into regional fullgraph compile; the legacy
        # stack keeps whole-model torch.compile semantics (default False).
        regional_compile=True,
        torch_compile_kwargs=tc.model.torch_compile_kwargs,
    )


def make_inference_args(tc: TrainingConfig, *, model_path: str) -> TrainingArgs:
    """Build a TrainingArgs for inference (validation / pipelines)."""
    args = _make_training_args(tc, model_path=model_path)
    args.inference_mode = True
    args.mode = ExecutionMode.INFERENCE
    # The live training transformer must remain on its FSDP device after validation.
    args.dit_cpu_offload = False
    args.VSA_sparsity = tc.vsa_sparsity
    args.VSA_tile_size = tc.vsa_tile_size
    return args


def load_module_from_path(
    *,
    model_path: str,
    module_type: str,
    training_config: TrainingConfig,
    disable_custom_init_weights: bool = False,
    override_transformer_cls_name: str | None = None,
    transformer_override_safetensor: str | None = None,
    attention_backend: AttentionBackendEnum | str | None = None,
    pre_fsdp_model_transform: Callable[[torch.nn.Module], None] | None = None,
    pre_fsdp_transform: Callable[[torch.nn.Module], torch.nn.Module] | None = None,
) -> torch.nn.Module:
    """Load one pipeline component with its role-scoped attention policy."""
    fastvideo_args: Any = _make_training_args(training_config, model_path=model_path)
    local_model_path = maybe_download_model(model_path)
    config = verify_model_config_and_directory(local_model_path)

    if module_type not in config:
        raise ValueError(f"Module {module_type!r} not found in config at {local_model_path}")
    module_info = config[module_type]
    if module_info is None:
        raise ValueError(f"Module {module_type!r} has null value in config at {local_model_path}")
    # Entries can append modular-manifest metadata; the provider and
    # architecture remain the first two fields.
    transformers_or_diffusers, _architecture = module_info[:2]

    # fastvideo_args is freshly built above and never escapes this function,
    # so overrides are plain assignments — nothing to save or restore.
    if override_transformer_cls_name is not None:
        fastvideo_args.override_transformer_cls_name = str(override_transformer_cls_name)
    if transformer_override_safetensor:
        fastvideo_args.init_weights_from_safetensors = str(transformer_override_safetensor)
    if pre_fsdp_model_transform is not None:
        if module_type not in _TRANSFORMER_COMPONENTS:
            raise ValueError("pre_fsdp_model_transform can only be used for transformer components")
        fastvideo_args._pre_fsdp_model_transform = pre_fsdp_model_transform
    if pre_fsdp_transform is not None:
        if module_type != "transformer":
            raise ValueError("pre_fsdp_transform can only be set when loading "
                             f"a transformer, got module_type={module_type!r}")
        fastvideo_args._pre_fsdp_transform = pre_fsdp_transform
    if attention_backend is not None and module_type not in _TRANSFORMER_COMPONENTS:
        raise ValueError("attention_backend can only be set when loading "
                         f"a transformer, got module_type={module_type!r}")

    # Attention layers bind their backend during construction, so the request is
    # a process-local, exception-safe scope around this one load: student,
    # teacher, and critic can use independent backends in one process. The scope
    # is part of the selector's cache key (no global mutation, no cache flushes
    # between roles).
    backend = coerce_attn_backend(attention_backend)
    attention_context = (nullcontext()
                         if backend is None else _component_attention_backend_scope(backend, component=module_type))
    if disable_custom_init_weights:
        fastvideo_args._loading_teacher_critic_model = True
    with attention_context:
        module = PipelineComponentLoader.load_module(
            module_name=module_type,
            component_model_path=os.path.join(local_model_path, module_type),
            transformers_or_diffusers=transformers_or_diffusers,
            fastvideo_args=fastvideo_args,
        )

    if not isinstance(module, torch.nn.Module):
        raise TypeError(f"Loaded {module_type!r} is not a torch.nn.Module: {type(module)}")
    return module
