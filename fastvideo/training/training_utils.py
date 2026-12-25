# SPDX-License-Identifier: Apache-2.0
import json
import math
import os
import time
from collections.abc import Callable, Iterator
from enum import Enum
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from safetensors.torch import save_file
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

from fastvideo.logger import init_logger
from fastvideo.training.checkpointing_utils import (ModelWrapper, OptimizerWrapper, RandomStateWrapper,
                                                    SchedulerWrapper)

logger = init_logger(__name__)

_HAS_ERRORED_CLIP_GRAD_NORM_WHILE_HANDLING_FAILING_DTENSOR_CASES = False


def canonical_param_name(name: str) -> str:
    """Drop activation-checkpoint wrapper segments so names match ``state_dict()`` keys.

    ``named_parameters()`` keeps the ``_checkpoint_wrapped_module`` segment of every
    wrapped submodule, so the same weight gets a different name under each
    checkpointing policy.
    """
    return name.replace("._checkpoint_wrapped_module.", ".")


def gather_state_dict_on_cpu_rank0(model, device: torch.device | None = None) -> dict[str, Any]:
    """Gather the full trainable parameters; collective, only rank 0 gets a non-empty dict."""
    rank = dist.get_rank()
    cpu_state_dict = {}
    sharded_sd = model.state_dict()
    trainable = {canonical_param_name(k) for k, v in model.named_parameters() if v.requires_grad}
    for param_name, param in sharded_sd.items():
        if param_name not in trainable:
            continue
        if device is not None and not param.is_cpu:
            param = param.to(device)
        if hasattr(param, "_local_tensor"):  # DTensor
            param = param.full_tensor()
        if rank == 0:
            cpu_state_dict[param_name] = param.cpu()
    return cpu_state_dict


def compute_density_for_timestep_sampling(
    weighting_scheme: str,
    batch_size: int,
    generator: torch.Generator,
    device: torch.device | str = "cpu",
    logit_mean: float | None = None,
    logit_std: float | None = None,
    mode_scale: float | None = None,
):
    """
    Compute the density for sampling the timesteps when doing SD3 training.

    Courtesy: This was contributed by Rafie Walker in https://github.com/huggingface/diffusers/pull/8528.

    SD3 paper reference: https://arxiv.org/abs/2403.03206v1.
    """
    if weighting_scheme == "logit_normal":
        # See 3.1 in the SD3 paper ($rf/lognorm(0.00,1.00)$).
        u = torch.normal(mean=logit_mean, std=logit_std, size=(batch_size, ), device=device, generator=generator)
        return torch.nn.functional.sigmoid(u)
    u = torch.rand(size=(batch_size, ), device=device, generator=generator)
    if weighting_scheme == "mode":
        u = 1 - u - mode_scale * (torch.cos(math.pi * u / 2)**2 - 1 + u)
    return u


def get_sigmas(noise_scheduler, device, timesteps, n_dim=4, dtype=torch.float32) -> torch.Tensor:
    sigmas = noise_scheduler.sigmas.to(device=device, dtype=dtype)
    schedule_timesteps = noise_scheduler.timesteps.to(device)
    step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps.to(device)]
    sigma = sigmas[step_indices].flatten()
    while len(sigma.shape) < n_dim:
        sigma = sigma.unsqueeze(-1)
    return sigma


def _dcp_states(model, optimizer, dataloader, scheduler, **extra) -> dict[str, Any]:
    states = {"model": ModelWrapper(model), **extra}
    if optimizer is not None:
        states["optimizer"] = OptimizerWrapper(model, optimizer)
    if dataloader is not None:
        states["dataloader"] = dataloader
    if scheduler is not None:
        states["scheduler"] = SchedulerWrapper(scheduler)
    return states


def _save_dcp(states: dict[str, Any], dcp_dir: str, rank: int, name: str = "") -> None:
    """``name`` only labels the log lines; end it with a space."""
    logger.info("rank: %s, saving %sdistributed checkpoint to %s", rank, name, dcp_dir, local_main_process_only=False)
    begin_time = time.perf_counter()
    dcp.save(states, checkpoint_id=dcp_dir)
    logger.info("rank: %s, %sdistributed checkpoint saved in %.2f seconds",
                rank,
                name,
                time.perf_counter() - begin_time,
                local_main_process_only=False)


def _load_dcp(states: dict[str, Any], dcp_dir: str, rank: int, name: str = "") -> None:
    """``name`` only labels the log lines; end it with a space."""
    logger.info("rank: %s, loading %sdistributed checkpoint from %s",
                rank,
                name,
                dcp_dir,
                local_main_process_only=False)
    begin_time = time.perf_counter()
    dcp.load(states, checkpoint_id=dcp_dir)
    logger.info("rank: %s, %sdistributed checkpoint loaded in %.2f seconds",
                rank,
                name,
                time.perf_counter() - begin_time,
                local_main_process_only=False)


def _save_consolidated(transformer,
                       rank: int,
                       model_dir: str,
                       step,
                       weights_name: str = "",
                       ckpt_name: str = "") -> None:
    """Gather the weights and write them on rank 0 in diffusers format; the names only label the log lines."""
    cpu_state = gather_state_dict_on_cpu_rank0(transformer, device=None)
    if rank != 0:
        return
    os.makedirs(model_dir, exist_ok=True)
    weight_path = os.path.join(model_dir, "diffusion_pytorch_model.safetensors")
    logger.info("rank: %s, saving consolidated %scheckpoint to %s",
                rank,
                weights_name,
                weight_path,
                local_main_process_only=False)
    save_file(custom_to_hf_state_dict(cpu_state, transformer.reverse_param_names_mapping), weight_path)
    logger.info("rank: %s, consolidated %scheckpoint saved to %s",
                rank,
                weights_name,
                weight_path,
                local_main_process_only=False)

    config_dict = transformer.hf_config
    config_dict.pop("dtype", None)  # TODO
    with open(os.path.join(model_dir, "config.json"), "w") as f:
        json.dump(config_dict, f, indent=4)
    logger.info("--> %scheckpoint saved at step %s to %s", ckpt_name, step, weight_path)


def save_checkpoint(transformer,
                    rank,
                    output_dir,
                    step,
                    optimizer=None,
                    dataloader=None,
                    scheduler=None,
                    noise_generator=None) -> None:
    """
    Save checkpoint following finetrainer's distributed checkpoint approach.
    Saves both distributed checkpoint and consolidated model weights.
    """
    save_dir = os.path.join(output_dir, f"checkpoint-{step}")
    os.makedirs(save_dir, exist_ok=True)
    states = _dcp_states(transformer,
                         optimizer,
                         dataloader,
                         scheduler,
                         random_state=RandomStateWrapper(noise_generator))
    _save_dcp(states, os.path.join(save_dir, "distributed_checkpoint"), rank)
    _save_consolidated(transformer, rank, os.path.join(save_dir, "transformer"), step)


def _save_generator_ema(ema: Any, module, rank: int, save_dir: str, suffix: str = "") -> None:
    """Persist EMA separately to avoid shape mismatches across ranks.

    - mode="rank0_full": save consolidated EMA only on rank 0
    - mode="local_shard": save per-rank EMA shard for each rank, plus a consolidated file on rank 0
    """
    base_name = f"generator_ema{suffix}"

    def save_full(get_state_dict: Callable[[], dict[str, Any]], message: str) -> None:
        ema_dir = os.path.join(save_dir, "ema")
        os.makedirs(ema_dir, exist_ok=True)
        output_path = os.path.join(ema_dir, f"{base_name}.safetensors")
        save_file(custom_to_hf_state_dict(get_state_dict(), module.reverse_param_names_mapping), output_path)
        logger.info(message, rank, base_name, output_path, local_main_process_only=False)

    try:
        mode = getattr(ema, "mode", None)
        if mode == "rank0_full":
            if rank == 0:
                save_full(ema.state_dict, "rank: %s, saved %s as consolidated EMA safetensors to %s")
        elif mode == "local_shard":
            shard_dir = os.path.join(save_dir, "ema_local_shard")
            os.makedirs(shard_dir, exist_ok=True)
            shard_path = os.path.join(shard_dir, f"{base_name}_rank{rank}.pt")
            torch.save(ema.state_dict(), shard_path)
            logger.info("rank: %s, saved generator%s EMA shard (local_shard) to %s",
                        rank,
                        suffix,
                        shard_path,
                        local_main_process_only=False)
            try:
                # Temporarily apply EMA to the live (sharded) module and gather full CPU state on rank 0
                with ema.apply_to_model(module):
                    full_state = gather_state_dict_on_cpu_rank0(module, device=None)
                if rank == 0:
                    save_full(lambda: full_state,
                              "rank: %s, saved consolidated %s EMA (from local_shard) as safetensors to %s")
            except Exception as e:
                logger.warning("rank: %s, failed consolidating %s EMA (local_shard): %s", rank, base_name, str(e))
    except Exception as e:
        logger.warning("rank: %s, failed saving EMA%s separately: %s", rank, suffix, str(e))


def _load_generator_ema(ema: Any, rank: int, checkpoint_path: str, suffix: str = "") -> None:
    if ema is None:
        return
    try:
        mode = getattr(ema, "mode", None)
        if mode != "local_shard":
            logger.info("rank: %s, generator EMA%s mode %s not supported for resume; skipping", rank, suffix, mode)
            return
        shard_path = os.path.join(checkpoint_path, "ema_local_shard", f"generator_ema{suffix}_rank{rank}.pt")
        if os.path.exists(shard_path):
            ema.load_state_dict(torch.load(shard_path, map_location="cpu"))
            logger.info("rank: %s, generator EMA%s shard (local_shard) loaded from %s", rank, suffix, shard_path)
        else:
            logger.info("rank: %s, generator EMA%s shard file not found at %s; skipping", rank, suffix, shard_path)
    except Exception as e:
        logger.warning("rank: %s, failed to load generator EMA%s: %s", rank, suffix, str(e))


def save_distillation_checkpoint(
        generator_transformer,
        fake_score_transformer,
        rank,
        output_dir,
        step,
        generator_optimizer=None,
        fake_score_optimizer=None,
        dataloader=None,
        generator_scheduler=None,
        fake_score_scheduler=None,
        noise_generator=None,
        generator_ema=None,
        only_save_generator_weight=False,
        # MoE support
        generator_transformer_2=None,
        real_score_transformer_2=None,
        fake_score_transformer_2=None,
        generator_optimizer_2=None,
        fake_score_optimizer_2=None,
        generator_scheduler_2=None,
        fake_score_scheduler_2=None,
        generator_ema_2=None) -> None:
    """
    Save a distributed checkpoint of the generator and fake_score models, the generator EMA, and
    consolidated generator weights for inference. The ``*_2`` arguments are the MoE (Mixture of
    Experts) transformer_2 variants.

    only_save_generator_weight: skip the distributed checkpoint, which is needed to resume training.
    """
    save_dir = os.path.join(output_dir, f"checkpoint-{step}")
    os.makedirs(save_dir, exist_ok=True)

    if only_save_generator_weight:
        logger.info("rank: %s, skipping distributed checkpoint save (only_save_generator_weight=True)",
                    rank,
                    local_main_process_only=False)
    else:
        dcp_root = os.path.join(save_dir, "distributed_checkpoint")
        # real_score is used for inference only, so it has no optimizer or scheduler.
        for name, model, optimizer, scheduler in (
            ("generator", generator_transformer, generator_optimizer, generator_scheduler),
            ("generator_2", generator_transformer_2, generator_optimizer_2, generator_scheduler_2),
            ("critic", fake_score_transformer, fake_score_optimizer, fake_score_scheduler),
            ("critic_2", fake_score_transformer_2, fake_score_optimizer_2, fake_score_scheduler_2),
            ("real_score_2", real_score_transformer_2, None, None),
        ):
            if model is None and name.endswith("_2"):
                continue
            _save_dcp(_dcp_states(model, optimizer, dataloader, scheduler), os.path.join(dcp_root, name), rank,
                      f"{name} ")
        dcp.save({"random_state": RandomStateWrapper(noise_generator)}, checkpoint_id=os.path.join(dcp_root, "shared"))

    _save_generator_ema(generator_ema, generator_transformer, rank, save_dir)
    _save_generator_ema(generator_ema_2, generator_transformer_2, rank, save_dir, "_2")

    _save_consolidated(generator_transformer, rank, os.path.join(save_dir, "generator_inference_transformer"), step,
                       "generator inference ", "distillation ")
    if generator_transformer_2 is not None:
        _save_consolidated(generator_transformer_2, rank, os.path.join(save_dir, "generator_2_inference_transformer"),
                           step, "generator_2 inference ", "generator_2 distillation ")


def load_checkpoint(transformer,
                    rank,
                    checkpoint_path,
                    optimizer=None,
                    dataloader=None,
                    scheduler=None,
                    noise_generator=None) -> int:
    """
    Load checkpoint following finetrainer's distributed checkpoint approach.
    Returns the step number from which training should resume.
    """
    if not os.path.exists(checkpoint_path):
        logger.warning("Checkpoint path %s does not exist", checkpoint_path)
        return 0
    step = int(os.path.basename(os.path.normpath(checkpoint_path)).split('-')[-1])
    if rank == 0:
        logger.info("Loading checkpoint from step %s", step)

    dcp_dir = os.path.join(checkpoint_path, "distributed_checkpoint")
    if not os.path.exists(dcp_dir):
        logger.warning("Distributed checkpoint directory %s does not exist", dcp_dir)
        return 0
    states = _dcp_states(transformer,
                         optimizer,
                         dataloader,
                         scheduler,
                         random_state=RandomStateWrapper(noise_generator))
    _load_dcp(states, dcp_dir, rank)
    logger.info("--> checkpoint loaded from step %s", step)
    return step


def load_distillation_checkpoint(
        generator_transformer,
        fake_score_transformer,
        rank,
        checkpoint_path,
        generator_optimizer=None,
        fake_score_optimizer=None,
        dataloader=None,
        generator_scheduler=None,
        fake_score_scheduler=None,
        noise_generator=None,
        generator_ema=None,
        # MoE support
        generator_transformer_2=None,
        real_score_transformer_2=None,
        fake_score_transformer_2=None,
        generator_optimizer_2=None,
        fake_score_optimizer_2=None,
        generator_scheduler_2=None,
        fake_score_scheduler_2=None,
        generator_ema_2=None) -> int:
    """
    Load a checkpoint written by ``save_distillation_checkpoint``. The ``*_2`` arguments are the MoE
    (Mixture of Experts) transformer_2 variants, skipped when the checkpoint has none.
    Returns the step number from which training should resume.
    """
    if not os.path.exists(checkpoint_path):
        logger.warning("Distillation checkpoint path %s does not exist", checkpoint_path)
        return 0
    step = int(os.path.basename(checkpoint_path).split('-')[-1])
    if rank == 0:
        logger.info("Loading distillation checkpoint from step %s", step)

    dcp_root = os.path.join(checkpoint_path, "distributed_checkpoint")
    for name, model, optimizer, scheduler in (
        ("generator", generator_transformer, generator_optimizer, generator_scheduler),
        ("generator_2", generator_transformer_2, generator_optimizer_2, generator_scheduler_2),
        ("critic", fake_score_transformer, fake_score_optimizer, fake_score_scheduler),
        ("critic_2", fake_score_transformer_2, fake_score_optimizer_2, fake_score_scheduler_2),
        ("real_score_2", real_score_transformer_2, None, None),
    ):
        optional = name.endswith("_2")
        if model is None and optional:
            continue
        dcp_dir = os.path.join(dcp_root, name)
        if os.path.exists(dcp_dir):
            _load_dcp(_dcp_states(model, optimizer, dataloader, scheduler), dcp_dir, rank, f"{name} ")
        elif optional:
            logger.info("rank: %s, %s checkpoint not found, skipping", rank, name)
        else:
            logger.warning("%s distributed checkpoint directory %s does not exist", name.capitalize(), dcp_dir)
            return 0
        if name == "generator":
            _load_generator_ema(generator_ema, rank, checkpoint_path)
            _load_generator_ema(generator_ema_2, rank, checkpoint_path, "_2")

    shared_dcp_dir = os.path.join(dcp_root, "shared")
    if not os.path.exists(shared_dcp_dir):
        logger.warning("Shared random state directory %s does not exist", shared_dcp_dir)
        return 0
    begin_time = time.perf_counter()
    dcp.load({"random_state": RandomStateWrapper(noise_generator)}, checkpoint_id=shared_dcp_dir)
    logger.info("rank: %s, shared random state loaded in %.2f seconds",
                rank,
                time.perf_counter() - begin_time,
                local_main_process_only=False)
    logger.info("--> distillation checkpoint loaded from step %s", step)
    return step


def normalize_dit_input(model_type, latents, vae) -> torch.Tensor:

    def channelwise(stat: torch.Tensor) -> torch.Tensor:
        return stat.view(1, -1, 1, 1, 1).to(device=latents.device)

    if model_type in ("hunyuan_hf", "hunyuan"):
        return latents * vae.config.scaling_factor
    if model_type == "hunyuan15":
        # Parquet latents are raw latent_dist.mode() outputs; inference
        # divides by scaling_factor before decode, so training multiplies.
        return latents * vae.scaling_factor
    if model_type == "wan":
        mean = channelwise(torch.tensor(vae.latents_mean))
        inv_std = channelwise(1.0 / torch.tensor(vae.latents_std))
        return ((latents.float() - mean) * inv_std).to(latents)
    if model_type == "cosmos":
        # Support both diffusers VAE (vae.config.latents_mean)
        # and Cosmos25WanVAE/Adapter (vae._latents_mean buffer).
        cfg = getattr(vae, "config", None)
        if cfg is not None and hasattr(cfg, "latents_mean"):
            mean, std = torch.tensor(cfg.latents_mean), torch.tensor(cfg.latents_std)
        elif hasattr(vae, "_latents_mean"):
            mean, std = vae._latents_mean.flatten(), vae._latents_std.flatten()
        elif hasattr(vae, "latents_mean"):
            mean, std = torch.tensor(vae.latents_mean), torch.tensor(vae.latents_std)
        else:
            raise ValueError("Cannot find latents_mean/latents_std on VAE")
        return ((latents.float() - channelwise(mean)) / channelwise(std)).to(latents)
    raise NotImplementedError(f"model_type {model_type} not supported")


def clip_grad_norm_while_handling_failing_dtensor_cases(
    parameters: torch.Tensor | list[torch.Tensor],
    max_norm: float,
    norm_type: float = 2.0,
    error_if_nonfinite: bool = False,
    foreach: bool | None = None,
    pp_mesh: torch.distributed.device_mesh.DeviceMesh | None = None,
) -> torch.Tensor | None:
    global _HAS_ERRORED_CLIP_GRAD_NORM_WHILE_HANDLING_FAILING_DTENSOR_CASES

    if not _HAS_ERRORED_CLIP_GRAD_NORM_WHILE_HANDLING_FAILING_DTENSOR_CASES:
        try:
            return clip_grad_norm_(parameters, max_norm, norm_type, error_if_nonfinite, foreach, pp_mesh)
        except NotImplementedError as e:
            if "DTensor does not support cross-mesh operation" in str(e):
                # https://github.com/pytorch/pytorch/issues/134212
                logger.warning(
                    "DTensor does not support cross-mesh operation. If you haven't fully tensor-parallelized your "
                    "model, while combining other parallelisms such as FSDP, it could be the reason for this error. "
                    "Gradient clipping will be skipped and gradient norm will not be logged.")
        except Exception as e:
            logger.warning(
                "An error occurred while clipping gradients: %s. Gradient clipping will be skipped and gradient "
                "norm will not be logged.", e)
            _HAS_ERRORED_CLIP_GRAD_NORM_WHILE_HANDLING_FAILING_DTENSOR_CASES = True
    return None


# Copied from https://github.com/pytorch/torchtitan/blob/4a169701555ab9bd6ca3769f9650ae3386b84c6e/torchtitan/utils.py#L362
@torch.no_grad()
def clip_grad_norm_(
    parameters: torch.Tensor | list[torch.Tensor],
    max_norm: float,
    norm_type: float = 2.0,
    error_if_nonfinite: bool = False,
    foreach: bool | None = None,
    pp_mesh: torch.distributed.device_mesh.DeviceMesh | None = None,
) -> torch.Tensor:
    r"""
    Clip the gradient norm of parameters and return their total norm.

    `torch.nn.utils.clip_grad_norm_` only computes gradient norm along DP/FSDP/TP dimensions, not across
    PP stages. See https://github.com/pytorch/torchtitan/issues/596 for details. `pp_mesh` is not supported yet.
    """
    grads = [p.grad for p in parameters if p.grad is not None]

    # TODO(aryan): Wait for next Pytorch release to use `torch.nn.utils.get_total_norm`
    total_norm = _get_total_norm(grads, norm_type, error_if_nonfinite, foreach)

    # If total_norm is a DTensor, the placements must be `torch.distributed._tensor.ops.math_ops._NormPartial`.
    # Reduce it to the total norm in this tensor's process group so .item() returns the correct value.
    # If only using PP, total_norm will be a local tensor.
    if isinstance(total_norm, torch.distributed.tensor.DTensor):
        total_norm = total_norm.full_tensor()

    if pp_mesh is not None:
        raise NotImplementedError("Pipeline parallel is not supported")

    _clip_grads_with_norm_(parameters, max_norm, total_norm, foreach)
    return total_norm


@torch.no_grad()
def _clip_grads_with_norm_(
    parameters: torch.Tensor | list[torch.Tensor],
    max_norm: float,
    total_norm: torch.Tensor,
    foreach: bool | None = None,
) -> None:
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    grads = [p.grad for p in parameters if p.grad is not None]
    max_norm = float(max_norm)
    if len(grads) == 0:
        return

    # Note: multiplying by the clamped coef is redundant when the coef is clamped to 1, but doing so
    # avoids a `if clip_coef < 1:` conditional which can require a CPU <=> device synchronization
    # when the gradients do not reside in CPU memory.
    clip_coef_clamped = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)
    for (device, _), ([device_grads], _) in _group_by_device_and_dtype(grads).items():
        if _use_foreach(device_grads, device, foreach):
            torch._foreach_mul_(device_grads, clip_coef_clamped.to(device))
        else:
            clip_coef_clamped_device = clip_coef_clamped.to(device)
            for g in device_grads:
                g.mul_(clip_coef_clamped_device)


def _get_total_norm(
    tensors: torch.Tensor | list[torch.Tensor],
    norm_type: float = 2.0,
    error_if_nonfinite: bool = False,
    foreach: bool | None = None,
) -> torch.Tensor:
    tensors = [tensors] if isinstance(tensors, torch.Tensor) else list(tensors)
    norm_type = float(norm_type)
    if len(tensors) == 0:
        return torch.tensor(0.0)
    first_device = tensors[0].device

    norms: list[torch.Tensor] = []
    for (device, _), ([device_tensors], _) in _group_by_device_and_dtype(tensors).items():
        local_tensors = [t.to_local() if isinstance(t, torch.distributed.tensor.DTensor) else t for t in device_tensors]
        if _use_foreach(local_tensors, device, foreach):
            norms.extend(torch._foreach_norm(local_tensors, norm_type))
        else:
            norms.extend([torch.linalg.vector_norm(g, norm_type) for g in local_tensors])

    total_norm = torch.linalg.vector_norm(torch.stack([norm.to(first_device) for norm in norms]), norm_type)

    # The per-tensor norms above come from ``to_local()``, so for DTensor grads
    # they describe only this rank's shard. Reduce across the mesh so every
    # rank derives the same clip coefficient: sum the squared norms over sharded
    # dims (each rank holds a disjoint slice) and average them over replicated
    # dims (every rank holds the same values).
    mesh_dims: dict[tuple[int, int], tuple[torch.distributed.device_mesh.DeviceMesh, int, bool]] = {}
    for tensor in tensors:
        if not isinstance(tensor, torch.distributed.tensor.DTensor):
            continue
        for mesh_dim, placement in enumerate(tensor.placements):
            if tensor.device_mesh.size(mesh_dim) <= 1:
                continue
            key = (id(tensor.device_mesh), mesh_dim)
            replicate = isinstance(placement, torch.distributed.tensor.Replicate)
            if key in mesh_dims:
                replicate = mesh_dims[key][2] and replicate
            mesh_dims[key] = (tensor.device_mesh, mesh_dim, replicate)

    if mesh_dims and dist.is_available() and dist.is_initialized():
        if norm_type == math.inf:
            # Max commutes with both reductions: exact across sharded dims
            # (disjoint slices) and idempotent across replicated dims. The
            # sum-of-powers reduction below is only valid for finite norms.
            for mesh, mesh_dim, _ in mesh_dims.values():
                dist.all_reduce(total_norm, op=dist.ReduceOp.MAX, group=mesh.get_group(mesh_dim))
        else:
            accumulated = total_norm.pow(norm_type)
            for mesh, mesh_dim, replicate in mesh_dims.values():
                dist.all_reduce(accumulated, group=mesh.get_group(mesh_dim))
                if replicate:
                    accumulated.div_(mesh.size(mesh_dim))
            total_norm = accumulated.pow(1.0 / norm_type)

    if error_if_nonfinite and torch.logical_or(total_norm.isnan(), total_norm.isinf()):
        raise RuntimeError(f"The total norm of order {norm_type} for gradients from "
                           "`parameters` is non-finite, so it cannot be clipped. To disable "
                           "this error and scale the gradients by the non-finite norm anyway, "
                           "set `error_if_nonfinite=False`")
    return total_norm


@torch.no_grad()
def _group_by_device_and_dtype(tensors: list[torch.Tensor]) -> dict[tuple[torch.device, torch.dtype], Any]:
    return torch._C._group_tensors_by_device_and_dtype([tensors], False)  # type: ignore[no-any-return]


def _use_foreach(tensors: list[torch.Tensor], device: torch.device, foreach: bool | None) -> bool:
    """``foreach=None`` picks the foreach kernels when the device and every tensor type support them."""
    supported = (device.type in ("cuda", "xpu", torch._C._get_privateuse1_backend_name(), "cpu")
                 and not torch.jit.is_scripting())
    if foreach is None:
        return supported and all(t is None or type(t) is torch.Tensor for t in tensors)
    if foreach and not supported:
        raise RuntimeError(f"foreach=True was passed, but can't use the foreach API on {device.type} tensors")
    return foreach


def custom_to_hf_state_dict(state_dict: dict[str, Any] | Iterator[tuple[str, torch.Tensor]],
                            reverse_param_names_mapping: dict[str, tuple[str, int, int]]) -> dict[str, Any]:
    """
    Convert fastvideo's custom model format to diffusers format.

    ``reverse_param_names_mapping`` maps a fastvideo name to (diffusers name, merge index, number of merged
    params). Merged parameters are split along dim 0; names without a mapping are kept as they are.
    """
    assert len(reverse_param_names_mapping) > 0, "reverse_param_names_mapping is empty"
    if isinstance(state_dict, Iterator):
        state_dict = dict(state_dict)
    new_state_dict = {}
    merge_groups: dict[str, list[tuple[str, int, int]]] = {}
    for training_key, (diffusers_key, merge_index, num_params_to_merge) in reverse_param_names_mapping.items():
        if merge_index is not None:
            merge_groups.setdefault(training_key, []).append((diffusers_key, merge_index, num_params_to_merge))

    used_keys = set()
    for training_key, splits in merge_groups.items():
        if training_key in state_dict:
            v = state_dict[training_key]
            splits.sort(key=lambda x: x[1])
            split_tensors = torch.split(v, v.shape[0] // splits[0][2], dim=0)
            for diffusers_key, split_index, _ in splits:
                new_state_dict[diffusers_key] = split_tensors[split_index]
            used_keys.add(training_key)

    for training_key, v in state_dict.items():
        if training_key in used_keys:
            continue
        if training_key in reverse_param_names_mapping:
            diffusers_key, merge_index, _ = reverse_param_names_mapping[training_key]
            if merge_index is None:
                new_state_dict[diffusers_key] = v
        else:
            new_state_dict[training_key] = v
    return new_state_dict


def shift_timestep(timestep: torch.Tensor, shift: float, num_train_timestep: float) -> torch.Tensor:
    if shift == 1:
        return timestep
    t = timestep / num_train_timestep
    return num_train_timestep * (shift * t / (1 + (shift - 1) * t))


# coding=utf-8
# Copyright 2025 The HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Modified from diffusers/src/diffusers/optimization.py
"""PyTorch optimization for diffusion models."""


class SchedulerType(Enum):
    LINEAR = "linear"
    COSINE = "cosine"
    COSINE_WITH_RESTARTS = "cosine_with_restarts"
    COSINE_WITH_MIN_LR = "cosine_with_min_lr"
    POLYNOMIAL = "polynomial"
    CONSTANT = "constant"
    CONSTANT_WITH_WARMUP = "constant_with_warmup"
    PIECEWISE_CONSTANT = "piecewise_constant"


def _with_warmup(num_warmup_steps: int, decay: Callable[[int], float]) -> Callable[[int], float]:
    """LR multiplier that rises linearly from 0 to 1 during warmup, then follows ``decay(current_step)``."""

    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return decay(current_step)

    return lr_lambda


def _decay_progress(current_step: int, num_warmup_steps: int, num_training_steps: int) -> float:
    return float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))


def get_constant_schedule(optimizer: Optimizer, last_epoch: int = -1) -> LambdaLR:
    return LambdaLR(optimizer, lambda _: 1, last_epoch=last_epoch)


def get_constant_schedule_with_warmup(optimizer: Optimizer, num_warmup_steps: int, last_epoch: int = -1) -> LambdaLR:
    return LambdaLR(optimizer, _with_warmup(num_warmup_steps, lambda _: 1.0), last_epoch=last_epoch)


def get_piecewise_constant_schedule(optimizer: Optimizer, step_rules: str, last_epoch: int = -1) -> LambdaLR:
    """
    Multiply the initial lr by a constant per range of steps.

    step_rules: ex: "1:10,0.1:20,0.01:30,0.005" multiplies the learning rate by 1 for the first 10 steps, by 0.1
    until step 20, by 0.01 until step 30 and by 0.005 for the other steps.
    """
    *rule_list, last_lr_multiple = step_rules.split(",")
    rules_dict = {int(steps): float(value) for value, steps in (rule.split(":") for rule in rule_list)}
    rules, last_multiple = sorted(rules_dict.items()), float(last_lr_multiple)

    def rule_func(current_step: int) -> float:
        return next((multiple for threshold, multiple in rules if current_step < threshold), last_multiple)

    return LambdaLR(optimizer, rule_func, last_epoch=last_epoch)


def get_linear_schedule_with_warmup(optimizer: Optimizer,
                                    num_warmup_steps: int,
                                    num_training_steps: int,
                                    last_epoch: int = -1) -> LambdaLR:
    """Decrease linearly from the initial lr to 0 after warmup."""

    def decay(current_step: int) -> float:
        return max(0.0, float(num_training_steps - current_step) / float(max(1, num_training_steps - num_warmup_steps)))

    return LambdaLR(optimizer, _with_warmup(num_warmup_steps, decay), last_epoch)


def get_cosine_schedule_with_warmup(optimizer: Optimizer,
                                    num_warmup_steps: int,
                                    num_training_steps: int,
                                    num_cycles: float = 0.5,
                                    last_epoch: int = -1) -> LambdaLR:
    """Decrease to 0 along ``num_cycles`` periods of the cosine after warmup (0.5 is a half-cosine)."""
    return get_cosine_schedule_with_min_lr(optimizer, num_warmup_steps, num_training_steps, 0.0, num_cycles, last_epoch)


def get_cosine_schedule_with_min_lr(optimizer: Optimizer,
                                    num_warmup_steps: int,
                                    num_training_steps: int,
                                    min_lr_ratio: float = 0.1,
                                    num_cycles: float = 0.5,
                                    last_epoch: int = -1) -> LambdaLR:
    """Same cosine as ``get_cosine_schedule_with_warmup``, clamped from below at ``min_lr_ratio * initial_lr``."""

    def decay(current_step: int) -> float:
        progress = _decay_progress(current_step, num_warmup_steps, num_training_steps)
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))

    return LambdaLR(optimizer, _with_warmup(num_warmup_steps, decay), last_epoch)


def get_cosine_with_hard_restarts_schedule_with_warmup(optimizer: Optimizer,
                                                       num_warmup_steps: int,
                                                       num_training_steps: int,
                                                       num_cycles: int = 1,
                                                       last_epoch: int = -1) -> LambdaLR:
    """Decrease from the initial lr to 0 along a cosine ``num_cycles`` times after warmup, with hard restarts."""

    def decay(current_step: int) -> float:
        progress = _decay_progress(current_step, num_warmup_steps, num_training_steps)
        if progress >= 1.0:
            return 0.0
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * ((float(num_cycles) * progress) % 1.0))))

    return LambdaLR(optimizer, _with_warmup(num_warmup_steps, decay), last_epoch)


def get_polynomial_decay_schedule_with_warmup(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    lr_end: float = 1e-7,
    power: float = 1.0,
    last_epoch: int = -1,
) -> LambdaLR:
    """
    Decrease as a polynomial from the initial lr to ``lr_end`` after warmup.

    Note: *power* defaults to 1.0 as in the fairseq implementation, which in turn is based on the original BERT
    implementation at
    https://github.com/google-research/bert/blob/f39e881b169b9d53bea03d2d341b31707a6c052b/optimization.py#L37
    """
    lr_init = optimizer.defaults["lr"]
    if not (lr_init > lr_end):
        raise ValueError(f"lr_end ({lr_end}) must be smaller than initial lr ({lr_init})")

    # Divided by lr_init because LambdaLR multiplies by it.
    def decay(current_step: int) -> float:
        if current_step > num_training_steps:
            return lr_end / lr_init
        pct_remaining = 1 - (current_step - num_warmup_steps) / (num_training_steps - num_warmup_steps)
        return ((lr_init - lr_end) * pct_remaining**power + lr_end) / lr_init

    return LambdaLR(optimizer, _with_warmup(num_warmup_steps, decay), last_epoch)


# Type alias for scheduler functions
SchedulerFunction = Callable[..., LambdaLR]

TYPE_TO_SCHEDULER_FUNCTION: dict[SchedulerType, SchedulerFunction] = {
    SchedulerType.LINEAR: get_linear_schedule_with_warmup,
    SchedulerType.COSINE: get_cosine_schedule_with_warmup,
    SchedulerType.COSINE_WITH_RESTARTS: get_cosine_with_hard_restarts_schedule_with_warmup,
    SchedulerType.COSINE_WITH_MIN_LR: get_cosine_schedule_with_min_lr,
    SchedulerType.POLYNOMIAL: get_polynomial_decay_schedule_with_warmup,
    SchedulerType.CONSTANT: get_constant_schedule,
    SchedulerType.CONSTANT_WITH_WARMUP: get_constant_schedule_with_warmup,
    SchedulerType.PIECEWISE_CONSTANT: get_piecewise_constant_schedule,
}


def get_scheduler(
    name: str | SchedulerType,
    optimizer: Optimizer,
    step_rules: str | None = None,
    num_warmup_steps: int | None = None,
    num_training_steps: int | None = None,
    num_cycles: int = 1,
    power: float = 1.0,
    min_lr_ratio: float = 0.1,
    last_epoch: int = -1,
) -> LambdaLR:
    """
    Unified API to get any scheduler from its name.

    Only some schedulers use the options: ``step_rules`` is for PIECEWISE_CONSTANT, ``num_cycles`` for
    COSINE_WITH_RESTARTS, ``power`` for POLYNOMIAL and ``min_lr_ratio`` for COSINE_WITH_MIN_LR.
    """
    name = SchedulerType(name)
    schedule_func = TYPE_TO_SCHEDULER_FUNCTION[name]
    if name == SchedulerType.CONSTANT:
        return schedule_func(optimizer, last_epoch=last_epoch)
    if name == SchedulerType.PIECEWISE_CONSTANT:
        return schedule_func(optimizer, step_rules=step_rules, last_epoch=last_epoch)

    if num_warmup_steps is None:
        raise ValueError(f"{name} requires `num_warmup_steps`, please provide that argument.")
    if name == SchedulerType.CONSTANT_WITH_WARMUP:
        return schedule_func(optimizer, num_warmup_steps=num_warmup_steps, last_epoch=last_epoch)

    if num_training_steps is None:
        raise ValueError(f"{name} requires `num_training_steps`, please provide that argument.")
    options: dict[str, Any] = {}
    if name == SchedulerType.COSINE_WITH_RESTARTS:
        options["num_cycles"] = num_cycles
    elif name == SchedulerType.POLYNOMIAL:
        options["power"] = power
    elif name == SchedulerType.COSINE_WITH_MIN_LR:
        options["min_lr_ratio"] = min_lr_ratio
    return schedule_func(optimizer,
                         num_warmup_steps=num_warmup_steps,
                         num_training_steps=num_training_steps,
                         last_epoch=last_epoch,
                         **options)


def count_trainable(model: torch.nn.Module) -> int:
    """Number of trainable elements held by this rank."""
    return sum((p.to_local() if hasattr(p, "to_local") else p).numel() for p in model.parameters() if p.requires_grad)


class EMA_FSDP:
    """
    FSDP2-friendly EMA with two modes:
      - mode="local_shard" (default): maintain float32 CPU EMA of local parameter shards on every rank.
        Provides a context manager to temporarily swap EMA weights into the live model for teacher forward.
      - mode="rank0_full": maintain a consolidated float32 CPU EMA of full parameters on rank 0 only
        using gather_state_dict_on_cpu_rank0(). Useful for checkpoint export; not for teacher forward.

    Usage (local_shard for CM teacher):
      ema = EMA_FSDP(model, decay=0.999, mode="local_shard")
      for step in ...:
          ema.update(model)
      with ema.apply_to_model(model):
          with torch.no_grad():
              y_teacher = model(...)
    """

    def __init__(self, module, decay: float = 0.999, mode: str = "local_shard"):
        self.decay = float(decay)
        self.mode = mode
        self.shadow: dict[str, torch.Tensor] = {}
        # local_shard: global sharding layout of each DTensor parameter, used to
        # describe the CPU shadow shards to torch.distributed.checkpoint.
        self._shard_specs: dict[str, Any] = {}
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        if self.mode not in {"local_shard", "rank0_full"}:
            raise ValueError(f"Unsupported EMA_FSDP mode: {self.mode}")
        self._init_shadow(module)

    @staticmethod
    def _to_local_tensor(t: torch.Tensor) -> torch.Tensor:
        # DTensor-aware to_local fetch; fall back to raw tensor
        try:
            from torch.distributed.tensor import DTensor  # type: ignore
            if isinstance(t, DTensor):
                return t.to_local()
        except Exception:
            pass
        return t

    @staticmethod
    def _shard_spec(t: torch.Tensor) -> Any:
        """Global layout of a DTensor parameter as an fp32 spec, or None for a plain tensor."""
        try:
            from torch.distributed.tensor import DTensor  # type: ignore
            from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta  # type: ignore
        except Exception:
            return None
        if not isinstance(t, DTensor):
            return None
        return DTensorSpec(
            t.device_mesh,
            tuple(t.placements),
            tensor_meta=TensorMeta(t.shape, t.stride(), torch.float32),
        )

    @torch.no_grad()
    def _init_shadow(self, module):
        if self.mode == "rank0_full":
            cpu_state = gather_state_dict_on_cpu_rank0(module, device=None)
            self.shadow = {k: v.detach().clone().float().cpu() for k, v in cpu_state.items()} if self.rank == 0 else {}
            return

        # Shadow keys use canonical names so EMA state stays loadable when the
        # activation checkpointing policy changes between runs.
        self.shadow = {}
        self._shard_specs = {}
        for name, p in module.named_parameters():
            if p.requires_grad:
                name = canonical_param_name(name)
                self.shadow[name] = self._to_local_tensor(p.detach()).clone().float().cpu()
                self._shard_specs[name] = self._shard_spec(p)

    def _blend(self, name: str, value: torch.Tensor) -> None:
        value = value.detach().float().cpu()
        if name in self.shadow:
            self.shadow[name].mul_(self.decay).add_(value, alpha=1.0 - self.decay)
        else:
            self.shadow[name] = value.clone()

    @torch.no_grad()
    def update(self, module):
        if self.mode == "rank0_full":
            if self.rank == 0:
                for name, value in gather_state_dict_on_cpu_rank0(module, device=None).items():
                    self._blend(name, value)
            return

        for name, p in module.named_parameters():
            if p.requires_grad:
                name = canonical_param_name(name)
                if name not in self.shadow:
                    self._shard_specs[name] = self._shard_spec(p)
                self._blend(name, self._to_local_tensor(p.detach()))

    def state_dict(self) -> dict[str, torch.Tensor]:
        if self.mode == "rank0_full" and self.rank != 0:
            return {}
        return {k: v.clone() for k, v in self.shadow.items()}

    def dcp_state_dict(self) -> dict[str, torch.Tensor]:
        """EMA state for ``torch.distributed.checkpoint`` (DCP).

        ``state_dict()`` returns plain local-shard tensors in local_shard mode,
        which suits per-rank ``torch.save`` files but not DCP: DCP treats a plain
        tensor as replicated, so ranks writing different shards under the same
        key are deduplicated to one rank's copy and every rank loads that copy.
        Here each shard is wrapped as a DTensor with its parameter's mesh and
        placements (the local tensor stays on CPU), so DCP stores every shard at
        its global offset and can reshard on load. Shards of plain (non-DTensor)
        parameters are returned as-is. The tensors alias the shadow; DCP loads
        into them in place before ``load_state_dict`` is called.
        """
        if self.mode != "local_shard":
            return self.state_dict()
        from torch.distributed.tensor import DTensor  # type: ignore
        out: dict[str, torch.Tensor] = {}
        for name, shard in self.shadow.items():
            spec = self._shard_specs.get(name)
            out[name] = shard if spec is None else DTensor(shard, spec, requires_grad=False)
        return out

    def load_state_dict(self, sd: dict[str, torch.Tensor]):
        # Checkpoints saved before keys were canonical carry wrapper segments.
        # Values from ``dcp_state_dict()`` are DTensors; keep only the local shard.
        self.shadow = {canonical_param_name(k): self._to_local_tensor(v).clone() for k, v in sd.items()}

    @torch.no_grad()
    def copy_to_unwrapped(self, module) -> None:
        """
        Copy EMA weights into a non-sharded (unwrapped) module. Intended for export/eval.
        For mode="rank0_full", only rank 0 has the full EMA state.
        """
        if self.mode == "rank0_full" and self.rank != 0:
            return
        name_to_param = {canonical_param_name(n): p for n, p in module.named_parameters()}
        for n, w in self.shadow.items():
            if n in name_to_param:
                p = name_to_param[n]
                p.data.copy_(w.to(dtype=p.dtype, device=p.device))

    class _ApplyEMACtx:

        def __init__(self, ema: "EMA_FSDP", module):
            self.ema = ema
            self.module = module
            self.saved: dict[str, torch.Tensor] = {}

        @staticmethod
        def _copy_shard(p_local: torch.Tensor, source: torch.Tensor | None) -> None:
            # Shard shapes can differ (e.g., empty shard here); leave the parameter alone then.
            if source is not None and source.numel() == p_local.numel():
                p_local.copy_(source.to(dtype=p_local.dtype, device=p_local.device))

        def __enter__(self):
            if self.ema.mode != "local_shard":
                raise RuntimeError("EMA apply_to_model is only supported for mode='local_shard'")
            with torch.no_grad():
                for name, p in self.module.named_parameters():
                    if not p.requires_grad:
                        continue
                    p_local = EMA_FSDP._to_local_tensor(p.detach())
                    if p_local.numel() > 0:
                        self.saved[name] = p_local.clone().to("cpu")
                        self._copy_shard(p_local, self.ema.shadow.get(canonical_param_name(name)))
            return self.module

        def __exit__(self, exc_type, exc, tb):
            with torch.no_grad():
                for name, p in self.module.named_parameters():
                    if name in self.saved:
                        self._copy_shard(EMA_FSDP._to_local_tensor(p.detach()), self.saved[name])
            self.saved.clear()
            return False

    def apply_to_model(self, module: torch.nn.Module) -> _ApplyEMACtx:
        return EMA_FSDP._ApplyEMACtx(self, module)
