# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.distributed.tensor import DTensor

from fastvideo.training.training_utils import (
    clip_grad_norm_while_handling_failing_dtensor_cases,
    get_scheduler,
)

if TYPE_CHECKING:
    from fastvideo.train.utils.training_config import OptimizerConfig, TrainingLoopConfig


def build_optimizer_and_scheduler(
    *,
    params: list[torch.nn.Parameter],
    optimizer_config: OptimizerConfig,
    loop_config: TrainingLoopConfig,
    learning_rate: float,
    betas: tuple[float, float],
    scheduler_name: str,
    weight_decay: float | None = None,
) -> tuple[torch.optim.Optimizer, object]:
    if not params:
        raise ValueError("No trainable parameters passed to build_optimizer_and_scheduler")

    opt_kwargs = {"fused": True} if bool(getattr(optimizer_config, "fused", False)) else {}
    optimizer = torch.optim.AdamW(
        params,
        lr=float(learning_rate),
        betas=betas,
        weight_decay=float(optimizer_config.weight_decay if weight_decay is None else weight_decay),
        eps=float(optimizer_config.eps),
        **opt_kwargs,
    )

    sched_kind = str(scheduler_name)
    if sched_kind == "multistep_with_warmup":
        milestones = list(optimizer_config.lr_milestones)
        if not milestones:
            raise ValueError("multistep_with_warmup requires training.optimizer.lr_milestones")
        warmup_steps = int(optimizer_config.lr_warmup_steps)
        if warmup_steps <= 0:
            raise ValueError("multistep_with_warmup requires lr_warmup_steps > 0")
        warmup_sched = torch.optim.lr_scheduler.LambdaLR(optimizer,
                                                         lr_lambda=lambda step: (step + 1) / (warmup_steps + 1))
        decay_sched = torch.optim.lr_scheduler.MultiStepLR(optimizer,
                                                           milestones=milestones,
                                                           gamma=float(optimizer_config.lr_gamma))
        scheduler: object = torch.optim.lr_scheduler.SequentialLR(optimizer,
                                                                  schedulers=[warmup_sched, decay_sched],
                                                                  milestones=[warmup_steps])
    else:
        scheduler = get_scheduler(
            sched_kind,
            optimizer=optimizer,
            num_warmup_steps=int(optimizer_config.lr_warmup_steps),
            num_training_steps=int(loop_config.max_train_steps),
            num_cycles=int(optimizer_config.lr_num_cycles),
            power=float(optimizer_config.lr_power),
            min_lr_ratio=float(optimizer_config.min_lr_ratio),
            last_epoch=-1,
        )
    return optimizer, scheduler


def seed_adamw_parameter_state(
    optimizer: torch.optim.Optimizer,
    parameter: torch.nn.Parameter,
) -> None:
    """Create AdamW state using PyTorch's fused/capturable device contract."""
    if optimizer.state.get(parameter):
        return
    group = next(
        (g for g in optimizer.param_groups if any(p is parameter for p in g["params"])),
        None,
    )
    if group is None:
        raise ValueError("Cannot seed optimizer state for an unowned parameter")
    use_param_dev = bool(group.get("capturable", False) or group.get("fused", False))
    step_dev = parameter.device if use_param_dev else torch.device("cpu")
    optimizer.state[parameter] = {
        "step": torch.zeros((), dtype=torch.float32, device=step_dev),
        "exp_avg": torch.zeros_like(parameter),
        "exp_avg_sq": torch.zeros_like(parameter),
    }


def clip_grad_norm_if_needed(module: torch.nn.Module, max_grad_norm: float) -> float:
    if max_grad_norm <= 0.0:
        return 0.0
    norm = clip_grad_norm_while_handling_failing_dtensor_cases(list(module.parameters()), max_grad_norm, foreach=None)
    return float(norm.item()) if norm is not None else 0.0


@torch.no_grad()
def measure_grad_norm(module: torch.nn.Module) -> float:
    """Measure the global L2 gradient norm without changing gradients.

    This uses the same DTensor-aware reduction as gradient clipping, but it
    deliberately does not apply a clip coefficient. In particular, an
    overflowing norm must remain diagnostic evidence rather than multiplying
    otherwise-finite gradients by ``inf / inf``.
    """
    grads = [p.grad for p in module.parameters() if p.grad is not None]
    if not grads:
        return 0.0
    total = torch.nn.utils.get_total_norm(grads, norm_type=2.0, error_if_nonfinite=False, foreach=None)
    if isinstance(total, DTensor):
        total = total.full_tensor()
    return float(total.item())


@torch.no_grad()
def sanitize_non_finite_gradients(module: torch.nn.Module) -> int:
    """Replace non-finite local gradient values using ``torch.nan_to_num``.

    FSDP2 exposes gradients as DTensors. Mutating their local tensor avoids a
    collective while applying the same per-rank sanitation as FastGen's
    gradient callback.
    """
    total_bad = 0
    for p in module.parameters():
        grad = p.grad
        if grad is None:
            continue
        local = grad._local_tensor if isinstance(grad, DTensor) else grad
        bad = int((~torch.isfinite(local)).sum().item())
        if bad:
            total_bad += bad
            torch.nan_to_num_(local)
    return total_bad
