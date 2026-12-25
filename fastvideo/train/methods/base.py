# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from typing import Any, Literal, TypeAlias

import torch

from fastvideo import envs
from fastvideo.logger import init_logger
from fastvideo.train.models.base import ModelBase
from fastvideo.train.utils.checkpoint import _RoleModuleContainer
from fastvideo.train.utils.optimizer import seed_adamw_parameter_state
from fastvideo.training.checkpointing_utils import ModelWrapper, OptimizerWrapper, SchedulerWrapper

logger = init_logger(__name__)

LogScalar: TypeAlias = float | int | torch.Tensor


class TrainingMethod(torch.nn.Module, ABC):
    """Base training method (algorithm layer).

    Subclasses own their role models (student, teacher, critic, …) as
    plain attributes and manage optimizers directly.

    All ``torch.randn`` / ``torch.randint`` calls in methods **and** models
    must use the shared ``cuda_generator`` instead of relying on global RNG
    state.
    """

    # Shared CUDA RNG generator (initialized in on_train_start).
    cuda_generator: torch.Generator | None = None

    # Methods whose updates bf16/fp16 parameter storage would silently round
    # away set this; the trainer then refuses low-precision trainable masters
    # unless training.model.allow_low_precision_master_weights opts in.
    requires_fp32_master_weights: bool = False

    def __init__(self, *, cfg: Any, role_models: dict[str, ModelBase]) -> None:
        super().__init__()
        self.tracker: Any | None = None
        self._role_models: dict[str, ModelBase] = dict(role_models)
        self.student = role_models["student"]
        self.training_config = cfg.training
        self.method_config: dict[str, Any] = dict(cfg.method)

        val_cfg = getattr(cfg, "validation", None)
        if val_cfg is None:
            val_cfg = (getattr(cfg, "callbacks", {}) or {}).get("validation", {})
        self.validation_config: dict[str, Any] = dict(val_cfg or {})

        # Build nn.ModuleDict for FSDP / checkpoint visibility.
        self.role_modules = torch.nn.ModuleDict()
        for role, model in role_models.items():
            transformer = getattr(model, "transformer", None)
            if isinstance(transformer, torch.nn.Module):
                self.role_modules[role] = torch.nn.ModuleDict({"transformer": transformer})

    def set_tracker(self, tracker: Any) -> None:
        self.tracker = tracker

    @abstractmethod
    def single_train_step(
        self,
        batch: dict[str, Any],
        iteration: int,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, LogScalar]]:
        raise NotImplementedError

    @abstractmethod
    def get_optimizers(self, iteration: int) -> Sequence[torch.optim.Optimizer]:
        raise NotImplementedError

    @abstractmethod
    def get_lr_schedulers(self, iteration: int) -> Sequence[Any]:
        raise NotImplementedError

    @property
    @abstractmethod
    def _optimizer_dict(self) -> dict[str, Any]:
        ...

    @property
    @abstractmethod
    def _lr_scheduler_dict(self) -> dict[str, Any]:
        ...

    def checkpoint_state(self) -> dict[str, Any]:
        """Return DCP-ready checkpoint state for all trainable roles.

        Keys follow the convention ``roles.<role>.<module>``,
        ``optimizers.<role>``, ``schedulers.<role>``. EMA state is managed and
        checkpointed by the ``EMACallback``.
        """
        state: dict[str, Any] = {}
        for role, model in self._role_models.items():
            if not getattr(model, "_trainable", False):
                continue
            mods: dict[str, torch.nn.Module] = {}
            if model.transformer is not None:
                mods["transformer"] = model.transformer
            root = _RoleModuleContainer(mods)
            for mod_name, mod in mods.items():
                state[f"roles.{role}.{mod_name}"] = ModelWrapper(mod)
            opt = self._optimizer_dict.get(role)
            if opt is not None:
                state[f"optimizers.{role}"] = OptimizerWrapper(root, opt)
            sched = self._lr_scheduler_dict.get(role)
            if sched is not None:
                state[f"schedulers.{role}"] = SchedulerWrapper(sched)
        return state

    def backward(
        self,
        loss_map: dict[str, torch.Tensor],
        outputs: dict[str, Any],
        *,
        grad_accum_rounds: int = 1,
    ) -> None:
        del outputs
        grad_accum_rounds = max(1, int(grad_accum_rounds))
        (loss_map["total_loss"] / grad_accum_rounds).backward()

    def optimizers_schedulers_step(self, iteration: int) -> None:
        for opt in self.get_optimizers(iteration):
            opt.step()
        for sched in self.get_lr_schedulers(iteration):
            sched.step()

    def optimizers_zero_grad(self, iteration: int) -> None:
        for opt in self.get_optimizers(iteration):
            try:
                opt.zero_grad(set_to_none=True)
            except TypeError:
                opt.zero_grad()

    def seed_optimizer_state_for_resume(self) -> None:
        """Seed optimizer state so DCP can load saved state.

        A fresh optimizer has empty state (exp_avg, exp_avg_sq,
        step are only created on the first optimizer.step()).
        DCP needs matching entries to load into; without them
        the saved optimizer state is silently dropped.
        """
        for opt in self._optimizer_dict.values():
            for group in opt.param_groups:
                for p in group["params"]:
                    if p.requires_grad and not opt.state.get(p):
                        seed_adamw_parameter_state(opt, p)

    def manages_optimization(self) -> bool:
        """Whether the method owns backward/optimizer stepping internally.

        RL-style methods such as DiffusionNFT need to preserve their own
        sample-then-inner-train loop; they return ``True`` here and override
        :meth:`managed_train_step`.
        """
        return False

    def managed_train_step(
        self,
        data_stream: Any,
        iteration: int,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, LogScalar]]:
        return self.single_train_step(next(data_stream), iteration)

    def on_validation_begin(self, iteration: int = 0) -> dict[str, LogScalar]:
        """Run method-owned validation, if any, and return metrics to log.

        Pipeline-style validation should remain in callbacks; this is for
        methods that intentionally avoid inference pipelines.
        """
        return {}

    def get_grad_clip_targets(self, iteration: int) -> dict[str, torch.nn.Module]:
        return {"student": self.student.transformer}

    def apply_configured_lrs(self) -> None:
        """Re-apply the config's learning rates to live optimizers/schedulers.

        Called after a checkpoint resume when
        ``training.checkpoint.reset_lr_on_resume`` is set: DCP restores
        param-group ``lr``/``initial_lr`` and scheduler ``base_lrs`` from the
        checkpoint, which would otherwise silently override an LR change in
        the YAML. Methods with per-role LRs override this.
        """
        return None

    def _require_role(self, role: str) -> ModelBase:
        model = self._role_models.get(role)
        if model is None:
            raise ValueError(
                f"Inference checkpoint role {role!r} is not available; known roles: {sorted(self._role_models)}")
        return model

    def inference_checkpoint_modules(self, role: str = "student") -> dict[str, torch.nn.Module]:
        """Return the complete modules that form an inference checkpoint.

        This intentionally does not reuse :meth:`checkpoint_state`: resumable
        state includes optimizers and every trainable role, while inference
        exports select one explicit role and must retain frozen parameters too.
        Methods with a different deployable role contract may override this
        hook; EMA is never selected implicitly.
        """
        model = self._require_role(role)
        transformer = getattr(model, "transformer", None)
        if not isinstance(transformer, torch.nn.Module):
            raise ValueError(f"Inference checkpoint role {role!r} has no transformer module")
        return {str(getattr(model, "transformer_module_type", "transformer")): transformer}

    def inference_checkpoint_base_model_path(self, role: str = "student") -> str:
        """Return the immutable model directory supplying non-trained parts."""
        model = self._require_role(role)
        path = str(getattr(model, "_init_from", "") or "")
        if not path:
            raise ValueError(f"Inference checkpoint role {role!r} does not expose its init_from model path")
        return path

    def get_grad_sanitize_targets(self, iteration: int) -> dict[str, torch.nn.Module]:
        """Return active modules whose gradients must be made finite.

        Most methods sanitize and clip the same modules. Methods that leave
        an optimizer role unclipped can override this independently.
        """
        return self.get_grad_clip_targets(iteration)

    def _unique_grad_modules(self, iteration: int) -> Iterator[torch.nn.Module]:
        seen: set[int] = set()
        for mod in self.get_grad_sanitize_targets(iteration).values():
            mid = id(mod)
            if mid not in seen:
                seen.add(mid)
                yield mod

    def set_is_last_backward(self, iteration: int, is_last_backward: bool) -> None:
        """Mark an FSDP2 accumulation boundary without changing reductions.

        Intermediate backwards still reduce-scatter their gradients. Only
        FSDP's pending-reduction waits and backward-prefetch cleanup are
        deferred. Use the active gradient targets, including roles whose
        gradients are sanitized but deliberately not clipped. Non-FSDP
        modules are unchanged.
        """
        for mod in self._unique_grad_modules(iteration):
            fn = getattr(mod, "set_is_last_backward", None)
            if callable(fn):
                fn(is_last_backward)

    def set_requires_gradient_sync(self, iteration: int, requires_gradient_sync: bool) -> None:
        """Control FSDP gradient communication for accumulation rounds.

        FSDP2 normally reduces gradients after every backward. During
        gradient accumulation only the final microbatch needs that
        communication; earlier rounds can accumulate local gradients. The
        active gradient targets include roles that are deliberately not clipped.

        Non-FSDP modules do not expose ``set_requires_gradient_sync`` and are
        intentionally left unchanged.
        """
        for mod in self._unique_grad_modules(iteration):
            set_sync = getattr(mod, "set_requires_gradient_sync", None)
            if callable(set_sync):
                set_sync(requires_gradient_sync, recurse=True)
                set_last = getattr(mod, "set_is_last_backward", None)
                if callable(set_last):
                    set_last(requires_gradient_sync)

    def supports_gradient_accumulation_no_sync(self, iteration: int) -> bool:
        """Whether every active role safely retains unsharded gradients.

        FSDP2 no-sync holds full, unreduced gradients between accumulation
        rounds. Model plugins must opt in explicitly; this prevents the
        optimization from adding roughly one full model's FP32 gradients to
        memory for ordinary full-weight training.
        """
        targets = self.get_grad_sanitize_targets(iteration)
        if not targets:
            return False
        return all(
            bool(getattr(self._role_models.get(role), "supports_gradient_accumulation_no_sync", False))
            for role in targets)

    def on_train_start(self) -> None:
        from fastvideo.distributed import get_world_group
        from fastvideo.utils import set_random_seed

        raw_seed = self.training_config.data.seed
        if raw_seed is None:
            raise ValueError("training.data.seed must be set")
        seed = int(raw_seed)

        rank = int(get_world_group().rank)
        sp_size = int(self.training_config.distributed.sp_size or 1)
        # Ranks within the same SP group share a seed.
        group_seed = seed + (rank // sp_size if sp_size > 1 else rank)

        set_random_seed(seed)
        self.cuda_generator = torch.Generator(device=self.student.device).manual_seed(group_seed)
        self.student.on_train_start()

    def _infer_attn_kind(self) -> Literal["dense", "vsa"]:
        backend = self.student.attention_backend_name or envs.FASTVIDEO_ATTENTION_BACKEND.get()
        return "vsa" if backend in {"VIDEO_SPARSE_ATTN", "VIDEO_SPARSE_ATTN_H3"} else "dense"
