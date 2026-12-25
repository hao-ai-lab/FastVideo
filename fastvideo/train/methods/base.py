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
    cuda_generator: torch.Generator | None = None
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
        (loss_map["total_loss"] / max(1, int(grad_accum_rounds))).backward()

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
        for opt in self._optimizer_dict.values():
            for group in opt.param_groups:
                for p in group["params"]:
                    if p.requires_grad and not opt.state.get(p):
                        seed_adamw_parameter_state(opt, p)

    def manages_optimization(self) -> bool:
        return False

    def managed_train_step(
        self,
        data_stream: Any,
        iteration: int,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, LogScalar]]:
        return self.single_train_step(next(data_stream), iteration)

    def on_validation_begin(self, iteration: int = 0) -> dict[str, LogScalar]:
        return {}

    def get_grad_clip_targets(self, iteration: int) -> dict[str, torch.nn.Module]:
        return {"student": self.student.transformer}

    def apply_configured_lrs(self) -> None:
        return None

    def _require_role(self, role: str) -> ModelBase:
        model = self._role_models.get(role)
        if model is None:
            raise ValueError(
                f"Inference checkpoint role {role!r} is not available; known roles: {sorted(self._role_models)}"
            )
        return model

    def inference_checkpoint_modules(self, role: str = "student") -> dict[str, torch.nn.Module]:
        model = self._require_role(role)
        transformer = getattr(model, "transformer", None)
        if not isinstance(transformer, torch.nn.Module):
            raise ValueError(f"Inference checkpoint role {role!r} has no transformer module")
        return {str(getattr(model, "transformer_module_type", "transformer")): transformer}

    def inference_checkpoint_base_model_path(self, role: str = "student") -> str:
        model = self._require_role(role)
        path = str(getattr(model, "_init_from", "") or "")
        if not path:
            raise ValueError(f"Inference checkpoint role {role!r} does not expose its init_from model path")
        return path

    def get_grad_sanitize_targets(self, iteration: int) -> dict[str, torch.nn.Module]:
        return self.get_grad_clip_targets(iteration)

    def _unique_grad_modules(self, iteration: int) -> Iterator[torch.nn.Module]:
        seen: set[int] = set()
        for mod in self.get_grad_sanitize_targets(iteration).values():
            mid = id(mod)
            if mid not in seen:
                seen.add(mid)
                yield mod

    def set_is_last_backward(self, iteration: int, is_last_backward: bool) -> None:
        for mod in self._unique_grad_modules(iteration):
            fn = getattr(mod, "set_is_last_backward", None)
            if callable(fn):
                fn(is_last_backward)

    def set_requires_gradient_sync(self, iteration: int, requires_gradient_sync: bool) -> None:
        for mod in self._unique_grad_modules(iteration):
            set_sync = getattr(mod, "set_requires_gradient_sync", None)
            if callable(set_sync):
                set_sync(requires_gradient_sync, recurse=True)
                set_last = getattr(mod, "set_is_last_backward", None)
                if callable(set_last):
                    set_last(requires_gradient_sync)

    def supports_gradient_accumulation_no_sync(self, iteration: int) -> bool:
        targets = self.get_grad_sanitize_targets(iteration)
        if not targets:
            return False
        return all(
            bool(getattr(self._role_models.get(role), "supports_gradient_accumulation_no_sync", False))
            for role in targets
        )

    def on_train_start(self) -> None:
        from fastvideo.distributed import get_world_group
        from fastvideo.utils import set_random_seed

        raw_seed = self.training_config.data.seed
        if raw_seed is None:
            raise ValueError("training.data.seed must be set")
        seed = int(raw_seed)

        rank = int(get_world_group().rank)
        sp_size = int(self.training_config.distributed.sp_size or 1)
        group_seed = seed + (rank // sp_size if sp_size > 1 else rank)

        set_random_seed(seed)
        self.cuda_generator = torch.Generator(device=self.student.device).manual_seed(group_seed)
        self.student.on_train_start()

    def _infer_attn_kind(self) -> Literal["dense", "vsa"]:
        backend = self.student.attention_backend_name or envs.FASTVIDEO_ATTENTION_BACKEND.get()
        return "vsa" if backend in {"VIDEO_SPARSE_ATTN", "VIDEO_SPARSE_ATTN_H3"} else "dense"
