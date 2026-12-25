# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastvideo.train.utils.config import RunConfig
from fastvideo.train.utils.instantiate import instantiate, resolve_target

if TYPE_CHECKING:
    from fastvideo.train.methods.base import TrainingMethod
    from fastvideo.train.utils.training_config import TrainingConfig


def build_from_config(cfg: RunConfig) -> tuple[TrainingConfig, TrainingMethod, Any, int]:
    from fastvideo.train.models.base import ModelBase

    role_models: dict[str, ModelBase] = {}
    for role, spec in cfg.models.items():
        instance = instantiate(spec, training_config=cfg.training)
        if not isinstance(instance, ModelBase):
            raise TypeError(
                f"models.{role}._target_ must resolve to a ModelBase subclass, got {type(instance).__name__}")
        role_models[role] = instance

    method_cls = resolve_target(str(cfg.method["_target_"]))
    # The student model provides the dataloader.
    student = role_models.get("student")
    method = method_cls(cfg=cfg, role_models=role_models)

    dataloader = getattr(student, "dataloader", None) if student is not None else None
    start_step = int(getattr(student, "start_step", 0)) if student is not None else 0
    return cfg.training, method, dataloader, start_step
