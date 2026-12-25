# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib

from fastvideo.train.methods.base import TrainingMethod

_EXPORTS = {
    "DMD2Method": "fastvideo.train.methods.distribution_matching.dmd2",
    "DMPDDMethod": "fastvideo.train.methods.distribution_matching.dmpdd",
    "PDDMethod": "fastvideo.train.methods.trajectory_matching.pdd",
    "FineTuneMethod": "fastvideo.train.methods.fine_tuning.finetune",
    "FlowMatchingFineTuneMethod": "fastvideo.train.methods.fine_tuning.flow_matching",
    "KDMethod": "fastvideo.train.methods.knowledge_distillation.kd",
    "SelfForcingMethod": "fastvideo.train.methods.distribution_matching.self_forcing",
    "DiffusionForcingSFTMethod": "fastvideo.train.methods.fine_tuning.dfsft",
    "TeacherForcingSFTMethod": "fastvideo.train.methods.fine_tuning.tfsft",
    "CausalConsistencyDistillationMethod": "fastvideo.train.methods.consistency_model.causal_cd",
}
__all__ = ["TrainingMethod", *_EXPORTS]


def __getattr__(name: str) -> object:
    if (mod := _EXPORTS.get(name)) is None:
        raise AttributeError(name)
    return getattr(importlib.import_module(mod), name)
