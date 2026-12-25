# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastvideo.train.methods.fine_tuning.dfsft import DiffusionForcingSFTMethod
    from fastvideo.train.methods.fine_tuning.finetune import FineTuneMethod
    from fastvideo.train.methods.fine_tuning.flow_matching import FlowMatchingFineTuneMethod
    from fastvideo.train.methods.fine_tuning.tfsft import TeacherForcingSFTMethod

_LAZY_MAP = {
    "DiffusionForcingSFTMethod": "fastvideo.train.methods.fine_tuning.dfsft",
    "FineTuneMethod": "fastvideo.train.methods.fine_tuning.finetune",
    "FlowMatchingFineTuneMethod": "fastvideo.train.methods.fine_tuning.flow_matching",
    "TeacherForcingSFTMethod": "fastvideo.train.methods.fine_tuning.tfsft",
}
__all__ = list(_LAZY_MAP)


def __getattr__(name: str) -> object:
    if (mod := _LAZY_MAP.get(name)) is None:
        raise AttributeError(name)
    return getattr(importlib.import_module(mod), name)
