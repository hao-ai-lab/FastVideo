# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch


def apply_trainable(module: torch.nn.Module, *, trainable: bool) -> torch.nn.Module:
    enabled = bool(trainable)
    module.requires_grad_(enabled)
    module.train(enabled)
    return module
