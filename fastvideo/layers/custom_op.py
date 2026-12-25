# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/model_executor/custom_op.py
from collections.abc import Callable
from typing import Any

import torch.nn as nn

from fastvideo.logger import init_logger

logger = init_logger(__name__)


class CustomOp(nn.Module):
    op_registry: dict[str, type["CustomOp"]] = {}

    def __init__(self) -> None:
        super().__init__()
        self._forward_method = self.dispatch_forward()

    def forward(self, *args, **kwargs) -> Any:
        return self._forward_method(*args, **kwargs)

    def forward_native(self, *args, **kwargs) -> Any:
        raise NotImplementedError

    def forward_cuda(self, *args, **kwargs) -> Any:
        raise NotImplementedError

    def forward_cpu(self, *args, **kwargs) -> Any:
        return self.forward_cuda(*args, **kwargs)

    def forward_tpu(self, *args, **kwargs) -> Any:
        return self.forward_native(*args, **kwargs)

    def forward_oot(self, *args, **kwargs) -> Any:
        return self.forward_native(*args, **kwargs)

    def dispatch_forward(self) -> Callable:
        return self.forward_native

    @classmethod
    def enabled(cls) -> bool:
        return True

    @staticmethod
    def default_on() -> bool:
        raise NotImplementedError

    @classmethod
    def register(cls, name: str) -> Callable:

        def _bind(op_cls: type["CustomOp"]) -> type["CustomOp"]:
            if name in cls.op_registry:
                raise AssertionError(f"Duplicate op name: {name}")
            op_cls.name = name
            cls.op_registry[name] = op_cls
            return op_cls

        return _bind
