# SPDX-License-Identifier: Apache-2.0
from abc import ABC, abstractmethod

import torch


class BaseScheduler(ABC):
    timesteps: torch.Tensor
    order: int
    num_train_timesteps: int

    def __init__(self, *args, **kwargs) -> None:
        missing = next(
            (name for name in ("timesteps", "order", "num_train_timesteps") if not hasattr(self, name)),
            None,
        )
        if missing is not None:
            raise AttributeError(f"Subclasses of BaseScheduler must define '{missing}' property")

    @abstractmethod
    def set_shift(self, shift: float) -> None:
        raise NotImplementedError

    @abstractmethod
    def set_timesteps(self, *args, **kwargs) -> None:
        raise NotImplementedError

    @abstractmethod
    def scale_model_input(self, sample: torch.Tensor, timestep: int | None = None) -> torch.Tensor:
        raise NotImplementedError
