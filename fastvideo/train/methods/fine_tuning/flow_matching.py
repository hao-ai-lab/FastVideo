# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F

from fastvideo.logger import init_logger
from fastvideo.train.methods.base import LogScalar
from fastvideo.train.methods.fine_tuning.finetune import FineTuneMethod
from fastvideo.train.models.base import ModelBase
from fastvideo.train.utils.distributed_strategy import is_ddp_strategy

logger = init_logger(__name__)

TrainStepResult = tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, LogScalar]]
TensorTrainFn = Callable[..., torch.Tensor]

_COND_KEYS = ("clip_features", "sync_features", "text_features")


class FlowMatchingFineTuneMethod(FineTuneMethod):
    """Fine-tune a model against a velocity target supplied by its adapter.

    Unlike :class:`FineTuneMethod`, this method does not assume a five-
    dimensional video latent layout. The model plugin owns sampling the flow
    path and stores its target in ``TrainingBatch.training_target``.
    """

    def __init__(self, *, cfg: Any, role_models: dict[str, ModelBase]) -> None:
        super().__init__(cfg=cfg, role_models=role_models)
        fwd = getattr(self.student, "flow_matching_forward", None)
        if not callable(fwd):
            raise TypeError(
                "FlowMatchingFineTuneMethod requires the student model to implement flow_matching_forward()")
        self._flow_matching_forward: TensorTrainFn = fwd
        self._train_fn: TensorTrainFn = self._eager_train_fn

        if bool(self.training_config.model.compile_train_fn):
            if not is_ddp_strategy(self.training_config):
                raise ValueError(
                    "training.model.compile_train_fn is currently supported only with training.distributed.strategy=ddp"
                )
            ckwargs = dict(self.training_config.model.torch_compile_kwargs)
            ckwargs.setdefault("fullgraph", True)
            compile_fn = getattr(self.student, "compile_training_forward", None)
            if not callable(compile_fn):
                raise TypeError("compile_train_fn requires the student model to implement compile_training_forward()")
            logger.info("Enabling fullgraph transformer compilation with kwargs=%s", ckwargs)
            compile_fn(ckwargs)

    def _eager_train_fn(
        self,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        target: torch.Tensor,
        clip_features: torch.Tensor,
        sync_features: torch.Tensor,
        text_features: torch.Tensor,
    ) -> torch.Tensor:
        pred = self._flow_matching_forward(noisy_latents, timesteps, clip_features, sync_features, text_features)
        return F.mse_loss(pred.float(), target.float())

    def single_train_step(self, batch: dict[str, Any], iteration: int) -> TrainStepResult:
        del iteration
        if self.cuda_generator is None:
            raise RuntimeError("on_train_start() must run before training")

        # RNG, existence masks, and CFG masks stay eager so the explicit
        # per-rank CUDA Generator advances exactly as in official MMAudio.
        tb = self.student.prepare_batch(batch, generator=self.cuda_generator, latents_source="data")
        noisy, timesteps, target = tb.noisy_model_input, tb.timesteps, tb.training_target
        if not (isinstance(noisy, torch.Tensor) and isinstance(timesteps, torch.Tensor)
                and isinstance(target, torch.Tensor)):
            raise RuntimeError("prepare_batch() returned incomplete flow inputs")
        if target.shape != noisy.shape:
            raise RuntimeError(
                f"Flow-matching target and model input shapes must match, got {tuple(target.shape)} and {tuple(noisy.shape)}"
            )

        conds = tb.conditional_dict
        if not isinstance(conds, dict):
            raise RuntimeError("prepare_batch() must set conditional_dict")
        cond_tensors = [conds.get(k) for k in _COND_KEYS]
        if not all(isinstance(v, torch.Tensor) for v in cond_tensors):
            raise RuntimeError("MMAudio flow conditions must all be tensors")

        loss = self._train_fn(noisy, timesteps, target, *cond_tensors)
        attn_meta = tb.attn_metadata_vsa if self._attn_kind == "vsa" else tb.attn_metadata
        return {"total_loss": loss, "flow_matching_loss": loss}, {"_fv_backward": (timesteps, attn_meta)}, {}


__all__ = ["FlowMatchingFineTuneMethod"]
