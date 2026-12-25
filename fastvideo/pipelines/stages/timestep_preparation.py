# SPDX-License-Identifier: Apache-2.0
import inspect

import torch

from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.base import PipelineStage
from fastvideo.pipelines.stages.validators import StageValidators as V
from fastvideo.pipelines.stages.validators import VerificationResult

logger = init_logger(__name__)


class TimestepPreparationStage(PipelineStage):
    def __init__(self, scheduler) -> None:
        self.scheduler = scheduler

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        sched = self.scheduler
        dev = get_local_torch_device()
        params = inspect.signature(sched.set_timesteps).parameters

        extra: dict = {}
        if batch.n_tokens is not None and "n_tokens" in params:
            extra["n_tokens"] = batch.n_tokens

        if batch.timesteps is not None and batch.sigmas is not None:
            raise ValueError(
                "Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values"
            )

        if batch.timesteps is not None:
            if "timesteps" not in params:
                raise ValueError(
                    f"The current scheduler class {sched.__class__}'s `set_timesteps` does not support custom"
                    " timestep schedules. Please check whether you are using the correct scheduler."
                )
            ts_arg = batch.timesteps.cpu() if isinstance(batch.timesteps, torch.Tensor) else batch.timesteps
            sched.set_timesteps(timesteps=ts_arg, device=dev, **extra)
        elif batch.sigmas is not None:
            if "sigmas" not in params:
                raise ValueError(
                    f"The current scheduler class {sched.__class__}'s `set_timesteps` does not support custom"
                    " sigmas schedules. Please check whether you are using the correct scheduler."
                )
            sched.set_timesteps(sigmas=batch.sigmas, device=dev, **extra)
        else:
            sched.set_timesteps(batch.num_inference_steps, device=dev, **extra)

        batch.timesteps = sched.timesteps
        return batch

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        res = VerificationResult()
        res.add_check("num_inference_steps", batch.num_inference_steps, V.positive_int)
        res.add_check("timesteps", batch.timesteps, V.none_or_tensor)
        res.add_check("sigmas", batch.sigmas, V.none_or_list)
        res.add_check("n_tokens", batch.n_tokens, V.none_or_positive_int)
        return res

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        res = VerificationResult()
        res.add_check("timesteps", batch.timesteps, [V.is_tensor, V.with_dims(1)])
        return res


class Cosmos25TimestepPreparationStage(TimestepPreparationStage):
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        sched = self.scheduler
        params = inspect.signature(sched.set_timesteps).parameters
        kw: dict = {}
        if "shift" in params:
            kw["shift"] = fastvideo_args.pipeline_config.flow_shift
        if "use_karras_sigmas" in params:
            kw["use_karras_sigmas"] = True
        elif "use_kerras_sigma" in params:
            kw["use_kerras_sigma"] = True

        sched.set_timesteps(batch.num_inference_steps, device=get_local_torch_device(), **kw)
        batch.timesteps = sched.timesteps
        return batch


class SD35TimestepPreparationStage(TimestepPreparationStage):
    @staticmethod
    def _calculate_mu(
        image_seq_len: int,
        base_seq_len: int = 256,
        max_seq_len: int = 4096,
        base_shift: float = 0.5,
        max_shift: float = 1.15,
    ) -> float:
        slope = (max_shift - base_shift) / (max_seq_len - base_seq_len)
        return slope * (float(image_seq_len) - base_seq_len) + base_shift

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        params = inspect.signature(self.scheduler.set_timesteps).parameters
        cfg = getattr(self.scheduler, "config", None)
        if "mu" in params and cfg is not None and bool(getattr(cfg, "use_dynamic_shifting", False)):
            patch = getattr(fastvideo_args.pipeline_config.dit_config.arch_config, "patch_size", None)
            ratio = getattr(fastvideo_args.pipeline_config.vae_config.arch_config, "spatial_compression_ratio", None)
            if not isinstance(patch, int) or not isinstance(ratio, int):
                raise TypeError("SD3.5 dynamic shifting requires integer patch_size and spatial_compression_ratio.")
            if batch.height is None or batch.width is None:
                raise ValueError("height/width must be set before timesteps.")

            seq_len = ((batch.height // ratio) // patch) * ((batch.width // ratio) // patch)
            mu = self._calculate_mu(
                image_seq_len=seq_len,
                base_seq_len=int(getattr(cfg, "base_image_seq_len", 256)),
                max_seq_len=int(getattr(cfg, "max_image_seq_len", 4096)),
                base_shift=float(getattr(cfg, "base_shift", 0.5)),
                max_shift=float(getattr(cfg, "max_shift", 1.15)),
            )
            batch.n_tokens = None
            self.scheduler.set_timesteps(batch.num_inference_steps, device=get_local_torch_device(), mu=mu)
            batch.timesteps = self.scheduler.timesteps
            return batch

        return super().forward(batch, fastvideo_args)
