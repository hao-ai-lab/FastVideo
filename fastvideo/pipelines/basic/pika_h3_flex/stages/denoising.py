# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch

from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.pipelines.basic.minimax_h3.stages.minimax_h3_denoising import MiniMaxH3DenoisingStage
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch


def request_seed(batch: ForwardBatch) -> int:
    if batch.seed is not None:
        return int(batch.seed)
    gen = batch.generator
    if isinstance(gen, list):
        gen = gen[0] if gen else None
    return 0 if gen is None else int(gen.initial_seed())


class PikaH3FlexDenoisingStage(MiniMaxH3DenoisingStage):
    """Six full-model forwards over Pika's clean-time ladder.

    Pika's adapter is not a PDD student: every rung is an ordinary transformer
    forward.  What differs from MiniMax-H3 is the ladder and the re-noise step,
    which draws fresh Gaussian noise from a generator seeded ``seed + 1``.
    """

    def _configure_schedules(
        self,
        batch: ForwardBatch,
        fastvideo_args: FastVideoArgs,
        device: torch.device,
    ):
        steps = list(fastvideo_args.pipeline_config.pika_denoising_steps)
        if batch.num_inference_steps != len(steps):
            raise ValueError(f"Pika H3 Flex needs {len(steps)} transformer forwards plus the terminal zero, "
                             f"got num_inference_steps={batch.num_inference_steps}.")
        for sched in (self.scheduler, self.audio_scheduler):
            if not getattr(sched, "stochastic_sampling", False):
                raise ValueError("Pika H3 Flex needs the released stochastic (re-noise) scheduler; "
                                 f"{type(sched).__name__} did not load stochastic_sampling=true.")
        self._set_shifted_schedule(steps, len(steps) + 1, device, label="Pika H3 Flex")
        return None

    @torch.no_grad()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        gen = torch.Generator(device=get_local_torch_device()).manual_seed(request_seed(batch) + 1)
        self.scheduler.set_noise_generator(gen)
        self.audio_scheduler.set_noise_generator(gen)
        return super().forward(batch, fastvideo_args)


__all__ = ["PikaH3FlexDenoisingStage", "request_seed"]
