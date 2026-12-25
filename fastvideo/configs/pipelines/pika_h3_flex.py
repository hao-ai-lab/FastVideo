# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from fastvideo.configs.models.dits.pika_h3_flex import PikaH3FlexDiTConfig
from fastvideo.configs.pipelines.minimax_h3 import MiniMaxH3PipelineConfig

if TYPE_CHECKING:
    from fastvideo.api.sampling_param import SamplingParam
    from fastvideo.api.schema import GenerationRequest

PIKA_DENOISING_STEPS: tuple[int, ...] = (1000, 750, 500, 250, 100, 40)
PIKA_VIDEO_SCHEDULER_SHIFT = 12.0
PIKA_AUDIO_SCHEDULER_SHIFT = 3.0
PIKA_RESOLUTION_TIERS: tuple[str, ...] = ("p480", "p768")
PIKA_DEFAULT_RESOLUTION_TIER = "p768"


@dataclass
class PikaH3FlexPipelineConfig(MiniMaxH3PipelineConfig):
    dit_config: PikaH3FlexDiTConfig = field(default_factory=PikaH3FlexDiTConfig)
    pika_resolution_tier: str = PIKA_DEFAULT_RESOLUTION_TIER
    pika_denoising_steps: tuple[int, ...] = PIKA_DENOISING_STEPS

    def check_pipeline_config(self) -> None:
        super().check_pipeline_config()
        if self.pika_resolution_tier not in PIKA_RESOLUTION_TIERS:
            raise ValueError(
                f"Pika H3 Flex supports resolution tiers {list(PIKA_RESOLUTION_TIERS)}; "
                f"got {self.pika_resolution_tier!r}."
            )
        if tuple(self.pika_denoising_steps) != PIKA_DENOISING_STEPS:
            raise ValueError(
                f"Pika H3 Flex's adapter contract fixes the denoising ladder at "
                f"{list(PIKA_DENOISING_STEPS)}; got {list(self.pika_denoising_steps)}."
            )
        if self.dmd_denoising_steps is not None:
            raise ValueError(
                "Pika H3 Flex uses its own six-forward re-noise schedule; dmd_denoising_steps must remain unset."
            )
        if self.pdd_step_indices is not None:
            raise ValueError("Pika H3 Flex is not a FastH3 PDD student; pdd_step_indices must remain unset.")

    def apply_request_constraints(self, request: GenerationRequest, sampling_param: SamplingParam) -> SamplingParam:
        from fastvideo.api.compat import explicit_request_updates

        overrides = explicit_request_updates(request)
        fixed_steps = len(PIKA_DENOISING_STEPS)
        req_steps = overrides.get("num_inference_steps", fixed_steps)
        if req_steps != fixed_steps:
            raise ValueError(
                f"Pika H3 Flex runs exactly {fixed_steps} transformer forwards; the request sets "
                f"num_inference_steps={req_steps}. The six-step ladder is part of the adapter "
                "contract, not a quality/speed knob."
            )
        sampling_param.num_inference_steps = fixed_steps

        req_h, req_w = overrides.get("height"), overrides.get("width")
        if (req_h is None) ^ (req_w is None):
            raise ValueError(
                "Pika H3 Flex `height` and `width` must be passed together, or neither; "
                f"the request sets height={req_h}, width={req_w}."
            )
        if req_h is None:
            from fastvideo.pipelines.basic.pika_h3_flex.buckets import DEFAULT_ASPECT, canvas_for_aspect

            sampling_param.height, sampling_param.width = canvas_for_aspect(DEFAULT_ASPECT, self.pika_resolution_tier)
        return sampling_param


__all__ = [
    "PIKA_AUDIO_SCHEDULER_SHIFT",
    "PIKA_DEFAULT_RESOLUTION_TIER",
    "PIKA_DENOISING_STEPS",
    "PIKA_RESOLUTION_TIERS",
    "PIKA_VIDEO_SCHEDULER_SHIFT",
    "PikaH3FlexPipelineConfig",
]
