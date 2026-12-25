# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from fastvideo.api.schema import ContinuationState

_STANDARD_RESULT_FIELDS = (
    "prompt_index",
    "samples",
    "frames",
    "audio",
    "audio_sample_rate",
    "size",
    "generation_time",
    "logging_info",
    "trajectory",
    "trajectory_timesteps",
    "trajectory_decoded",
    "video_path",
    "peak_memory_mb",
    "state",
)
_KNOWN_LEGACY_KEYS = frozenset((*_STANDARD_RESULT_FIELDS, "prompt", "prompts"))


@dataclass
class GenerationResult:
    prompt: str | None = None
    prompt_index: int | None = None
    samples: Any | None = None
    frames: Any | None = None
    audio: Any | None = None
    audio_sample_rate: int | None = None
    size: tuple[int, int, int] | None = None
    generation_time: float | None = None
    logging_info: Any | None = None
    trajectory: Any | None = None
    trajectory_timesteps: Any | None = None
    trajectory_decoded: Any | None = None
    video_path: str | None = None
    peak_memory_mb: float | None = None
    state: ContinuationState | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_legacy_result(cls, result: Mapping[str, Any]) -> GenerationResult:
        prompt_val = result.get("prompt")
        if prompt_val is None:
            prompt_val = result.get("prompts")
        kwargs = {name: result.get(name) for name in _STANDARD_RESULT_FIELDS}
        extras = {k: v for k, v in result.items() if k not in _KNOWN_LEGACY_KEYS}
        return cls(prompt=prompt_val, extra=extras, **kwargs)

    def to_legacy_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"prompts": self.prompt}
        for name in _STANDARD_RESULT_FIELDS:
            if name in ("prompt_index", "state"):
                continue
            payload[name] = getattr(self, name)
        if self.prompt_index is not None:
            payload["prompt_index"] = self.prompt_index
            payload["prompt"] = self.prompt
        if self.state is not None:
            payload["state"] = self.state
        payload.update(self.extra)
        return payload


VideoResult = GenerationResult


@dataclass
class VideoProgressEvent:
    step: int
    total_steps: int
    stage: str = "denoise"


@dataclass
class VideoPartialEvent:
    frames: Any
    index: int


@dataclass
class VideoFinalEvent:
    video_bytes: bytes | None = None
    tensor: Any | None = None
    frames: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    continuation_state: ContinuationState | None = None
    result: VideoResult | None = None


VideoEvent = VideoProgressEvent | VideoPartialEvent | VideoFinalEvent

__all__ = [
    "GenerationResult",
    "VideoEvent",
    "VideoFinalEvent",
    "VideoPartialEvent",
    "VideoProgressEvent",
    "VideoResult",
]
