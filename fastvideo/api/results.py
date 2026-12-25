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


# Alias the canonical result type; matches the public docs.
VideoResult = GenerationResult


@dataclass
class VideoProgressEvent:
    """Per-step progress event emitted by :meth:`VideoGenerator.generate_async`.

    Consumers treat these as best-effort telemetry; ``total_steps`` is
    the count the pipeline reported at the start of the run, not a
    rolling estimate.
    """

    step: int
    total_steps: int
    stage: str = "denoise"
    """Logical stage name (``denoise`` | ``refine`` | ``decode`` | …)."""


@dataclass
class VideoPartialEvent:
    """Chunk of decoded frames ready for streaming.

    Emitted only on the streaming path; the aggregated code path never
    yields partials. ``frames`` is a numpy ``(N, H, W, 3)`` uint8
    ndarray; ``index`` is a monotonic chunk index starting at 0.
    """

    frames: Any
    index: int


@dataclass
class VideoFinalEvent:
    """Terminal event carrying the generated video and metadata.

    Exactly one ``VideoFinalEvent`` is emitted per request. When
    ``request.output.return_state`` is True the event also carries the
    :class:`ContinuationState` the caller needs to resume.
    """

    video_bytes: bytes | None = None
    tensor: Any | None = None
    frames: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    continuation_state: ContinuationState | None = None
    result: VideoResult | None = None
    """The full :class:`VideoResult` for callers that want everything.

    Streaming consumers typically only care about ``frames`` /
    ``continuation_state``; keeping the full result here avoids a
    second code path."""


VideoEvent = VideoProgressEvent | VideoPartialEvent | VideoFinalEvent
"""Union of every event :meth:`VideoGenerator.generate_async` yields.

Consumers match by ``isinstance`` rather than ``type`` so subclasses
(e.g. a future ``VideoAudioSegmentEvent``) slot in without breaking
existing code."""

__all__ = [
    "GenerationResult",
    "VideoEvent",
    "VideoFinalEvent",
    "VideoPartialEvent",
    "VideoProgressEvent",
    "VideoResult",
]
