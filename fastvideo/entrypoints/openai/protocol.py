# Adapted from SGLang
# (https://github.com/sgl-project/sglang/blob/main/python/sglang/multimodal_gen/runtime/entrypoints/openai/protocol.py)
from __future__ import annotations

import time
import uuid
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

_I64_MIN, _I64_MAX = -(1 << 63), (1 << 63) - 1
DEFAULT_FPS = 24

SizeStr = Annotated[str, StringConstraints(pattern=r"^\d+x\d+$")]
SecondStr = Annotated[str, StringConstraints(pattern=r"^[1-9]\d*$")]
_PosI64 = Annotated[int, Field(ge=1, le=_I64_MAX)]
_OptPosI64 = _PosI64 | None
_OptCfg = Annotated[float, Field(ge=0.0, le=20.0)] | None
_OptPosF = Annotated[float, Field(gt=0.0)] | None
_OptNonNegF = Annotated[float, Field(ge=0.0)] | None
_NonEmpty = Annotated[str, Field(min_length=1)]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ImageResponseData(BaseModel):
    b64_json: str | None = None
    url: str | None = None
    revised_prompt: str | None = None
    file_path: str | None = None


class ImageResponse(BaseModel):
    id: str
    created: int = Field(default_factory=lambda: int(time.time()))
    data: list[ImageResponseData]
    peak_memory_mb: float | None = None
    inference_time_s: float | None = None


class ImageGenerationsRequest(BaseModel):
    prompt: str
    model: str | None = None
    n: int | None = 1
    quality: str | None = "auto"
    response_format: str | None = "url"
    size: str | None = "1024x1024"
    style: str | None = "vivid"
    background: str | None = "auto"
    output_format: str | None = None
    user: str | None = None
    num_inference_steps: int | None = None
    guidance_scale: float | None = None
    true_cfg_scale: float | None = None
    seed: int | None = 1024
    negative_prompt: str | None = None
    enable_teacache: bool | None = False


class VideoGenerationStatus(str, Enum):
    QUEUED = "queued"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


class VideoParams(BaseModel):
    width: _OptPosI64 = None
    height: _OptPosI64 = None
    num_frames: _OptPosI64 = None
    fps: _OptPosI64 = None

    @property
    def size(self) -> str | None:
        return f"{self.width}x{self.height}" if self.width is not None and self.height is not None else None


class FileImageReference(_StrictModel):
    file_id: str


class UrlImageReference(_StrictModel):
    image_url: _NonEmpty


ImageReference = UrlImageReference | FileImageReference


class FileVideoReference(_StrictModel):
    file_id: str


class UrlVideoReference(_StrictModel):
    video_url: _NonEmpty


VideoReference = UrlVideoReference | FileVideoReference


class UrlAudioReference(_StrictModel):
    audio_url: _NonEmpty


AudioReference = UrlAudioReference


class VideoGenerationRequest(_StrictModel):
    prompt: _NonEmpty
    model: str | None = None
    seconds: _PosI64 | SecondStr | None = None
    size: SizeStr | None = None
    image_reference: ImageReference | list[ImageReference] | None = None
    video_reference: VideoReference | list[VideoReference] | None = None
    audio_reference: AudioReference | list[AudioReference] | None = None
    input_reference: str | None = None
    reference_url: str | None = None
    video_path: str | None = None
    video_url: str | None = None
    continuation_video: str | None = None
    video_params: VideoParams | None = None
    user: str | None = None
    task: str | None = None
    width: _OptPosI64 = None
    height: _OptPosI64 = None
    fps: _OptPosI64 = None
    num_frames: _OptPosI64 = None
    aspect_ratio: str | None = None
    short_edge: _OptPosI64 = None
    num_outputs_per_prompt: Annotated[int, Field(ge=1, le=10)] = 1
    n: Annotated[int, Field(ge=1, le=10)] | None = None
    start_time_seconds: _OptNonNegF = None
    audio_start_in_s: _OptNonNegF = None
    audio_end_in_s: _OptPosF = None
    quality: Literal["auto", "default", "standard", "hd"] | None = None
    negative_prompt: str | None = None
    num_inference_steps: Annotated[int, Field(ge=1, le=200)] | None = None
    guidance_scale: _OptCfg = None
    guidance_scale_2: _OptCfg = None
    boundary_ratio: Annotated[float, Field(ge=0.0, le=1.0)] | None = None
    flow_shift: float | None = None
    true_cfg_scale: _OptCfg = None
    seed: Annotated[int, Field(ge=_I64_MIN, le=_I64_MAX)] | None = None
    generate_sound: bool = False
    sound_duration: _OptPosF = None
    enable_teacache: bool = False
    max_sequence_length: Annotated[int, Field(ge=1)] | None = None
    enable_frame_interpolation: bool = False
    frame_interpolation_exp: _PosI64 = 1
    frame_interpolation_scale: Annotated[float, Field(gt=0.0)] = 1.0
    frame_interpolation_model_path: str | None = None
    lora: dict[str, Any] | None = None
    extra_params: dict[str, Any] | None = None
    return_draft_bundle: bool = False
    draft_bundle: str | None = None

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must not be empty")
        return value

    def resolve_video_params(self) -> VideoParams:
        vp = self.video_params
        w = self.width or (vp.width if vp else None)
        h = self.height or (vp.height if vp else None)
        fps = self.fps or (vp.fps if vp else None) or DEFAULT_FPS
        frames = self.num_frames or (vp.num_frames if vp else None)
        if self.size is not None:
            w, h = (int(x) for x in self.size.split("x", 1))
        if frames is None and self.seconds is not None:
            frames = int(self.seconds) * fps
        return VideoParams(width=w, height=h, fps=fps, num_frames=frames)

    @property
    def resolved_num_outputs(self) -> int:
        return self.num_outputs_per_prompt if self.n is None else self.n


VideoGenerationsRequest = VideoGenerationRequest


class VideoError(BaseModel):
    code: int | str = 500
    message: str


class VideoResponse(BaseModel):
    id: str
    object: Literal["video"] = "video"
    model: str = ""
    prompt: str = ""
    status: VideoGenerationStatus = VideoGenerationStatus.QUEUED
    progress: int = 0
    created_at: int = Field(default_factory=lambda: int(time.time()))
    size: SizeStr | None = None
    seconds: SecondStr = "4"
    quality: str = "default"
    url: str | None = None
    remixed_from_video_id: str | None = None
    expires_at: int | None = None
    file_path: str | None = None
    file_name: str | None = None
    media_type: Literal["video/mp4", "audio/wav"] = "video/mp4"
    completed_at: int | None = None
    error: VideoError | None = None
    peak_memory_mb: float | None = None
    inference_time_s: float | None = None
    stage_durations: dict[str, float] = Field(default_factory=dict)


class VideoDeleteResponse(BaseModel):
    id: str
    deleted: bool
    object: Literal["video.deleted"] = "video.deleted"


class VideoListResponse(BaseModel):
    data: list[VideoResponse]
    first_id: str | None = None
    last_id: str | None = None
    has_more: bool = False
    object: Literal["list"] = "list"


def generate_request_id() -> str:
    return uuid.uuid4().hex
