# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The MiniMax and HuggingFace Teams.

from __future__ import annotations

from dataclasses import dataclass, replace
from numbers import Integral
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image

if TYPE_CHECKING:
    from fastvideo.pipelines.basic.minimax_h3.reference import MiniMaxH3PreparedReference

MINIMAX_H3_VIDEO_TAG = 0
MINIMAX_H3_TEXT_TAG = 1
MINIMAX_H3_AUDIO_TAG = 2

MINIMAX_H3_FPS = 24
MINIMAX_H3_SHORT_EDGE = 768
MINIMAX_H3_MAX_PIXELS = 768 * 1344
MINIMAX_H3_CANVAS_MULTIPLE = 32
# Served resolution tiers: (short edge, pixel cap). 480p keeps the released 832x480 area.
MINIMAX_H3_RESOLUTION_TIERS = {"480p": (480, 832 * 480), "768p": (MINIMAX_H3_SHORT_EDGE, MINIMAX_H3_MAX_PIXELS)}
MINIMAX_H3_MIN_ASPECT_RATIO = 1 / 4
MINIMAX_H3_MAX_ASPECT_RATIO = 4
MINIMAX_H3_MIN_DURATION = 5.0
MINIMAX_H3_MAX_DURATION = 15.0
MINIMAX_H3_FRAMES_PER_CHUNK = 17
MINIMAX_H3_LATENTS_PER_CHUNK = 5
MINIMAX_H3_TEXT_ENCODER_LAYER = 50
MINIMAX_H3_VISION_START_TOKEN = "<|vision_start|>"
MINIMAX_H3_IMAGE_PAD_TOKEN = "<|image_pad|>"
MINIMAX_H3_VIDEO_PAD_TOKEN = "<|video_pad|>"
MINIMAX_H3_VISION_END_TOKEN = "<|vision_end|>"
MINIMAX_H3_AUDIO_LATENTS_PER_SECOND = 40
MINIMAX_H3_AUDIO_CHANNELS = 2
MINIMAX_H3_KEYFRAME_NOISE_AUG = 0.999
MINIMAX_H3_KEYFRAME_ENCODE_SEED = 42

_PATCH_SIZE_CACHE: dict[int, tuple[int, int, int]] = {}


def h3_dit_patch_size(fastvideo_args: Any) -> tuple[int, int, int]:
    """Read DiT patch size from pipeline config, not live transformer weights."""
    dit_config = getattr(getattr(fastvideo_args, "pipeline_config", None), "dit_config", None)
    cached = _PATCH_SIZE_CACHE.get(id(dit_config)) if dit_config is not None else None
    if cached is not None:
        return cached
    patch_size = getattr(dit_config, "patch_size", None)
    if patch_size is None:
        raise ValueError("MiniMax-H3 requires pipeline_config.dit_config.patch_size.")
    axes = tuple(int(axis) for axis in patch_size)
    if len(axes) != 3 or min(axes) <= 0:
        raise ValueError(f"MiniMax-H3 patch_size must be three positive ints, got {patch_size!r}.")
    _PATCH_SIZE_CACHE[id(dit_config)] = values = (axes[0], axes[1], axes[2])
    return values


def h3_latent_channels(model_config: Any, name: str) -> int:
    """Read VAE latent width from arch config, not a live VAE proxy."""
    value = getattr(getattr(model_config, "arch_config", None), "latent_channels", None)
    if value is None:
        raise ValueError(f"MiniMax-H3 requires {name}.arch_config.latent_channels")
    return int(value)


MINIMAX_H3_ROPE_FRAME_RESCALE = 5.0 / 3.0
MINIMAX_H3_ROPE_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)
_ROPE_SPATIAL_SCALE = 32


@dataclass(frozen=True)
class MiniMaxH3PackedLayout:
    """One packed joint sequence and the geometry needed to interpret it."""

    sequence_length: int
    position_ids: torch.Tensor
    token_tags: torch.Tensor
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    text_indices: torch.Tensor
    num_condition_video_rows: int
    num_condition_audio_rows: int
    num_video_latent_frames: int
    latent_height: int
    latent_width: int
    num_audio_latents: int
    # Ref2VA only: (kind, row_count, latent_shape) spans in packed order, covering exactly the rows between the text
    # tokens and the target audio. kind is "audio" / "image" / "video" / "continuation"; latent_shape is the raw latent
    # (frames, height, width), or (0, 0, 0) for audio rows. A video reference with sound contributes its audio span
    # before its video span. VSA-H3 uses them to 3-D-tile (and sparsify) reference-video regions.
    reference_segments: tuple[tuple[str, int, tuple[int, int, int]], ...] = ()
    # Capacity rows trail all real modalities and have no output indices.
    pad_tokens: int = 0

    @property
    def real_sequence_length(self) -> int:
        return self.sequence_length - self.pad_tokens

    @property
    def valid(self) -> torch.Tensor:
        return torch.arange(self.sequence_length, device=self.token_tags.device) < self.real_sequence_length

    def __post_init__(self) -> None:
        _validate_packed_rows(self)


# Position IDs are copied from the children, so every document restarts its
@dataclass(frozen=True)
class MiniMaxH3PackedBatchLayout:
    """Several independent H3 documents concatenated into one DiT stream.

    Every child remains an independent document: attention backends must use :attr:`document_lengths` as
    block-diagonal boundaries, and every document restarts its own RoPE coordinate system.
    """

    documents: tuple[MiniMaxH3PackedLayout, ...]
    sequence_length: int
    document_offsets: tuple[int, ...]
    document_lengths: tuple[int, ...]
    text_lengths: tuple[int, ...]
    position_ids: torch.Tensor
    token_tags: torch.Tensor
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    text_indices: torch.Tensor
    pad_tokens: int = 0

    @property
    def real_sequence_length(self) -> int:
        return self.sequence_length - self.pad_tokens

    @property
    def valid(self) -> torch.Tensor:
        return torch.arange(self.sequence_length, device=self.token_tags.device) < self.real_sequence_length

    def __post_init__(self) -> None:
        _validate_packed_rows(self)
        if any(document.pad_tokens for document in self.documents):
            raise ValueError("Padding must trail the entire packed sequence, not individual documents")
        if len(self.documents) < 2:
            raise ValueError("A packed H3 batch must contain at least two documents")
        if len(self.document_offsets) != len(self.documents) + 1 or self.document_offsets[0] != 0:
            raise ValueError("document_offsets must contain one leading zero and one end offset per document")
        if self.document_offsets[-1] != self.real_sequence_length:
            raise ValueError("The final H3 document offset must equal the real sequence length (before padding)")
        if tuple(end - start for start, end in zip(self.document_offsets[:-1], self.document_offsets[1:],
                                                   strict=True)) != self.document_lengths:
            raise ValueError("H3 document offsets and lengths disagree")
        if sum(self.text_lengths) != int(self.text_indices.numel()):
            raise ValueError("H3 packed-batch text lengths do not cover text_indices")


@dataclass(frozen=True)
class MiniMaxH3ContinuationLayout:
    """Latent geometry of a continuation clip (``reference.MiniMaxH3PreparedContinuation``)."""

    num_latent_frames: int
    # 0 for a clip without a soundtrack.
    num_audio_latents: int


def _validate_packed_rows(layout: MiniMaxH3PackedLayout | MiniMaxH3PackedBatchLayout) -> None:
    if type(layout.pad_tokens) is not int or layout.pad_tokens < 0:
        raise ValueError("pad_tokens must be a non-negative integer")
    real_tokens = sum(indices.numel() for indices in (layout.video_indices, layout.audio_indices, layout.text_indices))
    if real_tokens != layout.real_sequence_length or real_tokens <= 0:
        raise ValueError("H3 real token counts must be exact, with capacity padding appended")
    if layout.position_ids.shape != (layout.sequence_length,
                                     3) or layout.token_tags.shape != (layout.sequence_length, ):
        raise ValueError("H3 positions and token tags must cover real tokens and trailing padding")


def pad_packed_sequence(
    layout: MiniMaxH3PackedLayout | MiniMaxH3PackedBatchLayout,
    pad_tokens: int,
) -> MiniMaxH3PackedLayout | MiniMaxH3PackedBatchLayout:
    """Append inert rows without changing any real position or modality index.

    Padding uses an existing AdaLN tag/time; its validity comes from the layout, never from token tags.
    """
    if type(pad_tokens) is not int or pad_tokens < 0:
        raise ValueError("pad_tokens must be a non-negative integer")
    if layout.pad_tokens:
        raise ValueError("The H3 sequence already has capacity padding")
    if not pad_tokens:
        return layout
    return replace(
        layout,
        sequence_length=layout.sequence_length + pad_tokens,
        pad_tokens=pad_tokens,
        position_ids=F.pad(layout.position_ids, (0, 0, 0, pad_tokens)),
        token_tags=F.pad(layout.token_tags, (0, pad_tokens)),
    )


def build_packed_batch_sequence(documents: tuple[MiniMaxH3PackedLayout, ...], ) -> MiniMaxH3PackedBatchLayout:
    """Concatenate independent T2VA document layouts without changing them."""
    if len(documents) < 2:
        raise ValueError("Cross-sample sequence packing requires at least two H3 documents")
    if any(document.num_condition_video_rows or document.num_condition_audio_rows or document.reference_segments
           for document in documents):
        raise ValueError("Cross-sample sequence packing currently supports T2VA documents only")

    offsets = [0]
    for document in documents:
        offsets.append(offsets[-1] + document.sequence_length)

    def shifted(name: str) -> torch.Tensor:
        return torch.cat(
            [getattr(document, name) + offset for document, offset in zip(documents, offsets[:-1], strict=True)])

    return MiniMaxH3PackedBatchLayout(
        documents=documents,
        sequence_length=offsets[-1],
        document_offsets=tuple(offsets),
        document_lengths=tuple(document.sequence_length for document in documents),
        text_lengths=tuple(int(document.text_indices.numel()) for document in documents),
        position_ids=torch.cat([document.position_ids for document in documents], dim=0),
        token_tags=torch.cat([document.token_tags for document in documents], dim=0),
        video_indices=shifted("video_indices"),
        audio_indices=shifted("audio_indices"),
        text_indices=shifted("text_indices"),
    )


def resolve_canvas_size(
    aspect_width: float,
    aspect_height: float,
    *,
    short_edge: int = MINIMAX_H3_SHORT_EDGE,
    max_pixels: int = MINIMAX_H3_MAX_PIXELS,
) -> tuple[int, int]:
    """Resolve a canvas from an aspect ratio and a tier's short-edge/area rules.

    The defaults are the released MiniMax-H3 768p rule.  Pika H3 Flex passes its
    own 480p/768p tier values through the keyword arguments.
    """
    if aspect_width <= 0 or aspect_height <= 0:
        raise ValueError(f"The aspect ratio must be positive, got {aspect_width}:{aspect_height}.")
    if short_edge <= 0 or max_pixels <= 0:
        raise ValueError(f"Canvas short_edge and max_pixels must be positive, got {short_edge}, {max_pixels}.")
    ratio = aspect_width / aspect_height
    if not MINIMAX_H3_MIN_ASPECT_RATIO <= ratio <= MINIMAX_H3_MAX_ASPECT_RATIO:
        raise ValueError(f"MiniMax-H3 supports aspect ratios from 1:4 to 4:1, got {aspect_width}:{aspect_height}.")

    width, height = (short_edge * ratio, float(short_edge)) if ratio >= 1 else (float(short_edge), short_edge / ratio)
    area = width * height
    if area > max_pixels:
        scale = (max_pixels / area)**0.5
        width, height = width * scale, height * scale
    multiple = MINIMAX_H3_CANVAS_MULTIPLE
    return max(multiple, round(height / multiple) * multiple), max(multiple, round(width / multiple) * multiple)


def align_num_frames(num_frames: int) -> int:
    if num_frames < 1:
        raise ValueError(f"`num_frames` must be positive, got {num_frames}.")
    return num_frames + (MINIMAX_H3_LATENTS_PER_CHUNK - num_frames) % MINIMAX_H3_FRAMES_PER_CHUNK


# Duration limits are seconds; requests are validated against the aligned buckets
# they map to. The 15-second target (360 frames) pads to 362 on the causal-VAE
# grid, so 362 is the largest accepted bucket.
MINIMAX_H3_MIN_ALIGNED_FRAMES = align_num_frames(int(MINIMAX_H3_MIN_DURATION * MINIMAX_H3_FPS))
MINIMAX_H3_MAX_ALIGNED_FRAMES = align_num_frames(int(MINIMAX_H3_MAX_DURATION * MINIMAX_H3_FPS))


def video_latent_num_frames(num_frames: int) -> int:
    if num_frames % MINIMAX_H3_FRAMES_PER_CHUNK != MINIMAX_H3_LATENTS_PER_CHUNK:
        raise ValueError(f"`num_frames` must be of the form 17 * n + 5, got {num_frames}.")
    return (num_frames - MINIMAX_H3_LATENTS_PER_CHUNK) // MINIMAX_H3_FRAMES_PER_CHUNK * MINIMAX_H3_LATENTS_PER_CHUNK + 2


def audio_latent_num_frames(num_frames: int) -> int:
    return int(round(num_frames / MINIMAX_H3_FPS * MINIMAX_H3_AUDIO_LATENTS_PER_SECOND))


def prepare_keyframe_image(image: Image.Image, height: int, width: int, stretch: bool) -> Image.Image:
    if image.size == (width, height):
        return image
    if stretch:
        return image.resize((width, height), Image.Resampling.LANCZOS)
    scale = max(width / image.size[0], height / image.size[1])
    resized_size = (max(width, round(image.size[0] * scale)), max(height, round(image.size[1] * scale)))
    left, top = max(0, (resized_size[0] - width) // 2), max(0, (resized_size[1] - height) // 2)
    return image.resize(resized_size, Image.Resampling.LANCZOS).crop((left, top, left + width, top + height))


def patchify_video_latents(latents: torch.Tensor, patch_size: tuple[int, int, int]) -> torch.Tensor:
    patch_t, patch_h, patch_w = patch_size
    batch_size, channels, num_frames, height, width = latents.shape
    if num_frames % patch_t or height % patch_h or width % patch_w:
        raise ValueError(f"Latents of shape {tuple(latents.shape)} are not divisible by the patch {patch_size}.")
    latents = latents.reshape(batch_size, channels, num_frames // patch_t, patch_t, height // patch_h, patch_h,
                              width // patch_w, patch_w)
    # Channel-major patch features are a checkpoint contract; do not use einops's common patch-major order.
    latents = latents.permute(0, 2, 4, 6, 1, 3, 5, 7)
    return latents.reshape(-1, channels * patch_t * patch_h * patch_w).contiguous()


def unpatchify_video_tokens(
    rows: torch.Tensor,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    channels: int,
    patch_size: tuple[int, int, int],
) -> torch.Tensor:
    patch_t, patch_h, patch_w = patch_size
    rows = rows.reshape(-1, num_latent_frames // patch_t, latent_height // patch_h, latent_width // patch_w, channels,
                        patch_t, patch_h, patch_w)
    rows = rows.permute(0, 4, 1, 5, 2, 6, 3, 7)
    return rows.reshape(-1, channels, num_latent_frames, latent_height, latent_width).contiguous()


def unpack_audio_tokens(rows: torch.Tensor, num_audio_latents: int) -> torch.Tensor:
    return rows.reshape(MINIMAX_H3_AUDIO_CHANNELS, num_audio_latents, rows.shape[-1]).permute(0, 2, 1).contiguous()


def spatial_position_grid(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    # NumPy endpoint=False and float64 are part of the reference RoPE coordinate arithmetic.
    grid = np.linspace(left, left + ratio, dim // patch, endpoint=False) * _ROPE_SPATIAL_SCALE
    return torch.from_numpy(grid).to(torch.float64)


def _frame_spans(num_latent_frames: int) -> list[float]:
    return [
        MINIMAX_H3_ROPE_FRAME_RESCALE *
        MINIMAX_H3_ROPE_FRAMES_PER_LATENT[index % len(MINIMAX_H3_ROPE_FRAMES_PER_LATENT)]
        for index in range(num_latent_frames)
    ]


def temporal_position_grid(num_latent_frames: int, origin: float) -> torch.Tensor:
    spans = torch.tensor(_frame_spans(num_latent_frames), dtype=torch.float64)
    return origin + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def _temporal_position_span(num_latent_frames: int) -> float:
    # Preserve NumPy's pairwise summation: sequential torch summation diverges in the final ulp for longer clips.
    spans = np.ones(num_latent_frames, dtype=np.float64) * MINIMAX_H3_ROPE_FRAME_RESCALE
    for index, frames in enumerate(MINIMAX_H3_ROPE_FRAMES_PER_LATENT):
        spans[index::len(MINIMAX_H3_ROPE_FRAMES_PER_LATENT)] *= frames
    return float(spans.sum())


def _reference_temporal_span(num_latent_frames: int) -> float:
    """Advance the Ref2VA clock using its required sequential summation order."""
    return sum(_frame_spans(num_latent_frames))


def _check_text_token_tags(text_token_tags: torch.Tensor, message: str) -> None:
    if text_token_tags.ndim != 1:
        raise ValueError(f"text_token_tags must be one-dimensional, got {tuple(text_token_tags.shape)}.")
    valid_text_tags = (text_token_tags == MINIMAX_H3_TEXT_TAG) | (text_token_tags == MINIMAX_H3_VIDEO_TAG)
    if not bool(valid_text_tags.all()):
        raise ValueError(message)


def _frame_position_grid(latent_height: int, latent_width: int, patch_h: int,
                         patch_w: int) -> tuple[torch.Tensor, torch.Tensor]:
    sqrt_area = np.sqrt(latent_height * latent_width)
    height_grid = spatial_position_grid(latent_height, patch_h, sqrt_area)
    width_grid = spatial_position_grid(latent_width, patch_w, sqrt_area)
    grids = torch.meshgrid(height_grid, width_grid, indexing="ij")
    return torch.stack([grid.reshape(-1) for grid in grids], dim=-1), width_grid


def _fill_audio_positions(position_ids: torch.Tensor, rows: slice, num_audio_latents: int, rotary_time: float,
                          width_grid: torch.Tensor) -> None:
    time = rotary_time + torch.arange(num_audio_latents, dtype=torch.float64)
    position_ids[rows, 0] = time.repeat(MINIMAX_H3_AUDIO_CHANNELS)
    position_ids[rows, 2] = torch.cat(
        [torch.full((num_audio_latents, ), float(width_grid[edge]), dtype=torch.float64) for edge in (0, -1)])


def _fill_video_positions(position_ids: torch.Tensor, rows: slice, num_latent_frames: int, rotary_time: float,
                          frame_grid: torch.Tensor) -> None:
    video_positions = torch.empty(num_latent_frames, frame_grid.shape[0], 3, dtype=torch.float64)
    video_positions[:, :, 0] = temporal_position_grid(num_latent_frames, rotary_time)[:, None]
    video_positions[:, :, 1:] = frame_grid[None]
    position_ids[rows] = video_positions.reshape(-1, 3)


def _pack_token_tags(sequence_length: int, text_token_tags: torch.Tensor, audio_indices: torch.Tensor,
                     video_indices: torch.Tensor) -> torch.Tensor:
    token_tags = torch.empty(sequence_length, dtype=torch.long)
    token_tags[:text_token_tags.shape[0]] = text_token_tags.to(device=token_tags.device, dtype=torch.long)
    token_tags[audio_indices] = MINIMAX_H3_AUDIO_TAG
    token_tags[video_indices] = MINIMAX_H3_VIDEO_TAG
    return token_tags


def build_packed_sequence(
        text_token_tags: torch.Tensor,
        num_latent_frames: int,
        latent_height: int,
        latent_width: int,
        num_audio_latents: int,
        patch_size: tuple[int, int, int],
        keyframe_anchors: tuple[str, ...] = (),
) -> MiniMaxH3PackedLayout:
    _check_text_token_tags(text_token_tags,
                           "text_token_tags may contain only text and vision tags; semantic padding is not allowed.")

    _, patch_h, patch_w = patch_size
    rows_per_frame = (latent_height // patch_h) * (latent_width // patch_w)
    num_text_tokens = text_token_tags.shape[0]
    num_condition_rows = len(keyframe_anchors) * rows_per_frame
    audio_start = num_text_tokens + num_condition_rows
    video_start = audio_start + num_audio_latents * MINIMAX_H3_AUDIO_CHANNELS
    sequence_length = video_start + num_latent_frames * rows_per_frame

    position_ids = torch.zeros(sequence_length, 3, dtype=torch.float64)
    position_ids[:num_text_tokens, 0] = torch.arange(num_text_tokens, dtype=torch.float64)
    frame_grid, width_grid = _frame_position_grid(latent_height, latent_width, patch_h, patch_w)
    target_time = float(num_text_tokens)
    for index, anchor in enumerate(keyframe_anchors):
        if anchor == "first":
            anchor_time = target_time
        elif anchor == "last":
            anchor_time = target_time + _temporal_position_span(num_latent_frames) - MINIMAX_H3_ROPE_FRAME_RESCALE
        else:
            raise ValueError(f"A keyframe anchor must be 'first' or 'last', got {anchor!r}.")
        rows = slice(num_text_tokens + index * rows_per_frame, num_text_tokens + (index + 1) * rows_per_frame)
        position_ids[rows, 0] = anchor_time
        position_ids[rows, 1:] = frame_grid
    _fill_audio_positions(position_ids, slice(audio_start, video_start), num_audio_latents, target_time, width_grid)
    _fill_video_positions(position_ids, slice(video_start, sequence_length), num_latent_frames, target_time, frame_grid)

    video_indices = torch.cat([torch.arange(num_text_tokens, audio_start), torch.arange(video_start, sequence_length)])
    audio_indices = torch.arange(audio_start, video_start)
    return MiniMaxH3PackedLayout(
        sequence_length=sequence_length,
        position_ids=position_ids,
        token_tags=_pack_token_tags(sequence_length, text_token_tags, audio_indices, video_indices),
        video_indices=video_indices,
        audio_indices=audio_indices,
        text_indices=torch.arange(num_text_tokens),
        num_condition_video_rows=num_condition_rows,
        num_condition_audio_rows=0,
        num_video_latent_frames=num_latent_frames,
        latent_height=latent_height,
        latent_width=latent_width,
        num_audio_latents=num_audio_latents,
    )


def _num_video_rows(reference: MiniMaxH3PreparedReference, patch_size: tuple[int, int, int]) -> int:
    geometry = (reference.num_latent_frames, reference.latent_height, reference.latent_width)
    if any(value <= 0 for value in geometry):
        raise ValueError(f"Incomplete visual reference geometry: {geometry}.")
    if any(value % patch for value, patch in zip(geometry, patch_size, strict=True)):
        raise ValueError(f"Visual reference geometry {geometry} is not divisible by patch {patch_size}.")
    return (geometry[0] // patch_size[0]) * (geometry[1] // patch_size[1]) * (geometry[2] // patch_size[2])


def build_ref2va_packed_sequence(
    text_token_tags: torch.Tensor,
    references: list[MiniMaxH3PreparedReference],
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    num_audio_latents: int,
    patch_size: tuple[int, int, int],
    continuation: MiniMaxH3ContinuationLayout | None = None,
) -> MiniMaxH3PackedLayout:
    """Build `[text | ordered references | continuation clip | target audio | target video]`.

    A continuation clip follows the references and advances the rotary clock as a video reference with its
    soundtrack would; its video rows then take the coordinates of the target's first latent frames and its audio rows
    those of the target's first audio latents, so the clip conditions the start of the target in place (the
    reference context of ComfyUI-H3-Continuum). VSA-H3 keeps its rows dense.
    """
    if patch_size != (1, 2, 2):
        raise ValueError(f"MiniMax-H3 Ref2VA requires patch_size=(1, 2, 2), got {patch_size}.")
    _check_text_token_tags(text_token_tags, "text_token_tags may contain only text and vision tags.")
    if not references:
        raise ValueError("Ref2VA requires at least one prepared reference.")

    _, patch_h, patch_w = patch_size
    target_geometry = (num_latent_frames, latent_height, latent_width)
    if any(value <= 0 for value in target_geometry) or num_audio_latents <= 0:
        raise ValueError("Ref2VA target latent geometry must be positive.")
    if any(value % patch for value, patch in zip(target_geometry, patch_size, strict=True)):
        raise ValueError(f"Target geometry {target_geometry} is not divisible by patch {patch_size}.")

    visual_row_counts = [
        0 if reference.media_type == "audio" else _num_video_rows(reference, patch_size) for reference in references
    ]
    for reference in references:
        if reference.media_type == "audio" and not reference.has_audio:
            raise ValueError("An audio reference must carry decoded waveform latents.")
        if reference.has_audio and reference.num_audio_latents <= 0:
            raise ValueError("An audio-bearing reference has no resolved audio latents.")

    num_text_tokens = int(text_token_tags.shape[0])
    rows_per_target_frame = (latent_height // patch_h) * (latent_width // patch_w)
    num_target_video_rows = num_latent_frames * rows_per_target_frame
    num_target_audio_rows = num_audio_latents * MINIMAX_H3_AUDIO_CHANNELS
    num_reference_video_rows = sum(visual_row_counts)
    num_reference_audio_rows = sum(reference.num_audio_latents * MINIMAX_H3_AUDIO_CHANNELS for reference in references
                                   if reference.has_audio)
    if continuation is not None:
        if not 0 < continuation.num_latent_frames < num_latent_frames or continuation.num_audio_latents < 0:
            raise ValueError(f"Continuation clip {continuation} does not fit a target of {num_latent_frames} "
                             "latent frames.")
        num_reference_video_rows += continuation.num_latent_frames * rows_per_target_frame
        num_reference_audio_rows += continuation.num_audio_latents * MINIMAX_H3_AUDIO_CHANNELS
    sequence_length = (num_text_tokens + num_reference_video_rows + num_reference_audio_rows + num_target_audio_rows +
                       num_target_video_rows)

    position_ids = torch.zeros(sequence_length, 3, dtype=torch.float64)
    position_ids[:num_text_tokens, 0] = torch.arange(num_text_tokens, dtype=torch.float64)
    target_frame_grid, target_width_grid = _frame_position_grid(latent_height, latent_width, patch_h, patch_w)

    video_indices: list[torch.Tensor] = []
    audio_indices: list[torch.Tensor] = []
    reference_segments: list[tuple[str, int, tuple[int, int, int]]] = []
    cursor = num_text_tokens
    rotary_time = float(num_text_tokens)

    def take(kind: str, count: int, latent_shape: tuple[int, int, int] = (0, 0, 0)) -> slice:
        """Claim the next ``count`` packed rows for one conditioning span."""
        nonlocal cursor
        rows = slice(cursor, cursor + count)
        cursor = rows.stop
        reference_segments.append((kind, count, latent_shape))
        (audio_indices if kind == "audio" else video_indices).append(torch.arange(rows.start, rows.stop))
        return rows

    for reference, visual_row_count in zip(references, visual_row_counts, strict=True):
        visual_latent_shape = (reference.num_latent_frames, reference.latent_height, reference.latent_width)
        audio_count = reference.num_audio_latents * MINIMAX_H3_AUDIO_CHANNELS if reference.has_audio else 0
        if reference.media_type == "image":
            rows = take("image", visual_row_count, visual_latent_shape)
            position_ids[rows, 0] = rotary_time
            position_ids[rows, 1:] = _frame_position_grid(reference.latent_height, reference.latent_width, patch_h,
                                                          patch_w)[0]
            rotary_time += 1.0
        elif reference.media_type == "audio":
            _fill_audio_positions(position_ids, take("audio", audio_count), reference.num_audio_latents, rotary_time,
                                  target_width_grid)
            rotary_time += float(reference.num_audio_latents)
        elif reference.media_type == "video":
            frame_grid, width_grid = _frame_position_grid(reference.latent_height, reference.latent_width, patch_h,
                                                          patch_w)
            if audio_count:
                _fill_audio_positions(position_ids, take("audio", audio_count), reference.num_audio_latents,
                                      rotary_time, width_grid)
            _fill_video_positions(position_ids, take("video", visual_row_count, visual_latent_shape),
                                  reference.num_latent_frames, rotary_time, frame_grid)
            rotary_time += max(
                float(reference.num_audio_latents if reference.has_audio else 0),
                _reference_temporal_span(reference.num_latent_frames),
            )
        else:
            raise ValueError(f"Unsupported prepared reference type: {reference.media_type!r}.")

    if continuation is not None:
        # The clock advances first, so the clip shares the target's leading coordinates.
        rotary_time += max(float(continuation.num_audio_latents),
                           _reference_temporal_span(continuation.num_latent_frames))
        if continuation.num_audio_latents:
            _fill_audio_positions(position_ids, take("audio",
                                                     continuation.num_audio_latents * MINIMAX_H3_AUDIO_CHANNELS),
                                  continuation.num_audio_latents, rotary_time, target_width_grid)
        # Not "video": _h3_vsa_ref2va_segments keeps every other span dense.
        rows = take("continuation", continuation.num_latent_frames * rows_per_target_frame,
                    (continuation.num_latent_frames, latent_height, latent_width))
        _fill_video_positions(position_ids, rows, continuation.num_latent_frames, rotary_time, target_frame_grid)

    video_start = cursor + num_target_audio_rows
    _fill_audio_positions(position_ids, slice(cursor, video_start), num_audio_latents, rotary_time, target_width_grid)
    _fill_video_positions(position_ids, slice(video_start, sequence_length), num_latent_frames, rotary_time,
                          target_frame_grid)
    packed_video_indices = torch.cat([*video_indices, torch.arange(video_start, sequence_length)])
    packed_audio_indices = torch.cat([*audio_indices, torch.arange(cursor, video_start)])
    return MiniMaxH3PackedLayout(
        sequence_length=sequence_length,
        position_ids=position_ids,
        token_tags=_pack_token_tags(sequence_length, text_token_tags, packed_audio_indices, packed_video_indices),
        video_indices=packed_video_indices,
        audio_indices=packed_audio_indices,
        text_indices=torch.arange(num_text_tokens),
        num_condition_video_rows=num_reference_video_rows,
        num_condition_audio_rows=num_reference_audio_rows,
        num_video_latent_frames=num_latent_frames,
        latent_height=latent_height,
        latent_width=latent_width,
        num_audio_latents=num_audio_latents,
        reference_segments=tuple(reference_segments),
    )


def build_row_timesteps(
    layout: MiniMaxH3PackedLayout | MiniMaxH3PackedBatchLayout,
    video_timestep: float | tuple[float, ...],
    audio_timestep: float | tuple[float, ...],
    condition_video_timestep: float | tuple[float, ...],
    condition_audio_timestep: float | tuple[float, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(layout, MiniMaxH3PackedBatchLayout):
        count = len(layout.documents)

        def per_document(value: float | tuple[float, ...], name: str) -> tuple[float, ...]:
            if not isinstance(value, tuple):
                return (float(value), ) * count
            if len(value) != count:
                raise ValueError(f"{name} has {len(value)} values for {count} packed H3 documents")
            return tuple(float(item) for item in value)

        clocks = zip(per_document(video_timestep, "video_timestep"),
                     per_document(audio_timestep, "audio_timestep"),
                     per_document(condition_video_timestep, "condition_video_timestep"),
                     per_document(condition_audio_timestep, "condition_audio_timestep"),
                     strict=True)
        row_timesteps = []
        for document, clock in zip(layout.documents, clocks, strict=True):
            unique, inverse = build_row_timesteps(document, *clock)
            row_timesteps.append(unique[inverse])
        unique, inverse = torch.unique(torch.cat(row_timesteps), sorted=True, return_inverse=True)
        # Reuse an existing time table entry; padding must not change the real
        # document clocks, their unique time values, or their inverse indices.
        return unique, F.pad(inverse, (0, layout.pad_tokens))

    if any(
            isinstance(value, tuple)
            for value in (video_timestep, audio_timestep, condition_video_timestep, condition_audio_timestep)):
        raise ValueError("Single-document H3 timestep inputs must be scalars")
    row_timesteps = torch.full((layout.real_sequence_length, ), video_timestep, dtype=torch.float32)
    row_timesteps[layout.video_indices[:layout.num_condition_video_rows]] = condition_video_timestep
    row_timesteps[layout.audio_indices[layout.num_condition_audio_rows:]] = audio_timestep
    row_timesteps[layout.audio_indices[:layout.num_condition_audio_rows]] = condition_audio_timestep
    unique, inverse = torch.unique(row_timesteps, sorted=True, return_inverse=True)
    return unique, F.pad(inverse, (0, layout.pad_tokens))


def keyframe_condition_noise(
    condition_latent_shapes: tuple[tuple[int, int, int], ...],
    patch_size: tuple[int, int, int],
    latent_channels: int,
    generator: torch.Generator | list[torch.Generator] | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    return torch.cat([
        patchify_video_latents(
            randn_tensor((1, latent_channels, *shape), generator=generator, device=device, dtype=dtype), patch_size)
        for shape in condition_latent_shapes
    ])


def reference_condition_generator(noise_seed: int, *, device: torch.device) -> torch.Generator:
    """Create the per-record generator shared by Ref2VA train and validation."""
    if isinstance(noise_seed, bool) or not isinstance(noise_seed, Integral) or int(noise_seed) < 0:
        raise ValueError(f"Ref2VA reference noise seed must be a non-negative integer, got {noise_seed!r}")
    return torch.Generator(device=device).manual_seed(int(noise_seed))
