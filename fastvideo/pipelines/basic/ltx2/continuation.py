# SPDX-License-Identifier: Apache-2.0
"""Typed continuation state for the LTX-2 streaming pipeline.

Segment N+1 conditions on segment N's trailing decoded frames and
denoised audio latents. The envelope ``ContinuationState(kind, payload)``
is the shared public API; the typed class here owns the LTX-2 payload shape,
always a plain JSON-serializable dict:

* Video frames → PNG bytes + base64, or a :class:`BlobStore` id.
* Audio latents → a self-describing safetensors blob + base64, or a
  :class:`BlobStore` id. safetensors preserves ``bfloat16``, which a
  raw-numpy round-trip cannot.
"""
from __future__ import annotations

import base64
import io
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from fastvideo.api.compat import register_continuation_kind
from fastvideo.api.schema import ContinuationState

if TYPE_CHECKING:
    import numpy as np
    import torch

    from fastvideo.entrypoints.streaming.session_store import BlobStore

LTX2_CONTINUATION_KIND = "ltx2.v1"
LTX2_CONTINUATION_SCHEMA_VERSION = 1

# Tensors larger than this go to the blob store (if available). 2 MiB is below
# typical single-JSON-message limits (Dynamo: 4 MiB, Postgres TOAST: 1 GiB) and
# well above per-frame PNG payloads (~200 KiB at 512x512).
DEFAULT_INLINE_THRESHOLD_BYTES = 2 * 1024 * 1024


@dataclass
class LTX2ContinuationState:
    """Typed LTX-2 continuation state carried between streaming segments.

    Tensors are ``None`` when unset, or when the matching ``*_blob_id`` says they
    live in a blob store outside the JSON payload.
    """

    # Index of the *just-completed* segment; the next segment is ``segment_index + 1``.
    segment_index: int = 0
    # Trailing decoded RGB frames, each uint8 ``(H, W, 3)``.
    video_frames: list[np.ndarray] | None = None
    video_frames_blob_id: str | None = None
    # ``frame_idx`` and strength (in [0, 1]) slots of the ``ltx2_video_conditions`` tuple.
    video_conditioning_frame_idx: int = 0
    video_conditioning_strength: float = 1.0
    # Denoised audio latent ``[B, C, T, mel]``, copied into the overlap region of segment N+1.
    audio_latents: torch.Tensor | None = None
    audio_latents_blob_id: str | None = None
    audio_sample_rate: int | None = None
    # Number of trailing audio frames carried over as clean context into segment N+1.
    audio_conditioning_num_frames: int = 0
    # Clean-latent mask value of the overlap: 0.0 keeps the cached audio, 1.0 renoises from scratch.
    audio_conditioning_strength: float = 1.0
    # Seconds by which video RoPE is shifted forward so the audio prefix can sit at
    # ``t >= 0`` when audio conditioning is longer than video conditioning.
    video_position_offset_sec: float = 0.0
    # Opaque bag for forward-compat fields without a typed slot.
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_continuation_state(
        self,
        *,
        blob_store: BlobStore | None = None,
        inline_threshold_bytes: int = DEFAULT_INLINE_THRESHOLD_BYTES,
    ) -> ContinuationState:
        """Serialize into a public :class:`ContinuationState`.

        Tensors above ``inline_threshold_bytes`` go to ``blob_store`` when one
        is given; everything else is base64-encoded inline.
        """
        payload: dict[str, Any] = {
            "schema_version": LTX2_CONTINUATION_SCHEMA_VERSION,
            "segment_index": int(self.segment_index),
            "video_conditioning_frame_idx": int(self.video_conditioning_frame_idx),
            "video_conditioning_strength": float(self.video_conditioning_strength),
            "audio_conditioning_num_frames": int(self.audio_conditioning_num_frames),
            "audio_conditioning_strength": float(self.audio_conditioning_strength),
            "video_position_offset_sec": float(self.video_position_offset_sec),
            "metadata": dict(self.metadata),
        }
        if self.audio_sample_rate is not None:
            payload["audio_sample_rate"] = int(self.audio_sample_rate)

        video = self._encode_video_frames(blob_store=blob_store, inline_threshold_bytes=inline_threshold_bytes)
        if video is not None:
            payload["video"] = video
        audio = self._encode_audio_latents(blob_store=blob_store, inline_threshold_bytes=inline_threshold_bytes)
        if audio is not None:
            payload["audio"] = audio
        return ContinuationState(kind=LTX2_CONTINUATION_KIND, payload=payload)

    @classmethod
    def from_continuation_state(
        cls,
        state: ContinuationState,
        *,
        blob_store: BlobStore | None = None,
    ) -> LTX2ContinuationState:
        """Rebuild a typed state; ValueError on a foreign kind or an unsupported schema version."""
        if state.kind != LTX2_CONTINUATION_KIND:
            raise ValueError(f"Expected ContinuationState.kind={LTX2_CONTINUATION_KIND!r}, "
                             f"got {state.kind!r}")
        payload = state.payload or {}
        version = int(payload.get("schema_version", LTX2_CONTINUATION_SCHEMA_VERSION))
        if version != LTX2_CONTINUATION_SCHEMA_VERSION:
            raise ValueError(f"Unsupported LTX-2 continuation schema_version={version}; "
                             f"this build expects {LTX2_CONTINUATION_SCHEMA_VERSION}")

        out = cls(
            segment_index=int(payload.get("segment_index", 0)),
            video_conditioning_frame_idx=int(payload.get("video_conditioning_frame_idx", 0)),
            video_conditioning_strength=float(payload.get("video_conditioning_strength", 1.0)),
            audio_sample_rate=(int(payload["audio_sample_rate"]) if "audio_sample_rate" in payload else None),
            audio_conditioning_num_frames=int(payload.get("audio_conditioning_num_frames", 0)),
            audio_conditioning_strength=float(payload.get("audio_conditioning_strength", 1.0)),
            video_position_offset_sec=float(payload.get("video_position_offset_sec", 0.0)),
            metadata=dict(payload.get("metadata") or {}),
        )

        video = payload.get("video")
        if isinstance(video, Mapping):
            cls._decode_video_frames(out, video, blob_store=blob_store)
        audio = payload.get("audio")
        if isinstance(audio, Mapping):
            cls._decode_audio_latents(out, audio, blob_store=blob_store)
        return out

    def _encode_video_frames(
        self,
        *,
        blob_store: BlobStore | None,
        inline_threshold_bytes: int,
    ) -> dict[str, Any] | None:
        if self.video_frames_blob_id is not None:
            return {"blob_id": self.video_frames_blob_id}
        if not self.video_frames:
            return None

        encoded = [_encode_png(frame) for frame in self.video_frames]
        if blob_store is not None and sum(len(b) for b in encoded) > inline_threshold_bytes:
            blob_id = blob_store.put(_pack_frame_blobs(encoded), mime="application/x-fastvideo-frames+png")
            return {"blob_id": blob_id, "frame_count": len(encoded)}
        return {"frames_b64": [base64.b64encode(b).decode("ascii") for b in encoded]}

    @staticmethod
    def _decode_video_frames(
        out: LTX2ContinuationState,
        video: Mapping[str, Any],
        *,
        blob_store: BlobStore | None,
    ) -> None:
        blob_id = video.get("blob_id")
        if isinstance(blob_id, str):
            if blob_store is None:
                out.video_frames_blob_id = blob_id
                return
            out.video_frames = [_decode_png(b) for b in _unpack_frame_blobs(blob_store.get(blob_id))]
            return
        frames_b64 = video.get("frames_b64")
        if isinstance(frames_b64, list):
            decoded = [_decode_png(base64.b64decode(b)) for b in frames_b64 if isinstance(b, str)]
            out.video_frames = decoded or None

    def _encode_audio_latents(
        self,
        *,
        blob_store: BlobStore | None,
        inline_threshold_bytes: int,
    ) -> dict[str, Any] | None:
        if self.audio_latents_blob_id is not None:
            return {"blob_id": self.audio_latents_blob_id}
        if self.audio_latents is None:
            return None
        raw = _tensor_to_safetensors_bytes(self.audio_latents)
        if blob_store is not None and len(raw) > inline_threshold_bytes:
            return {"blob_id": blob_store.put(raw, mime="application/x-fastvideo-tensor+safetensors")}
        return {"safetensors_b64": base64.b64encode(raw).decode("ascii")}

    @staticmethod
    def _decode_audio_latents(
        out: LTX2ContinuationState,
        audio: Mapping[str, Any],
        *,
        blob_store: BlobStore | None,
    ) -> None:
        blob_id = audio.get("blob_id")
        if isinstance(blob_id, str):
            if blob_store is None:
                out.audio_latents_blob_id = blob_id
                return
            out.audio_latents = _safetensors_bytes_to_tensor(blob_store.get(blob_id))
            return
        data_b64 = audio.get("safetensors_b64")
        if isinstance(data_b64, str):
            out.audio_latents = _safetensors_bytes_to_tensor(base64.b64decode(data_b64))


def _encode_png(frame: np.ndarray) -> bytes:
    """Encode an ``(H, W, 3)`` uint8 RGB frame as PNG bytes."""
    import numpy as np
    from PIL import Image

    if not isinstance(frame, np.ndarray):
        raise TypeError(f"LTX2 continuation frame must be a numpy ndarray, got {type(frame).__name__}")
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[-1] != 3:
        raise ValueError("LTX2 continuation frame must be uint8 HxWx3 RGB; got "
                         f"dtype={frame.dtype}, shape={frame.shape}")
    buffer = io.BytesIO()
    Image.fromarray(frame).save(buffer, format="PNG")
    return buffer.getvalue()


def _decode_png(data: bytes) -> np.ndarray:
    import numpy as np
    from PIL import Image

    return np.array(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.uint8)


def _pack_frame_blobs(encoded: list[bytes]) -> bytes:
    """Pack multiple PNG blobs into a single blob for blob-store storage.

    Format: ``[4-byte big-endian count][4-byte len][png][4-byte len][png]...``.
    """
    return len(encoded).to_bytes(4, "big") + b"".join(len(blob).to_bytes(4, "big") + blob for blob in encoded)


def _unpack_frame_blobs(raw: bytes) -> list[bytes]:
    if len(raw) < 4:
        raise ValueError("frame blob truncated: missing count header")
    count = int.from_bytes(raw[:4], "big")
    # Each frame contributes at least a 4-byte length prefix, so a larger count
    # cannot fit and would otherwise loop O(count) on malformed input.
    max_count = (len(raw) - 4) // 4
    if count > max_count:
        raise ValueError(f"frame blob declares {count} frames but buffer holds at most {max_count}")
    out: list[bytes] = []
    cursor = 4
    for index in range(count):
        if cursor + 4 > len(raw):
            raise ValueError(f"frame blob truncated at frame {index} length header")
        length = int.from_bytes(raw[cursor:cursor + 4], "big")
        cursor += 4
        if cursor + length > len(raw):
            raise ValueError(f"frame blob truncated at frame {index} payload")
        out.append(raw[cursor:cursor + length])
        cursor += length
    return out


def _tensor_to_safetensors_bytes(tensor: Any) -> bytes:
    """Serialize a tensor to a safetensors blob that keeps dtype (including ``bfloat16``) and shape."""
    import torch
    from safetensors.torch import save as st_save

    if isinstance(tensor, torch.Tensor):
        return st_save({"t": tensor.detach().cpu()})
    import numpy as np
    if isinstance(tensor, np.ndarray):
        return st_save({"t": torch.from_numpy(np.ascontiguousarray(tensor))})
    raise TypeError("LTX2 audio_latents must be a torch.Tensor or numpy.ndarray, got "
                    f"{type(tensor).__name__}")


def _safetensors_bytes_to_tensor(raw: bytes) -> Any:
    from safetensors.torch import load as st_load
    return st_load(raw)["t"]


register_continuation_kind(LTX2_CONTINUATION_KIND)

__all__ = [
    "DEFAULT_INLINE_THRESHOLD_BYTES",
    "LTX2ContinuationState",
    "LTX2_CONTINUATION_KIND",
    "LTX2_CONTINUATION_SCHEMA_VERSION",
]
