# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Iterable

import numpy as np

PIXEL_UPSAMPLE_MODES = ("lanczos", "cubic", "bilinear", "nearest")
DEFAULT_PIXEL_UPSAMPLE_MODE = "lanczos"

_CV2_FLAG_ATTRS = {
    "lanczos": "INTER_LANCZOS4",
    "cubic": "INTER_CUBIC",
    "bilinear": "INTER_LINEAR",
    "nearest": "INTER_NEAREST",
}


def unsharp(frame: np.ndarray, amount: float) -> np.ndarray:
    """Apply an unsharp mask to an HxWx3 uint8 frame; returns input when amount <= 0."""
    if amount <= 0.0:
        return frame
    import cv2

    blurred = cv2.GaussianBlur(frame, (0, 0), 1.0)
    return cv2.addWeighted(frame, 1.0 + amount, blurred, -amount, 0)


def upsample_frame(
    frame: np.ndarray,
    *,
    width: int,
    height: int,
    mode: str = DEFAULT_PIXEL_UPSAMPLE_MODE,
    sharpen: float = 0.0,
) -> np.ndarray:
    import cv2

    img = np.asarray(frame)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"frame must have shape HxWx3, got {img.shape}")
    if width <= 0 or height <= 0:
        raise ValueError(f"target size must be positive, got {width}x{height}")
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if (img.shape[0], img.shape[1]) != (height, width):
        attr = _CV2_FLAG_ATTRS.get(mode)
        if attr is None:
            raise ValueError(
                f"Unsupported pixel upsample mode: {mode!r} (expected one of {', '.join(PIXEL_UPSAMPLE_MODES)})"
            )
        img = cv2.resize(img, (width, height), interpolation=getattr(cv2, attr))
    return unsharp(img, sharpen)


def upsample_frames(
    frames: Iterable[np.ndarray],
    *,
    width: int,
    height: int,
    mode: str = DEFAULT_PIXEL_UPSAMPLE_MODE,
    sharpen: float = 0.0,
) -> list[np.ndarray]:
    return [upsample_frame(f, width=width, height=height, mode=mode, sharpen=sharpen) for f in frames]


__all__ = [
    "DEFAULT_PIXEL_UPSAMPLE_MODE",
    "PIXEL_UPSAMPLE_MODES",
    "unsharp",
    "upsample_frame",
    "upsample_frames",
]
