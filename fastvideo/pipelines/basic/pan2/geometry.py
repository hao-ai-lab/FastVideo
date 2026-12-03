# SPDX-License-Identifier: Apache-2.0
"""PAN2 output geometry that serving admission and ``/v1/model_info`` share."""

import math

PAN2_FPS = 24
# 5-20 s is the range PAN 2 and FastPAN2 were trained on; the default negative prompt's time ranges reach 20 s.
PAN2_MIN_DURATION = 5
PAN2_MAX_DURATION = 20
# (width, height): the 16:9 landscape canvas both checkpoints are trained and evaluated at.
PAN2_FRAME_SIZE = (1248, 704)
# vae_scale_factor_spatial (16) x the transformer's patch size (2); PAN2InputValidationStage enforces it.
PAN2_SPATIAL_MULTIPLE = 32
# The Wan2.2 VAE's temporal compression: ``num_frames - 1`` must be a multiple of it.
PAN2_TEMPORAL_MULTIPLE = 4


def pan2_num_frames(seconds: float, fps: int = PAN2_FPS) -> int:
    """Frames of a ``seconds`` clip on the VAE's grid: ``4 * ceil(seconds * fps / 4) + 1``.

    Args:
        seconds: Clip duration in seconds.
        fps: Frames per second.

    Returns:
        The smallest valid ``num_frames`` that covers the duration; 121 for 5 s at 24 fps.
    """
    return PAN2_TEMPORAL_MULTIPLE * math.ceil(seconds * fps / PAN2_TEMPORAL_MULTIPLE) + 1


__all__ = [
    "PAN2_FPS",
    "PAN2_FRAME_SIZE",
    "PAN2_MAX_DURATION",
    "PAN2_MIN_DURATION",
    "PAN2_SPATIAL_MULTIPLE",
    "PAN2_TEMPORAL_MULTIPLE",
    "pan2_num_frames",
]
