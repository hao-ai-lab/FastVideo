# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(slots=True)
class RLValidationConfig:
    every_steps: int = 0
    num_steps: int = 40  # Reference DiffusionNFT sampling num steps for best visual quality
    num_prompts: int = 16
    batch_size: int = 16
    log_samples: bool = True
    seed: int = 42
    data_path: str | None = None
    sampling: dict[str, Any] | None = None

    @classmethod
    def from_mapping(cls, raw: dict[str, Any] | None) -> RLValidationConfig:
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            raise ValueError(f"method.validation must be a mapping, got {type(raw).__name__}")
        sampling = raw.get("sampling")
        if sampling is not None and not isinstance(sampling, dict):
            raise ValueError(f"method.validation.sampling must be a mapping, got {type(sampling).__name__}")
        path = raw.get("data_path")
        return cls(
            every_steps=max(0, int(raw.get("every_steps", 0) or 0)),
            num_steps=max(1, int(raw.get("num_steps", 40) or 40)),
            num_prompts=max(1, int(raw.get("num_prompts", 16) or 16)),
            batch_size=max(1, int(raw.get("batch_size", 16) or 16)),
            log_samples=bool(raw.get("log_samples", True)),
            seed=int(raw.get("seed", 42) or 42),
            data_path=None if path in (None, "") else str(path),
            sampling=dict(sampling) if sampling is not None else None,
        )


def validation_shard_indices(num_prompts: int, *, rank: int, world_size: int) -> list[tuple[int, bool]]:
    """Return fixed validation prompt indices for one distributed rank."""
    np_, nw = max(1, int(num_prompts)), max(1, int(world_size))
    padded = math.ceil(np_ / nw) * nw
    return [(i % np_, i < np_) for i in range(rank, padded, nw)]


def validation_caption(prompt: str, rewards: dict[str, float]) -> str:
    return f"{' | '.join(f'{k}: {float(rewards[k]):.4f}' for k in sorted(rewards))} | {prompt[:1000]}"


def media_to_video_array(media: torch.Tensor) -> Any:
    # Converts [C, T, H, W] or [C, H, W] float in [0, 1] to [T, C, H, W] uint8 numpy array.
    t = media.unsqueeze(1) if media.ndim == 3 else media
    if t.ndim != 4:
        raise ValueError(f"media must have shape [C, T, H, W] or [C, H, W], got {tuple(media.shape)}")
    return (t.detach().float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).permute(1, 0, 2,
                                                                                        3).contiguous().cpu().numpy()
