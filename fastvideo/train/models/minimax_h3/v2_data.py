# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

V2_CASE = "t2v"


@dataclass(frozen=True)
class V2RowSpec:
    id: str
    source: str
    prompt: str
    embedding: str
    seed: int
    width: int = 832
    height: int = 480
    num_frames: int = 124
    case: str = V2_CASE

    @property
    def resolution(self) -> str:
        return f"{self.height}p"


def load_row_specs(manifest: str, width: int, height: int, num_frames: int) -> list[V2RowSpec]:
    rows = [
        V2RowSpec(
            r["id"], r.get("source", ""), r["prompt"], r["embedding"], int(r["seed"]),
            int(r.get("width", width)), int(r.get("height", height)), int(r.get("num_frames", num_frames)),
        )
        for line in Path(manifest).read_text().splitlines()
        if line.strip()
        for r in (json.loads(line),)
    ]
    if not rows:
        raise ValueError(f"{manifest} has no rows")
    return rows


def read_embedding(path: str) -> tuple[torch.Tensor, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    embeds, tags = payload["embeds"], payload["tags"]
    if embeds.ndim != 2 or tags.shape != (embeds.shape[0],):
        raise ValueError(f"{path}: bad embedding/tag shapes {tuple(embeds.shape)} / {tuple(tags.shape)}")
    return embeds, tags.to(torch.long)


def prepare_row(
    spec: V2RowSpec,
    *,
    patch_size: tuple[int, int, int],
    latent_channels: int,
    audio_channels: int,
    device: torch.device,
) -> Any:
    from fastvideo.pipelines.basic.minimax_h3.packing import (
        audio_latent_num_frames,
        build_packed_sequence,
        video_latent_num_frames,
    )
    from fastvideo.train.models.minimax_h3.omniref_data import PreparedRow, _sample_target_rows

    lt, lh, lw = video_latent_num_frames(spec.num_frames), spec.height // 16, spec.width // 16
    embeds, tags = read_embedding(spec.embedding)
    na = audio_latent_num_frames(spec.num_frames)
    layout = build_packed_sequence(tags, lt, lh, lw, na, patch_size)

    gen = torch.Generator("cpu").manual_seed(spec.seed)
    video, audio = _sample_target_rows(gen, lt, lh, lw, na, patch_size, latent_channels, audio_channels, device)
    if video.shape[0] != layout.video_indices.numel() or audio.shape[0] != layout.audio_indices.numel():
        raise ValueError(f"{spec.id}: packed rows do not match the T2V layout")
    return PreparedRow(
        spec, layout, embeds.to(device=device, dtype=torch.bfloat16).unsqueeze(0),
        video, audio, (latent_channels, lt, lh, lw), [], torch.empty(0, video.shape[-1]),
    )


__all__ = ["V2RowSpec", "V2_CASE", "load_row_specs", "prepare_row", "read_embedding"]
