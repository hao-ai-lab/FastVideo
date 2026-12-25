# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

OMNIREF_CASES = (
    "first_frame", "first_last_frame", "storyboard",
    "continue_scene", "continue_shot", "full_scene_audio_image_reference",
)
RESOLUTIONS = ("480p", "768p")
_BUCKET_FRAME_RE = re.compile(r"bucket=\d+x\d+-(\d+)f")
ROW_COLUMNS = [
    "id", "vae_latent_shape", "audio_latent_shape",
    "text_embedding_bytes", "text_embedding_shape",
    "text_token_tags_bytes", "text_token_tags_shape",
    "reference_video_latent_rows_bytes", "reference_video_latent_rows_shape",
    "reference_audio_latent_rows_bytes", "reference_audio_latent_rows_shape",
    "reference_media_types", "reference_has_audio", "reference_num_latent_frames",
    "reference_latent_heights", "reference_latent_widths", "reference_num_audio_latents",
    "width", "height", "num_frames",
]


@dataclass(frozen=True)
class RowSpec:
    id: str
    source: str
    case: str
    resolution: str
    parquet: str
    seed: int


def clip_seed(base_seed: int, clip_id: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{base_seed}:{clip_id}".encode()).digest()[:4], "little") & 0x7FFFFFFF


def _bucket_frames(parquet_path: str) -> int | None:
    m = _BUCKET_FRAME_RE.search(parquet_path)
    return int(m.group(1)) if m is not None else None


def _round_robin(buckets: list[list[Any]]) -> list[Any]:
    return [b[i] for i in range(max((len(b) for b in buckets), default=0)) for b in buckets if i < len(b)]


def load_manifest_groups(paths: list[str], cases: tuple[str, ...], max_frames: int) -> dict[tuple[str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    case_set, res_set = set(cases), set(RESOLUTIONS)
    for path in paths:
        with open(path) as fh:
            for line in fh:
                rec = json.loads(line)
                nf = _bucket_frames(rec["parquet"])
                dk = (rec["id"], rec["resolution"])
                if nf is None or nf > max_frames or rec["case"] not in case_set or rec["resolution"] not in res_set or dk in seen:
                    continue
                seen.add(dk)
                grouped[(rec["case"], rec["resolution"])].append(rec)
    return grouped


def limit_frames(groups: dict[tuple[str, str], list[dict[str, Any]]], max_frames: int) -> dict[tuple[str, str], list[dict[str, Any]]]:
    if not max_frames:
        return dict(groups)
    return {
        k: [r for r in rows if (nf := _bucket_frames(r["parquet"])) is not None and nf <= max_frames]
        for k, rows in groups.items()
    }


def select_rows(
    groups: dict[tuple[str, str], list[dict[str, Any]]],
    seed: int,
    per_group: dict[str, int],
    exclude_sources: frozenset[str] = frozenset(),
) -> list[RowSpec]:
    buckets: list[list[RowSpec]] = []
    for case_name, res in sorted(groups):
        ordered = sorted(groups[(case_name, res)], key=lambda r: r["id"])
        # Shuffle before excluding held-out sources so prefix order matches the latent generator.
        random.Random(f"{seed}:{case_name}:{res}").shuffle(ordered)
        kept = [r for r in ordered if r["id"].split(":", 1)[-1] not in exclude_sources][: int(per_group.get(res, 0))]
        buckets.append([
            RowSpec(cid, src, r["case"], r["resolution"], r["parquet"], clip_seed(seed, cid))
            for r in kept
            for src in (r["id"].split(":", 1)[-1],)
            for cid in (f"omniref-{r['case']}-{src}-{r['resolution']}",)
        ])
    return _round_robin(buckets)


def load_eval_rows(
    manifest_json: str,
    cases: tuple[str, ...],
    resolutions: tuple[str, ...],
    per_group: int | dict[str, int],
    max_frames: int = 0,
) -> list[RowSpec]:
    counts: dict[tuple[str, str], int] = defaultdict(int)
    case_set, res_set = set(cases), set(resolutions)
    out: list[RowSpec] = []
    for rec in sorted(json.loads(Path(manifest_json).read_text()), key=lambda x: x["id"]):
        c, res = rec["case"], rec["resolution"]
        if c not in case_set or res not in res_set:
            continue
        cap = int(per_group.get(res, 0)) if isinstance(per_group, dict) else int(per_group)
        if counts[(c, res)] >= cap or (max_frames and int(rec.get("num_frames", 0)) > max_frames):
            continue
        counts[(c, res)] += 1
        out.append(RowSpec(rec["id"], rec["source"], c, res, rec["parquet"], int(rec["seed"])))
    return out


def interleave_by_group(rows: list[RowSpec]) -> list[RowSpec]:
    by_grp: dict[tuple[str, str], list[RowSpec]] = defaultdict(list)
    for r in rows:
        by_grp[(r.case, r.resolution)].append(r)
    return _round_robin([by_grp[k] for k in sorted(by_grp)])


def top_up_eval_rows(
    eval_rows: list[RowSpec],
    groups: dict[tuple[str, str], list[dict[str, Any]]],
    seed: int,
    per_group: dict[str, int],
) -> list[RowSpec]:
    have: dict[tuple[str, str], int] = defaultdict(int)
    for r in eval_rows:
        have[(r.case, r.resolution)] += 1
    taken = frozenset(r.source for r in eval_rows)
    extra: list[RowSpec] = []
    for k in sorted(groups):
        if (need := int(per_group.get(k[1], 0)) - have[k]) > 0:
            extra.extend(select_rows({k: groups[k]}, seed, {k[1]: need}, taken))
    return interleave_by_group([*eval_rows, *extra])


class RowStream:
    def __init__(self, plan: list[RowSpec], *, dp_rank: int, dp_size: int, seed: int) -> None:
        if not plan:
            raise ValueError("the training row plan is empty")
        self.plan, self.dp_rank, self.dp_size, self.seed, self.position = plan, dp_rank, dp_size, seed, 0

    def __iter__(self) -> Iterator[dict[str, Any]]:
        n = len(self.plan)
        while True:
            epoch, slot = divmod(self.position * self.dp_size + self.dp_rank, n)
            perm = list(range(n))
            random.Random(f"{self.seed}:epoch{epoch}").shuffle(perm)
            self.position += 1
            yield {"row": self.plan[perm[slot]], "epoch": epoch}

    def state_dict(self) -> dict[str, int]:
        return {"position": self.position}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.position = int(state["position"])


def _tensor(row: dict[str, Any], name: str) -> torch.Tensor:
    dims = [int(d) for d in row[f"{name}_shape"]]
    arr = np.frombuffer(row[f"{name}_bytes"], dtype=np.float32)
    if arr.size != int(np.prod(dims, dtype=np.int64)):
        raise ValueError(f"{name}: {arr.size} values do not fill shape {dims}")
    return torch.from_numpy(arr.reshape(dims).copy())


def read_row(parquet: str) -> dict[str, Any]:
    import pyarrow.parquet as pq

    items = pq.read_table(parquet, columns=ROW_COLUMNS).to_pylist()
    if len(items) != 1:
        raise ValueError(f"{parquet}: expected one row, got {len(items)}")
    return items[0]


def prepared_references(row: dict[str, Any]) -> list[Any]:
    from fastvideo.pipelines.basic.minimax_h3.reference import MiniMaxH3PreparedReference

    keys = (
        "reference_media_types", "reference_has_audio", "reference_num_latent_frames",
        "reference_latent_heights", "reference_latent_widths", "reference_num_audio_latents",
    )
    return [
        MiniMaxH3PreparedReference(
            media_type=mt, has_audio=bool(ha), num_latent_frames=int(nf),
            latent_height=int(lh), latent_width=int(lw), num_audio_latents=int(na),
        )
        for mt, ha, nf, lh, lw, na in zip(*(row[k] for k in keys), strict=True)
    ]


@dataclass
class PreparedRow:
    spec: RowSpec
    layout: Any
    prompt_embeds: torch.Tensor
    video: torch.Tensor
    audio: torch.Tensor
    latent_shape: tuple[int, int, int, int]
    references: list[Any]
    reference_video_rows: torch.Tensor


def _sample_target_rows(
    gen: torch.Generator,
    lat_t: int,
    lat_h: int,
    lat_w: int,
    n_audio: int,
    patch_size: tuple[int, int, int],
    latent_channels: int,
    audio_channels: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    from diffusers.utils.torch_utils import randn_tensor
    from fastvideo.pipelines.basic.minimax_h3.packing import MINIMAX_H3_AUDIO_CHANNELS, patchify_video_latents

    v_noise = randn_tensor((1, latent_channels, lat_t, lat_h, lat_w), generator=gen, device=device, dtype=torch.float32)
    a_rows = randn_tensor((n_audio * MINIMAX_H3_AUDIO_CHANNELS, audio_channels), generator=gen, device=device, dtype=torch.float32)
    return patchify_video_latents(v_noise, patch_size), a_rows


def prepare_row(
    spec: RowSpec,
    row: dict[str, Any],
    *,
    patch_size: tuple[int, int, int],
    latent_channels: int,
    audio_channels: int,
    pdd_start_sigmas: tuple[float, float],
    device: torch.device,
) -> PreparedRow:
    from fastvideo.models.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler
    from fastvideo.pipelines.basic.minimax_h3.packing import (
        MINIMAX_H3_KEYFRAME_NOISE_AUG,
        audio_latent_num_frames,
        build_ref2va_packed_sequence,
        keyframe_condition_noise,
        video_latent_num_frames,
    )

    nf, h, w = int(row["num_frames"]), int(row["height"]), int(row["width"])
    lt, lh, lw = video_latent_num_frames(nf), h // 16, w // 16
    rshape = tuple(int(v) for v in row["vae_latent_shape"])
    if (lt, lh, lw) != rshape[1:] or rshape[0] != latent_channels:
        raise ValueError(f"{spec.id}: target geometry {(lt, lh, lw)} disagrees with {rshape[1:]}")

    na = audio_latent_num_frames(nf)
    refs = prepared_references(row)
    tags = _tensor(row, "text_token_tags").round().to(torch.long)
    embeds = _tensor(row, "text_embedding").to(device=device, dtype=torch.bfloat16).unsqueeze(0)
    layout = build_ref2va_packed_sequence(tags, refs, lt, lh, lw, na, patch_size)

    # CPU generator keeps initial packed noise bit-identical across devices.
    gen = torch.Generator("cpu").manual_seed(spec.seed)
    ref_shapes = tuple((r.num_latent_frames, r.latent_height, r.latent_width) for r in refs if r.media_type != "audio")
    ref_noise = keyframe_condition_noise(ref_shapes, patch_size, latent_channels, generator=gen, device=device)
    clean_ref = _tensor(row, "reference_video_latent_rows")
    cond_v = MiniMaxH3Scheduler().scale_noise(clean_ref.to(device), MINIMAX_H3_KEYFRAME_NOISE_AUG, ref_noise)
    tgt_v, tgt_a = _sample_target_rows(gen, lt, lh, lw, na, patch_size, latent_channels, audio_channels, device)

    video = torch.cat((cond_v, tgt_v))
    audio = torch.cat((_tensor(row, "reference_audio_latent_rows").to(device), tgt_a))
    if video.shape[0] != layout.video_indices.numel() or audio.shape[0] != layout.audio_indices.numel():
        raise ValueError(f"{spec.id}: packed rows do not match the Ref2VA layout")

    video[layout.num_condition_video_rows :] *= pdd_start_sigmas[0]
    audio[layout.num_condition_audio_rows :] *= pdd_start_sigmas[1]
    return PreparedRow(spec, layout, embeds, video, audio, (latent_channels, lt, lh, lw), refs, clean_ref)


__all__ = [
    "OMNIREF_CASES", "PreparedRow", "RowSpec", "RowStream", "interleave_by_group",
    "load_eval_rows", "load_manifest_groups", "top_up_eval_rows", "prepare_row", "read_row", "select_rows",
]
