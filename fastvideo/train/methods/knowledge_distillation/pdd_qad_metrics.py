# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch
import torch.distributed as dist

MODALITIES = ("video", "audio")
_CASE_PAIRS = {
    "first_frame": [("first", 0, 0)],
    "first_last_frame": [("first", 0, 0), ("last", -1, 1)],
    "i2va": [("first", 0, 0)],
    "l2va": [("last", -1, 0)],
    "fl2va": [("first", 0, 0), ("last", -1, 1)],
}


def target_slices(prepared: Any) -> dict[str, slice]:
    lo = prepared.layout
    return {"video": slice(lo.num_condition_video_rows, None), "audio": slice(lo.num_condition_audio_rows, None)}


def denoised(state, velocity, timestep):
    return state.float() + (1.0 - timestep.to(torch.float32)) * velocity.float()


def scheduler_step(scheduler, rung, velocity, state):
    scheduler._step_index = rung
    return scheduler.step(velocity.float(), scheduler.timesteps[rung], state, return_dict=False)[0]


def step_packed(
    schedulers: tuple[Any, Any],
    prepared: Any,
    rung: int,
    video: torch.Tensor,
    audio: torch.Tensor,
    video_v: torch.Tensor,
    audio_v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    sl = target_slices(prepared)
    v, a = video.clone(), audio.clone()
    v[sl["video"]] = scheduler_step(schedulers[0], rung, video_v[sl["video"]], video[sl["video"]])
    a[sl["audio"]] = scheduler_step(schedulers[1], rung, audio_v[sl["audio"]], audio[sl["audio"]])
    return v, a


def x0_pair(
    prepared: Any,
    schedulers: tuple[Any, Any],
    rung: int,
    video: torch.Tensor,
    audio: torch.Tensor,
    outputs: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, dict[str, torch.Tensor]]:
    sl = target_slices(prepared)
    res: dict[str, dict[str, torch.Tensor]] = {}
    for idx, mod in enumerate(MODALITIES):
        t, st = schedulers[idx].timesteps[rung], (video, audio)[idx][sl[mod]]
        entry: dict[str, torch.Tensor] = {}
        for role, pair in outputs.items():
            vel = pair[idx][sl[mod]]
            entry[role] = denoised(st, vel, t)
            entry[f"{role}_v"] = vel.float()
        res[mod] = entry
    return res


class RungStats:
    KEYS = ("mse", "err_sq", "ref_sq", "verr_sq", "vref_sq", "dot", "s_sq")
    EXTRA_KEYS = (
        "endpoint.video", "endpoint.audio",
        "keyframe.vs_teacher.first", "keyframe.vs_teacher.last",
        "keyframe.student.first", "keyframe.teacher.first",
        "keyframe.student.last", "keyframe.teacher.last",
    )

    def __init__(self, num_rungs: int) -> None:
        self.num_rungs = num_rungs
        self.sums: dict[str, torch.Tensor] = {}
        self.counts: dict[str, float] = defaultdict(float)
        self.all_keys = [f"{m}.{r}.{k}" for m in MODALITIES for r in range(num_rungs) for k in self.KEYS] + list(self.EXTRA_KEYS)

    def _accum(self, key, val):
        v = val.detach().double()
        self.sums[key] = self.sums[key] + v if key in self.sums else v

    def add_rung(self, rung: int, pair: dict[str, dict[str, torch.Tensor]]) -> None:
        for mod, e in pair.items():
            s, t, sv, tv = e["student"], e["teacher"], e["student_v"], e["teacher_v"]
            d, vd = s - t, sv - tv
            for k, val in (
                ("mse", d.pow(2).mean()), ("err_sq", d.pow(2).sum()), ("ref_sq", t.pow(2).sum()),
                ("verr_sq", vd.pow(2).sum()), ("vref_sq", tv.pow(2).sum()), ("dot", (s * t).sum()), ("s_sq", s.pow(2).sum()),
            ):
                fk = f"{mod}.{rung}.{k}"
                self._accum(fk, val)
                self.counts[fk] += 1.0

    def add_scalar(self, key: str, value: torch.Tensor | float) -> None:
        if key not in self.EXTRA_KEYS:
            raise KeyError(f"{key} is not a reduced RungStats key")
        self._accum(key, torch.as_tensor(value, dtype=torch.float64, device=self._device()))
        self.counts[key] += 1.0

    def _device(self):
        return torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")

    def reduce(self, contribute: bool) -> dict[str, float]:
        keys = self.all_keys
        n = len(keys)
        buf = torch.tensor(
            [float(self.sums[k]) if k in self.sums else 0.0 for k in keys] + [float(self.counts.get(k, 0.0)) for k in keys],
            dtype=torch.float64, device=self._device(),
        )
        if not contribute:
            buf.zero_()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(buf)
        s, c = buf[:n].tolist(), buf[n:].tolist()
        return {k: s[i] / c[i] for i, k in enumerate(keys) if c[i] > 0.0}


def summarize(means: dict[str, float], num_rungs: int, weights: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    wn = wd = 0.0
    for m in MODALITIES:
        rels = []
        for r in range(num_rungs):
            p = f"{m}.{r}"
            if f"{p}.ref_sq" not in means:
                continue
            ref = means[f"{p}.ref_sq"]
            rel = (means[f"{p}.err_sq"] / max(ref, 1e-30)) ** 0.5
            out[f"x0_rel_l2/{m}/rung{r}"] = rel
            out[f"v_rel_l2/{m}/rung{r}"] = (means[f"{p}.verr_sq"] / max(means[f"{p}.vref_sq"], 1e-30)) ** 0.5
            out[f"x0_cos/{m}/rung{r}"] = means[f"{p}.dot"] / max((means[f"{p}.s_sq"] * ref) ** 0.5, 1e-30)
            out[f"x0_mse/{m}/rung{r}"] = means[f"{p}.mse"]
            rels.append(rel)
        if rels:
            avg = sum(rels) / len(rels)
            out[f"x0_rel_l2/{m}/mean"] = avg
            wn += weights[m] * avg
            wd += weights[m]
    out["score"] = wn / max(wd, 1e-30)
    for k, v in means.items():
        if k.startswith(("endpoint.", "keyframe.")):
            out[k.replace(".", "/")] = v
    return out


def keyframe_latents(prepared: Any, final_video: torch.Tensor) -> dict[str, tuple[torch.Tensor, torch.Tensor | None]]:
    import torch.nn.functional as F
    from fastvideo.pipelines.basic.minimax_h3.packing import unpatchify_video_tokens

    ch, frames, h, w = prepared.latent_shape
    vid = unpatchify_video_tokens(final_video[target_slices(prepared)["video"]][None].float(), frames, h, w, ch, (1, 2, 2))[0]
    refs: list[torch.Tensor | None] = []
    pos = 0
    for ref in prepared.references:
        if ref.media_type == "audio":
            continue
        span = ref.num_latent_frames * (ref.latent_height // 2) * (ref.latent_width // 2)
        img = None
        if ref.media_type == "image" and abs(ref.latent_height * w - ref.latent_width * h) <= 0.02 * ref.latent_width * h:
            rows = prepared.reference_video_rows[pos : pos + span].to(vid.device)
            lat = unpatchify_video_tokens(rows[None].float(), 1, ref.latent_height, ref.latent_width, ch, (1, 2, 2))[:, :, 0]
            if (ref.latent_height, ref.latent_width) != (h, w):
                lat = F.interpolate(lat, size=(h, w), mode="area")
            img = lat[0]
        refs.append(img)
        pos += span
    return {nm: (vid[:, fi], refs[ri] if ri < len(refs) else None) for nm, fi, ri in _CASE_PAIRS.get(prepared.spec.case, [])}


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)


__all__ = ["RungStats", "keyframe_latents", "rel_l2", "step_packed", "summarize", "target_slices", "x0_pair"]
