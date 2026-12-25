# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import torch

from fastvideo.layers.pdd import PDD_GRID_MAX_T, PDDModalitySchedule, pdd_fine_grid, validate_pdd_steps
from fastvideo.logger import init_logger
from fastvideo.pipelines import TrainingBatch
from fastvideo.pipelines.basic.minimax_h3.packing import (
    MINIMAX_H3_AUDIO_CHANNELS,
    unpack_audio_tokens,
    unpatchify_video_tokens,
)
from fastvideo.train.methods.trajectory_matching.pdd_core import PDDModalityBlock
from fastvideo.train.models.minimax_h3.minimax_h3 import _AUDIO_LATENT_CHANNELS, _VIDEO_LATENT_CHANNELS
from fastvideo.train.models.minimax_h3.minimax_h3_dmd import _DMD_TIMESTEP_SCALE, _FASTGEN_MAX_T, MiniMaxH3DMDModel

logger = init_logger(__name__)
assert _FASTGEN_MAX_T == PDD_GRID_MAX_T

if TYPE_CHECKING:

    class _PDDMixinHost(MiniMaxH3DMDModel):
        pass
else:
    _PDDMixinHost = object


class MiniMaxH3PDDMixin(_PDDMixinHost):
    training_config: Any
    _supports_cross_sample_sequence_packing = False
    pdd_model_dtype = torch.bfloat16

    def __init__(self, *, pdd_steps: int, **kwargs: Any) -> None:
        self.pdd_steps = validate_pdd_steps(pdd_steps)
        super().__init__(**kwargs)
        actual = getattr(self.transformer, "pdd_steps", None)
        if actual != self.pdd_steps:
            raise RuntimeError(f"MiniMaxH3PDDModel asked for pdd_steps={self.pdd_steps} but loaded a transformer "
                               f"with pdd_steps={actual!r} (init_from overrides the grid through its config.json)")

    def _dit_arch_overrides(self) -> dict[str, Any]:
        return {"pdd_steps": self.pdd_steps}

    def pdd_fine_grid(self, device: torch.device) -> torch.Tensor:
        return pdd_fine_grid(self.pdd_steps, max_t=PDD_GRID_MAX_T, device=device)

    def pdd_modality_schedules(self, batch: TrainingBatch) -> tuple[PDDModalityBlock, ...]:
        layout = self._batch_latent_layout(batch)
        if getattr(layout, "num_documents", 1) != 1:
            raise ValueError("H3 PDD supports one real document plus capacity padding, not multi-document packing")
        slices = dict(layout.modality_slices())
        return (
            PDDModalityBlock("video", slices["video"], PDDModalitySchedule(self.video_scheduler_shift)),
            PDDModalityBlock("audio", slices["audio"], PDDModalitySchedule(self.audio_scheduler_shift)),
        )

    def pdd_timestep(self, base: torch.Tensor) -> torch.Tensor:
        flat = base.to(torch.float64).reshape(-1)
        if flat.numel() > 1 and bool((flat != flat[0]).any()):
            raise ValueError("MiniMaxH3PDDModel packs one document per batch; every sample must share a base time")
        return flat * _DMD_TIMESTEP_SCALE

    def predict_pdd_heads(
        self,
        state: torch.Tensor,
        timestep: torch.Tensor,
        batch: TrainingBatch,
        *,
        conditional: bool = True,
        cfg_uncond: dict[str, Any] | None = None,
        attn_kind: Literal["dense", "vsa"] = "vsa",
        head_window: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        start, end = (0, self.pdd_steps) if head_window is None else head_window
        if not (0 <= start < end <= self.pdd_steps):
            raise ValueError(f"head_window must satisfy 0 <= start < end <= {self.pdd_steps}, got {head_window}")
        n_heads = end - start
        noisy_video = self._bind_packed_forward_inputs(state, timestep, batch)
        vid_rows, aud_rows, (n_vid, lat_h, lat_w), n_aud = self._joint_forward_rows(noisy_video,
                                                                                    batch,
                                                                                    conditional=conditional,
                                                                                    cfg_uncond=cfg_uncond,
                                                                                    attn_kind=attn_kind)
        # Widened projections are channel-major across heads: slice the requested window first.
        vs, as_ = vid_rows.shape[-1] // self.pdd_steps, aud_rows.shape[-1] // self.pdd_steps
        vid = unpatchify_video_tokens(vid_rows[..., start * vs:end * vs], n_vid, lat_h, lat_w,
                                      n_heads * _VIDEO_LATENT_CHANNELS,
                                      self.transformer.patch_size).view(n_heads, _VIDEO_LATENT_CHANNELS, n_vid, lat_h,
                                                                        lat_w)
        aud = unpack_audio_tokens(aud_rows[0, :, start * as_:end * as_],
                                  n_aud).view(MINIMAX_H3_AUDIO_CHANNELS, n_heads, _AUDIO_LATENT_CHANNELS, n_aud)
        slices = dict(self._batch_latent_layout(batch).modality_slices())
        heads = vid_rows.new_zeros((n_heads, state.shape[-1]), dtype=state.dtype)
        heads[:, slices["video"]].view(n_heads, n_vid, _VIDEO_LATENT_CHANNELS, lat_h,
                                       lat_w).copy_(vid.permute(0, 2, 1, 3, 4))
        heads[:, slices["audio"]].view(n_heads, MINIMAX_H3_AUDIO_CHANNELS, _AUDIO_LATENT_CHANNELS,
                                       n_aud).copy_(aud.permute(1, 0, 2, 3))
        return heads.neg_()[None]

    def predict_pdd_fused(
        self,
        state: torch.Tensor,
        timestep: torch.Tensor,
        start: int,
        end: int,
        fine_grid: torch.Tensor,
        batch: TrainingBatch,
        *,
        precision_decoding: torch.dtype,
        conditional: bool = True,
        cfg_uncond: dict[str, Any] | None = None,
        attn_kind: Literal["dense", "vsa"] = "vsa",
    ) -> torch.Tensor:
        weights = {b.name: b.schedule.integration_weights(fine_grid) for b in self.pdd_modality_schedules(batch)}
        with self.transformer.fuse_pdd_block(start, end, weights, precision_decoding):
            return self.predict_noise(state,
                                      timestep,
                                      batch,
                                      conditional=conditional,
                                      cfg_uncond=cfg_uncond,
                                      attn_kind=attn_kind)


class MiniMaxH3PDDModel(MiniMaxH3PDDMixin, MiniMaxH3DMDModel):
    pass


__all__ = ["MiniMaxH3PDDMixin", "MiniMaxH3PDDModel"]
