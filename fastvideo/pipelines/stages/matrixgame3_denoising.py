# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import torch

from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.forward_context import set_forward_context
from fastvideo.logger import init_logger
from fastvideo.models.dits.lingbotworld.cam_utils import compute_relative_poses
from fastvideo.models.dits.matrixgame3.utils import (
    build_extrinsics_from_actions,
    build_matrixgame3_action_preset,
    build_plucker_from_c2ws,
    build_plucker_from_pose,
    interpolate_camera_poses_handedness,
    select_memory_idx_fov,
)
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.denoising import DenoisingStage
from fastvideo.pipelines.stages.validators import StageValidators as V
from fastvideo.pipelines.stages.validators import VerificationResult

logger = init_logger(__name__)

_CLIP, _FIRST, _PAST = 56, 57, 16


def _lat_idx(f: int) -> int:
    return (f - 1) // 4 + 1


class MatrixGame3DenoisingStage(DenoisingStage):
    def _infer_num_iterations(self, batch: ForwardBatch) -> int:
        if batch.num_iterations is not None:
            return batch.num_iterations
        if isinstance(batch.num_frames, int) and batch.num_frames > _FIRST:
            step = _CLIP - _PAST
            return 1 + max(0, (batch.num_frames - _FIRST + step - 1) // step)
        return 1

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        del fastvideo_args
        res = VerificationResult()
        for k, v, rule in (
            ("latents", batch.latents, [V.is_tensor, V.with_dims(5)]),
            ("prompt_embeds", batch.prompt_embeds, V.list_not_empty),
            ("image_embeds", batch.image_embeds, V.is_list),
            ("image_latent", batch.image_latent, V.none_or_tensor_with_dims(5)),
            ("num_inference_steps", batch.num_inference_steps, V.positive_int),
            ("guidance_scale", batch.guidance_scale, V.positive_float),
            ("eta", batch.eta, V.non_negative_float),
            ("generator", batch.generator, V.generator_or_list_generators),
            ("do_classifier_free_guidance", batch.do_classifier_free_guidance, V.bool_value),
            ("negative_prompt_embeds", batch.negative_prompt_embeds, lambda x: not batch.do_classifier_free_guidance or V.list_not_empty(x)),
        ):
            res.add_check(k, v, rule)
        return res

    def _build_memory(self, clips, ext, sf, ef, kb, ms, plucker_clip, th, tw, lh, lw, dev, dt):
        if not clips:
            return None, None, None, None, None, plucker_clip
        refs = [ef - off for off in range(1, 34, 8)]
        sel = select_memory_idx_fov(ext, sf, refs, height=th, width=tw)
        if sel:
            sel[-1] = 4
        pluckers, mem_idx = [], []
        for mf, rf in zip(sel, refs, strict=False):
            mem_idx.append(_lat_idx(mf))
            bs = ((mf - 1) // 4) * 4 + 1 if mf > 0 else 1
            blk = ext[bs : bs + 4]
            mp = interpolate_camera_poses_handedness(
                np.linspace(bs, bs + blk.shape[0] - 1, blk.shape[0]),
                blk[:, :3, :3].detach().cpu().numpy(),
                blk[:, :3, 3].detach().cpu().numpy(),
                np.array([bs + 3], dtype=np.float32),
            ).to(device=dev, dtype=dt)
            rel = compute_relative_poses(torch.cat((ext[rf : rf + 1].to(dev, dt), mp), 0), framewise=False)[1:2]
            pluckers.append(build_plucker_from_pose(rel, target_h=th, target_w=tw, latent_h=lh, latent_w=lw).to(dev, dt))
        if not pluckers:
            return None, None, None, None, mem_idx, plucker_clip
        xm = torch.cat(clips, 2)[:, :, mem_idx]
        b, nm = kb.shape[0], len(mem_idx)
        return (
            xm,
            xm.new_zeros((xm.shape[0], xm.shape[2] * xm.shape[3] * xm.shape[4] // 4)),
            torch.ones((b, nm, ms.shape[-1]), device=dev, dtype=dt),
            -torch.ones((b, nm, kb.shape[-1]), device=dev, dtype=dt),
            mem_idx,
            torch.cat((*pluckers, plucker_clip), 2),
        )

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        assert batch.latents is not None and batch.image_latent is not None and batch.prompt_embeds
        dt, ac = torch.bfloat16, not fastvideo_args.disable_autocast
        dev = batch.latents.device
        step_kw = self.prepare_extra_func_kwargs(self.scheduler.step, {"generator": batch.generator, "eta": batch.eta})

        lat, img = batch.latents, batch.image_latent.to(dev, dt)
        lh, lw = lat.shape[-2], lat.shape[-1]
        ps = getattr(self.transformer, "patch_size", (1, 2, 2))
        ph, pw = int(ps[1]), int(ps[2])
        ah, aw = (lh // ph) * ph, (lw // pw) * pw
        if (ah, aw) != (lh, lw):
            logger.warning("Cropping MatrixGame3 latents to patch-aligned size: (%d, %d) -> (%d, %d), patch=(%d,%d)", lh, lw, ah, aw, ph, pw)
            lat, img, lh, lw = lat[:, :, :, :ah, :aw], img[:, :, :, :ah, :aw], ah, aw

        sr = fastvideo_args.pipeline_config.vae_config.arch_config.spatial_compression_ratio
        th, tw = lh * sr, lw * sr
        n_it = self._infer_num_iterations(batch)
        tot_f = _FIRST + max(0, n_it - 1) * (_CLIP - _PAST)

        if batch.keyboard_cond is None or batch.mouse_cond is None:
            kb, ms = build_matrixgame3_action_preset(tot_f, seed=batch.seed)
            batch.keyboard_cond, batch.mouse_cond = kb.unsqueeze(0).to(dev, dt), ms.unsqueeze(0).to(dev, dt)
        else:
            batch.keyboard_cond, batch.mouse_cond = batch.keyboard_cond.to(dev, dt), batch.mouse_cond.to(dev, dt)
        assert batch.keyboard_cond.shape[0] == 1, f"MatrixGame3 denoising stage requires batch_size=1; got {batch.keyboard_cond.shape[0]}."

        ext = build_extrinsics_from_actions(batch.keyboard_cond[0], batch.mouse_cond[0]).to(dev)
        neg = batch.negative_prompt_embeds or []
        use_cfg = bool(batch.use_base_model and batch.do_classifier_free_guidance and neg)
        g = batch.generator[0] if isinstance(batch.generator, list) else batch.generator
        gen = g if isinstance(g, torch.Generator) else None

        clips: list[torch.Tensor] = []
        for ci in range(n_it):
            try:
                self.scheduler.set_timesteps(batch.num_inference_steps, device=dev, shift=fastvideo_args.pipeline_config.flow_shift)
            except TypeError:
                self.scheduler.set_timesteps(batch.num_inference_steps, device=dev)
            ts = self.scheduler.timesteps
            first = ci == 0
            ef = _FIRST if first else _FIRST + ci * (_CLIP - _PAST)
            sf = 0 if first else ef - _CLIP
            nlf = (_FIRST - 1) // 4 + 1 if first else _CLIP // 4
            cn = min(1 if first else 4, img.shape[2])
            ls, le = _lat_idx(sf), _lat_idx(ef)

            ckb, cms = batch.keyboard_cond[:, sf:ef], batch.mouse_cond[:, sf:ef]
            cur = torch.randn((lat.shape[0], lat.shape[1], le - ls, lh, lw), generator=gen, dtype=dt).to(dev)
            cur[:, :, :cn] = img[:, :, :cn]

            if batch.c2ws_plucker_emb is not None:
                p_nomem = batch.c2ws_plucker_emb[:, :, sf:ef].to(dev, dt)
            else:
                p_nomem = build_plucker_from_c2ws(
                    ext[sf:ef], np.linspace(sf, ef - 1, ef - sf), np.linspace(0 if first else sf + 3, ef - 1, nlf),
                    target_h=th, target_w=tw, latent_h=lh, latent_w=lw, framewise=True,
                ).to(dev, dt)

            xm, tm, msm, kbm, midx, plk = self._build_memory(clips, ext, sf, ef, ckb, cms, p_nomem, th, tw, lh, lw, dev, dt)
            with self.progress_bar(total=len(ts)) as pbar:
                for t in ts:
                    if getattr(self, "interrupt", False):
                        break
                    inp = self.scheduler.scale_model_input(cur, t) if hasattr(self.scheduler, "scale_model_input") else cur
                    tt = inp.new_full((inp.shape[2], inp.shape[3] * inp.shape[4] // 4), t)
                    tt[:cn].zero_()
                    tt = tt.flatten().unsqueeze(0)
                    with torch.autocast("cuda", dtype=dt, enabled=ac), set_forward_context(current_timestep=t, attn_metadata=None, forward_batch=batch):
                        pred = self.transformer(
                            inp, batch.prompt_embeds, tt, mouse_cond=cms, keyboard_cond=ckb,
                            x_memory=xm, timestep_memory=tm, mouse_cond_memory=msm, keyboard_cond_memory=kbm,
                            c2ws_plucker_emb=plk, memory_latent_idx=midx, predict_latent_idx=(ls, le),
                        )
                        if use_cfg:
                            pu = self.transformer(
                                inp, neg, tt, mouse_cond=torch.ones_like(cms), keyboard_cond=-torch.ones_like(ckb),
                                x_memory=None, timestep_memory=None, mouse_cond_memory=None, keyboard_cond_memory=None,
                                c2ws_plucker_emb=p_nomem, memory_latent_idx=None, predict_latent_idx=(ls, le),
                            )
                            pred = pu + batch.guidance_scale * (pred - pu)
                    if pred.shape != cur.shape:
                        at, ah_, aw_ = min(pred.shape[2], cur.shape[2]), min(pred.shape[3], cur.shape[3]), min(pred.shape[4], cur.shape[4])
                        logger.warning("Aligning noise/sample shapes before scheduler.step: noise=%s sample=%s -> (*,*,%d,%d,%d)", tuple(pred.shape), tuple(cur.shape), at, ah_, aw_)
                        pred, cur = pred[:, :, :at, :ah_, :aw_], cur[:, :, :at, :ah_, :aw_]
                    cur = self.scheduler.step(pred, t, cur, **step_kw, return_dict=False)[0]
                    cur[:, :, :cn] = img[:, :, :cn]
                    pbar.update()
            img = cur[:, :, -4:].detach()
            clips.append((cur if first else cur[:, :, -10:]).detach())
        batch.latents = torch.cat(clips, 2)
        return batch
