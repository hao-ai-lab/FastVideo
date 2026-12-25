# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import contextlib
from typing import Any

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.forward_context import set_forward_context
from fastvideo.logger import init_logger
from fastvideo.pipelines.basic.minimax_h3.packing import MiniMaxH3PackedLayout, build_row_timesteps
from fastvideo.pipelines.basic.minimax_h3.stages.minimax_h3_denoising import _h3_vsa_metadata_builder, _h3_vsa_single_region_segments
from fastvideo.pipelines.basic.minimax_h3.stages.minimax_h3_latent_preparation import MINIMAX_H3_LAYOUT_KEY
from fastvideo.pipelines.basic.open_h3_regenerate_2k.sampling import refine_sigmas
from fastvideo.pipelines.basic.open_h3_regenerate_2k.sharp_curve import SharpCurveBranches
from fastvideo.pipelines.lazy_module import is_lazy_module
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.base import PipelineStage
from fastvideo.pipelines.stages.validators import StageValidators as V, VerificationResult

logger = init_logger(__name__)


class Regenerate2KDenoisingStage(PipelineStage):
    """Euler steps over the refine sigmas with the video clock at ``1 - sigma`` and the silent audio held clean."""

    performance_component_metric = "dit_time_s"

    def __init__(self, transformer: Any, curve: SharpCurveBranches, start_sigma: float | None) -> None:
        super().__init__()
        self.transformer, self.curve, self.start_sigma = transformer, curve, start_sigma

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        r = VerificationResult()
        r.add_check("layout", batch.extra.get(MINIMAX_H3_LAYOUT_KEY), V.not_none)
        r.add_check("prompt_embeds", batch.prompt_embeds, V.list_of_tensors_dims(3))
        r.add_check("latents", batch.latents, V.with_dims(2))
        r.add_check("audio_latents", batch.audio_latents, V.with_dims(2))
        return r

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        r = VerificationResult()
        r.add_check("latents", batch.latents, V.with_dims(2))
        return r

    def _run_euler(
        self,
        batch: ForwardBatch,
        layout: MiniMaxH3PackedLayout,
        state: torch.Tensor,
        sigmas: list[float],
        device: torch.device,
        transformer: Any,
        vsa: tuple[Any, ...] | None,
    ) -> torch.Tensor:
        pos_ids, tags = layout.position_ids.to(device), layout.token_tags.to(device)
        v_idx, a_idx, t_idx = layout.video_indices.to(device), layout.audio_indices.to(device), layout.text_indices.to(
            device)
        prompt, audio = batch.prompt_embeds[0].to(device), batch.audio_latents.to(device=device,
                                                                                  dtype=torch.bfloat16)[None]
        for i, (s_cur, s_nxt) in enumerate(zip(sigmas[:-1], sigmas[1:], strict=True)):
            uniq, inv = build_row_timesteps(layout,
                                            video_timestep=1.0 - s_cur,
                                            audio_timestep=1.0,
                                            condition_video_timestep=1.0,
                                            condition_audio_timestep=1.0)
            uniq, inv = uniq.to(device), inv.to(device)
            self.curve.set_timesteps(uniq)
            attn_meta = (vsa[0].build(current_timestep=i,
                                      patch_size=vsa[1],
                                      VSA_sparsity=vsa[3],
                                      packed_segments=vsa[2],
                                      device=vsa[5],
                                      exempt=True,
                                      dense_layers=(),
                                      tile_size=vsa[4]) if vsa is not None else None)
            torch.compiler.cudagraph_mark_step_begin()
            with set_forward_context(current_timestep=i, attn_metadata=attn_meta, forward_batch=batch):
                vel, _ = transformer(
                    hidden_states=state.to(torch.bfloat16)[None],
                    audio_hidden_states=audio,
                    encoder_hidden_states=prompt,
                    timestep=uniq,
                    timestep_indices=inv,
                    token_tags=tags,
                    position_ids=pos_ids,
                    video_indices=v_idx,
                    audio_indices=a_idx,
                    text_indices=t_idx,
                )
            state = state + (s_cur - s_nxt) * vel[0].float()
            batch.step_index = i
        return state

    @torch.no_grad()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        transformer = self.transformer
        self.curve.attach(transformer.materialize() if is_lazy_module(transformer) else transformer)
        layout = batch.extra.get(MINIMAX_H3_LAYOUT_KEY)
        if not isinstance(layout, MiniMaxH3PackedLayout):
            raise ValueError("The MiniMax-H3 packed layout is missing before denoising.")
        # Sol-Attn keeps the leading [text | reference | condition | audio] rows exact as sinks.
        from fastvideo.models.dits.minimax_h3_sol_attn import set_sink_tokens

        ref_rows = sum(int(r) for _, r, _ in getattr(layout, "reference_segments", ()))
        set_sink_tokens(layout.text_indices.numel() + layout.num_condition_video_rows + ref_rows +
                        layout.audio_indices.numel())

        device = get_local_torch_device()
        sigmas = refine_sigmas(batch.num_inference_steps, self.start_sigma)
        state = batch.latents.to(device)
        # Same VSA metadata builder and packed segments as MiniMax-H3's own denoising stage, so the refine sees the same
        # sparse layout its t2v runs do; the refine layout is a single generated-video region (no reference rows).
        vsa = None
        if (builder := _h3_vsa_metadata_builder(transformer, fastvideo_args)) is not None:
            patch = fastvideo_args.pipeline_config.dit_config.patch_size
            sp = fastvideo_args.VSA_sparsity if fastvideo_args.VSA_sparsity is not None else getattr(
                batch, "VSA_sparsity", 0.0)
            vsa = (builder, patch, _h3_vsa_single_region_segments(layout, patch), float(sp),
                   fastvideo_args.VSA_tile_size, device)

        layerwise = bool(getattr(fastvideo_args, "dit_layerwise_offload", False))
        full_offload = bool(
            getattr(fastvideo_args, "dit_cpu_offload",
                    False)) and not layerwise and not bool(getattr(fastvideo_args, "use_fsdp_inference", False))
        # At 133k tokens PyTorch's default SDPA dispatch picks its flash kernel, 3x slower than cuDNN on B200.
        ctx = sdpa_kernel(SDPBackend.CUDNN_ATTENTION) if device.type == "cuda" else contextlib.nullcontext()
        try:
            if full_offload:
                transformer.to(device)
            with ctx:
                state = self._run_euler(batch, layout, state, sigmas, device, transformer, vsa)
        finally:
            if layerwise and (mgr := getattr(transformer, "_layerwise_offload_manager", None)) is not None and getattr(
                    mgr, "enabled", False):
                mgr.release_all()
            if full_offload:
                transformer.to("cpu")
        batch.latents = state
        return batch


__all__ = ["Regenerate2KDenoisingStage"]
