# SPDX-License-Identifier: Apache-2.0

import torch
from tqdm.auto import tqdm

from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs, dit_compile_uses_cudagraphs
from fastvideo.forward_context import set_forward_context
from fastvideo.models.schedulers.scheduling_flow_map_euler_discrete import FlowMapEulerDiscreteScheduler
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.base import PipelineStage
from fastvideo.pipelines.stages.input_validation import InputValidationStage
from fastvideo.pipelines.stages.validators import StageValidators as V
from fastvideo.pipelines.stages.validators import VerificationResult
from fastvideo.utils import PRECISION_TO_TYPE


def align_anyflow_num_frames(num_frames: int) -> int:
    """Round a duration-derived frame count up to AnyFlow's 4n+1 VAE grid."""
    return max(1, (num_frames + 2) // 4 * 4 + 1)


class AnyFlowInputValidationStage(InputValidationStage):

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        if batch.references or any(
                value is not None
                for value in (batch.image_path, batch.pil_image, batch.video_path, batch.video_latent)):
            raise ValueError("AnyFlow text-to-video does not accept image or video conditioning")
        if batch.guidance_scale != 1.0 or batch.true_cfg_scale not in (None, 1.0) or batch.do_classifier_free_guidance:
            raise ValueError("The released AnyFlow checkpoint has fused guidance; use guidance_scale=1.0")
        if batch.height is None or batch.width is None or batch.height % 16 or batch.width % 16:
            raise ValueError("AnyFlow height and width must be multiples of 16")
        if batch.num_frames < 1 or align_anyflow_num_frames(batch.num_frames) != batch.num_frames:
            raise ValueError("AnyFlow requires 4n+1 output frames")
        if batch.sigmas is not None:
            raise ValueError("AnyFlow uses the checkpoint schedule; set num_inference_steps instead of sigmas")
        return super().forward(batch, fastvideo_args)


class AnyFlowDenoisingStage(PipelineStage):
    performance_component_metric = "dit_time_s"

    def __init__(self, transformer: torch.nn.Module, scheduler: FlowMapEulerDiscreteScheduler) -> None:
        super().__init__()
        self.transformer = transformer
        self.scheduler = scheduler

    @torch.no_grad()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        assert batch.latents is not None
        device = get_local_torch_device()
        dtype = PRECISION_TO_TYPE[fastvideo_args.pipeline_config.dit_precision]
        if fastvideo_args.dit_cpu_offload and not fastvideo_args.dit_layerwise_offload:
            self.transformer.to(device)

        latents = batch.latents.to(device=device, dtype=dtype)
        prompt_embeds = batch.prompt_embeds[0].to(device=device, dtype=dtype)
        self.scheduler.set_inference_timesteps(batch.num_inference_steps, device)
        schedule = self.scheduler.timesteps
        batch.timesteps = schedule[:-1]
        trajectory = []

        try:
            for i in tqdm(range(batch.num_inference_steps), desc="AnyFlow denoising", disable=None):
                t = schedule[i].expand(latents.shape[0])
                r = schedule[i + 1].expand_as(t)
                if dit_compile_uses_cudagraphs(self.transformer):
                    torch.compiler.cudagraph_mark_step_begin()
                with set_forward_context(current_timestep=i, attn_metadata=None, forward_batch=batch):
                    velocity = self.transformer(hidden_states=latents,
                                                encoder_hidden_states=prompt_embeds,
                                                timestep=t,
                                                r_timestep=r)
                latents = self.scheduler.step_inference(velocity, latents, i)
                if batch.return_trajectory_latents:
                    trajectory.append(latents)
        finally:
            manager = getattr(self.transformer, "_layerwise_offload_manager", None)
            if fastvideo_args.dit_layerwise_offload and manager is not None and manager.enabled:
                manager.release_all()
            elif fastvideo_args.dit_cpu_offload and not fastvideo_args.dit_layerwise_offload:
                self.transformer.to("cpu")

        if trajectory:
            batch.trajectory_timesteps = schedule[:-1].cpu()
            batch.trajectory_latents = torch.stack(trajectory, dim=1).cpu()
        batch.latents = latents
        return batch

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])
        result.add_check("prompt_embeds", batch.prompt_embeds, [V.list_not_empty, V.list_of_tensors])
        result.add_check("num_inference_steps", batch.num_inference_steps, V.positive_int)
        return result

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])
        return result
