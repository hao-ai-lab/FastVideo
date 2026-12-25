# SPDX-License-Identifier: Apache-2.0
import torch

from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.models.vaes.common import ParallelTiledVAE
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.base import PipelineStage
from fastvideo.pipelines.stages.validators import V, VerificationResult
from fastvideo.utils import PRECISION_TO_TYPE

logger = init_logger(__name__)


class EncodingStage(PipelineStage):

    def __init__(self, vae: ParallelTiledVAE) -> None:
        self.vae: ParallelTiledVAE = vae

    @torch.no_grad()
    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        res = VerificationResult()
        res.add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])
        return res

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        res = VerificationResult()
        res.add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])
        return res

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        assert batch.latents is not None and isinstance(batch.latents, torch.Tensor)
        dev = get_local_torch_device()
        self.vae = self.vae.to(dev)

        vae_dtype = PRECISION_TO_TYPE[fastvideo_args.pipeline_config.vae_precision]
        use_autocast = vae_dtype != torch.float32 and not fastvideo_args.disable_autocast
        pixels = (batch.latents * 2.0 - 1.0).clamp(-1, 1).to(dev)

        with torch.autocast(device_type="cuda", dtype=vae_dtype, enabled=use_autocast):
            if fastvideo_args.pipeline_config.vae_tiling:
                self.vae.enable_tiling()
            if not use_autocast:
                pixels = pixels.to(vae_dtype)
            batch.latents = self.vae.encode(pixels).mean

        if hasattr(self, "maybe_free_model_hooks"):
            self.maybe_free_model_hooks()
        if fastvideo_args.vae_cpu_offload:
            self.vae.to("cpu")
        return batch
