# SPDX-License-Identifier: Apache-2.0
import weakref

import torch

from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.models.loader.component_loader import VAELoader
from fastvideo.models.vaes.common import ParallelTiledVAE
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.base import PipelineStage
from fastvideo.pipelines.stages.validators import StageValidators as V
from fastvideo.pipelines.stages.validators import VerificationResult
from fastvideo.utils import PRECISION_TO_TYPE

logger = init_logger(__name__)


class DecodingStage(PipelineStage):
    """Stage for decoding latent representations into pixel space."""
    performance_component_metric = "vae_decode_time_s"

    def __init__(self, vae, pipeline=None) -> None:
        self.vae: ParallelTiledVAE = vae
        self.pipeline = weakref.ref(pipeline) if pipeline else None

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])
        return result

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("output", batch.output, [V.is_tensor, V.with_dims(5)])
        return result

    def _is_flux2_packed(self, latents: torch.Tensor) -> bool:
        """Whether the latents hold the VAE's ``latent_channels`` packed into 2x2 patches, as the Flux2 DiT emits them."""
        pqc = getattr(self.vae, "post_quant_conv", None) if hasattr(self.vae, "bn") else None
        if pqc is None:
            return False
        return latents.shape[1 if latents.ndim >= 4 else -1] == pqc.weight.shape[1] * 4

    def _denormalize_latents(self, latents: torch.Tensor, fastvideo_args: FastVideoArgs) -> torch.Tensor:
        """Convert normalized latents into the VAE's expected latent space."""
        # Some VAEs handle latent (de)normalization internally.
        if bool(getattr(self.vae, "handles_latent_denorm", False)):
            return latents

        # Matrix-Game 2.0-style: z = z * std + mean. Some configs declare these
        # fields as None, so test the values rather than mere attribute presence.
        cfg = getattr(self.vae, "config", None)
        mean = getattr(cfg, "latents_mean", None)
        std = getattr(cfg, "latents_std", None)
        if mean is not None and std is not None:
            # Preserve the released LingBot reciprocal arithmetic and its float32 rounding for numeric alignment
            # See Lingbot: https://github.com/Robbyant/lingbot-video/blob/a638721cf2271804d02738b69f2ad788c4a559fc/lingbot_video/pipeline_lingbot_video.py#L282
            is_lingbot = type(fastvideo_args.pipeline_config).__name__.startswith("LingBotVideo")
            dtype = torch.float32 if is_lingbot else latents.dtype
            latents_mean, latents_std = (torch.tensor(value, device=latents.device, dtype=dtype).view(1, -1, 1, 1, 1)
                                         for value in (mean, std))
            if is_lingbot:
                return latents.float() / (1.0 / latents_std) + latents_mean
            return latents * latents_std + latents_mean

        # Diffusers-style: scaling_factor (+ optional shift_factor), read from
        # the module only. Nearly every VAE *config* also carries a
        # scaling_factor whose decode() already accounts for it, so sourcing it
        # from cfg here would newly divide latents for VAEs that have always
        # passed through untouched (flux2, hunyuanvideo, hunyuanvideo15, ltx2).
        def matched(factor: float | torch.Tensor) -> float | torch.Tensor:
            return factor.to(latents.device, latents.dtype) if isinstance(factor, torch.Tensor) else factor

        scaling_factor = getattr(self.vae, "scaling_factor", None)
        if scaling_factor is not None:
            latents = latents / matched(scaling_factor)
            shift_factor = getattr(self.vae, "shift_factor", None)
            if shift_factor is not None:
                latents = latents + matched(shift_factor)
        return latents

    @staticmethod
    def _unpatchify_latents(latents: torch.Tensor) -> torch.Tensor:
        """Inverse of 2x2 patch packing: ``(B, C*4, H', W') -> (B, C, 2*H', 2*W')``."""
        batch_size, num_channels, height, width = latents.shape
        latents = latents.reshape(batch_size, num_channels // 4, 2, 2, height, width).permute(0, 1, 4, 2, 5, 3)
        return latents.reshape(batch_size, num_channels // 4, height * 2, width * 2)

    def _flux2_bn_denorm_and_unpatchify(self, latents: torch.Tensor) -> torch.Tensor:
        """BN denormalize then unpatchify packed latents of any channel count for VAE decode."""
        running_mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(latents.device, latents.dtype)
        running_var = self.vae.bn.running_var.view(1, -1, 1, 1).to(latents.device, latents.dtype)
        cfg = getattr(self.vae, "config", None)
        arch = getattr(cfg, "arch_config", None) if cfg else None
        eps = getattr(arch, "batch_norm_eps", None) or getattr(cfg, "batch_norm_eps", 1e-5)
        bn_std = torch.sqrt(torch.clamp(running_var + eps, min=1e-6))
        return self._unpatchify_latents(latents * bn_std + running_mean)

    def _prepare_vae(self, latents: torch.Tensor,
                     fastvideo_args: FastVideoArgs) -> tuple[torch.Tensor, torch.dtype, bool]:
        """Move the VAE and latents to the device; return the latents, the VAE dtype and whether to autocast."""
        self.vae = self.vae.to(get_local_torch_device())
        latents = latents.to(get_local_torch_device())
        config = fastvideo_args.pipeline_config
        # The decode-only override falls back to vae_precision.
        vae_dtype = PRECISION_TO_TYPE[config.vae_decode_precision or config.vae_precision]
        autocast_enabled = (vae_dtype != torch.float32) and not fastvideo_args.disable_autocast
        return latents, vae_dtype, autocast_enabled

    @torch.no_grad()
    def decode(self, latents: torch.Tensor, fastvideo_args: FastVideoArgs) -> torch.Tensor:
        """Decode (batch, channels, frames, height, width) latents into pixels in [0, 1]."""
        latents, vae_dtype, vae_autocast_enabled = self._prepare_vae(latents, fastvideo_args)

        # Flux2: skip denormalize on packed latents; BN denorm runs below instead
        if not (latents.ndim == 5 and self._is_flux2_packed(latents)):
            latents = self._denormalize_latents(latents, fastvideo_args)

        # The released LingBot decoder enters Wan VAE in channels-last-3d
        # layout; matching that boundary avoids selecting a different Conv3d path.
        if type(fastvideo_args.pipeline_config).__name__.startswith("LingBotVideo") and latents.ndim == 5:
            latents = latents.contiguous(memory_format=torch.channels_last_3d)

        with torch.autocast(device_type="cuda", dtype=vae_dtype, enabled=vae_autocast_enabled):
            if fastvideo_args.pipeline_config.vae_tiling:
                self.vae.enable_tiling()
            if not vae_autocast_enabled:
                latents = latents.to(vae_dtype)
            # Flux2's image VAE expects 4D (B, C, H, W); squeeze the singleton T
            # only for Flux2 packed latents. Gated on `_is_flux2_packed` so video
            # VAEs that legitimately decode 5D latents with T=1 are untouched.
            squeezed_for_vae = latents.ndim == 5 and latents.shape[2] == 1 and self._is_flux2_packed(latents)
            if squeezed_for_vae:
                latents = latents.squeeze(2)
            # Flux2 packed: BN denorm + unpatchify for VAE decode.
            # BN denorm is the complete inverse normalisation for Flux2 (no
            # scaling_factor/shift_factor step), matching Diffusers.
            if latents.ndim == 4 and self._is_flux2_packed(latents):
                latents = self._flux2_bn_denorm_and_unpatchify(latents)
            image = self.vae.decode(latents)
            # Unwrap diffusers-style DecoderOutput / tuple (Flux2 VAE returns a
            # DecoderOutput). No-op for existing VAEs that return a plain tensor.
            if hasattr(image, "sample"):
                image = image.sample
            elif isinstance(image, tuple | list):
                image = image[0]
            if squeezed_for_vae:
                image = image.unsqueeze(2)

        return (image / 2 + 0.5).clamp(0, 1)

    @torch.no_grad()
    def streaming_decode(
        self,
        latents: torch.Tensor,
        fastvideo_args: FastVideoArgs,
        cache: list[torch.Tensor | None] | None = None,
        is_first_chunk: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor | None]]:
        """Decode one chunk of latents into pixels in [0, 1]; returns the frames and the updated VAE cache."""
        latents, vae_dtype, vae_autocast_enabled = self._prepare_vae(latents, fastvideo_args)
        latents = self._denormalize_latents(latents, fastvideo_args)
        if cache is None:
            cache = self.vae.get_streaming_cache()

        with torch.autocast(device_type="cuda", dtype=vae_dtype, enabled=vae_autocast_enabled):
            if fastvideo_args.pipeline_config.vae_tiling:
                self.vae.enable_tiling()
            if not vae_autocast_enabled:
                latents = latents.to(vae_dtype)
            image, cache = self.vae.streaming_decode(latents, cache, is_first_chunk)

        assert cache is not None, "cache should not be None after streaming_decode"
        return (image / 2 + 0.5).clamp(0, 1), cache

    @torch.no_grad()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        """Decode ``batch.latents`` into ``batch.output`` (float32); ``output_type == "latent"`` skips the VAE."""
        # load vae if not already loaded (used for memory constrained devices)
        pipeline = self.pipeline() if self.pipeline else None
        if not fastvideo_args.model_loaded["vae"]:
            self.vae = VAELoader().load(fastvideo_args.model_paths["vae"], fastvideo_args)
            if pipeline:
                pipeline.add_module("vae", self.vae)
            fastvideo_args.model_loaded["vae"] = True

        if fastvideo_args.output_type == "latent":
            frames = batch.latents
            if frames.ndim == 5 and frames.shape[2] == 1 and self._is_flux2_packed(frames):
                frames = self._flux2_bn_denorm_and_unpatchify(frames.squeeze(2)).unsqueeze(2)
        else:
            frames = self.decode(batch.latents, fastvideo_args)

        if batch.return_trajectory_decoded:
            batch.trajectory_decoded = []
            assert batch.trajectory_latents is not None, "batch should have trajectory latents"
            # batch.trajectory_latents is [batch_size, timesteps, channels, frames, height, width]
            for idx in range(batch.trajectory_latents.shape[1]):
                logger.info("decoding trajectory latent for timestep: %s", batch.trajectory_timesteps[idx])
                decoded_frames = self.decode(batch.trajectory_latents[:, idx, :, :, :, :], fastvideo_args)
                batch.trajectory_decoded.append(decoded_frames.cpu().float())

        batch.output = frames.to(torch.float32)

        if hasattr(self, 'maybe_free_model_hooks'):
            self.maybe_free_model_hooks()
        if fastvideo_args.vae_cpu_offload:
            self.vae.to("cpu")

        if torch.backends.mps.is_available():
            del self.vae
            if pipeline is not None and "vae" in pipeline.modules:
                del pipeline.modules["vae"]
            fastvideo_args.model_loaded["vae"] = False

        return batch
