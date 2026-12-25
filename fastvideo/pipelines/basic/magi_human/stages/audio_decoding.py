# SPDX-License-Identifier: Apache-2.0
"""Audio decoding stage for daVinci-MagiHuman.

Decodes the denoised `batch.audio_latents` to a waveform with the Stable Audio
Open 1.0 VAE, mirroring `MagiEvaluator.post_process` in
daVinci-MagiHuman/inference/pipeline/video_generate.py:503. The resampled
waveform (`[samples, audio_channels]`) goes to `batch.extra["audio"]` and its
rate to `batch.extra["audio_sample_rate"]`, which `VideoGenerator._mux_audio`
muxes into the output mp4.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.signal import resample as _scipy_resample

from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.base import PipelineStage
from fastvideo.pipelines.stages.validators import VerificationResult

# 441/512 is daVinci-MagiHuman's audio time-stretch ratio that aligns
# the 44.1 kHz Stable-Audio output with the 25-fps video frame rate.
# See daVinci-MagiHuman/inference/pipeline/video_generate.py:516.
_UPSTREAM_AUDIO_TIME_STRETCH = 441.0 / 512.0

# Stable Audio Open 1.0 native sample rate (per stabilityai/stable-audio-open-1.0
# model card and fastvideo/configs/models/vaes/oobleck.py::OobleckVAEArchConfig.sampling_rate).
_SA_AUDIO_OPEN_SAMPLE_RATE = 44100


def _resample_sinc(audio: np.ndarray, time_stretching: float) -> np.ndarray:
    """Resample the audio to ``new_length = int(L * time_stretching)`` samples.

    Mirrors upstream ``video_process.resample_audio_sinc``: FFT-based
    ``scipy.signal.resample`` avoids the high-frequency aliasing and roll-off
    that ``F.interpolate(mode='linear')`` would introduce.
    """
    if time_stretching == 1.0:
        return audio
    new_length = int(audio.shape[0] * time_stretching)
    return np.asarray(_scipy_resample(audio.astype(np.float32), new_length, axis=0), dtype=np.float32)


class MagiHumanAudioDecodingStage(PipelineStage):
    """Decode `batch.audio_latents` to a waveform using Stable Audio's VAE.

    The VAE is loaded lazily by `SAAudioVAEModel.sa_audio_vae_model` — the
    first call triggers a snapshot_download (requires HF token + accepted
    terms on stabilityai/stable-audio-open-1.0).
    """

    def __init__(self, audio_vae, time_stretching: float = _UPSTREAM_AUDIO_TIME_STRETCH) -> None:
        super().__init__()
        self.audio_vae = audio_vae
        self.time_stretching = time_stretching

    def verify_input(self, batch, fastvideo_args):
        return VerificationResult()

    def verify_output(self, batch, fastvideo_args):
        return VerificationResult()

    @torch.inference_mode()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        latent_audio = getattr(batch, "audio_latents", None)
        if latent_audio is None:
            # Joint AV: missing audio latents means the denoising stage broke.
            raise ValueError("MagiHumanAudioDecodingStage requires batch.audio_latents to be set. "
                             "Did the denoising stage produce them? Joint AV pipeline expects "
                             "both video and audio latents from MagiHumanDenoisingStage.")
        if not fastvideo_args.is_output_rank:
            batch.extra.pop("audio", None)
            batch.extra.pop("audio_sample_rate", None)
            batch.latents = None
            batch.audio_latents = None
            return batch

        # The DiT yields `[B, L, C_latent]`; AutoencoderOobleck expects
        # `[B, C_latent, L]` and decodes to `[B, audio_channels, samples]`.
        audio_out = self.audio_vae.decode(latent_audio.permute(0, 2, 1).contiguous())
        audio_np = _resample_sinc(audio_out.squeeze(0).T.float().cpu().numpy(), self.time_stretching)

        if batch.extra is None:
            batch.extra = {}
        batch.extra["audio"] = audio_np
        batch.extra["audio_sample_rate"] = int(getattr(self.audio_vae, "sampling_rate", _SA_AUDIO_OPEN_SAMPLE_RATE))
        return batch
