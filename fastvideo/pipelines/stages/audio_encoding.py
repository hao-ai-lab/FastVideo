# SPDX-License-Identifier: Apache-2.0
"""Audio conditioning stage for speech-driven video (Wan2.2-S2V).

Load -> resample to wav2vec2's 16kHz -> encode -> resample the feature stream to the video frame rate -> bucket into a
per-frame window. If the audio features and the video latents disagree on frame count, nothing crashes -- the lips just
drift out of sync. ``verify_output`` pins the frame count for that reason.
"""
import os
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch
import torch.nn.functional as F

from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.base import PipelineStage
from fastvideo.pipelines.stages.validators import VerificationResult

logger = init_logger(__name__)

WAV2VEC_SAMPLE_RATE = 16000
WAV2VEC_FEATURE_RATE = 50  # wav2vec2 emits one frame per 20ms
REFERENCE_VIDEO_RATE = 30  # the rate Wan-S2V's audio features are aligned to
# ``batch.extra`` key: how many video frames' worth of audio to bucket. A
# multi-clip pipeline sets it to cover every clip; absent, it is ``num_frames``.
EXTRA_AUDIO_FRAMES = "s2v_audio_frames"


def _resample_features(features: torch.Tensor,
                       input_rate: int,
                       output_rate: int,
                       output_len: int | None = None) -> torch.Tensor:
    """Linearly resample a [..., T, C] feature stream between frame rates."""
    *leading, frames, channels = features.shape
    # F.interpolate in linear mode only accepts [batch, channels, time].
    flat = features.reshape(-1, frames, channels).transpose(1, 2)
    if output_len is None:
        output_len = int(frames / float(input_rate) * output_rate)
    resampled = F.interpolate(flat, size=output_len, align_corners=True, mode="linear")
    return resampled.transpose(1, 2).reshape(*leading, output_len, channels)


class AudioEncodingStage(PipelineStage):
    """Waveform -> per-frame audio embeddings for the DiT's audio injector.

    Writes ``batch.audio_embeds`` with shape ``[B, num_layers, C_a, num_frames]``.
    All wav2vec2 hidden states are kept, not just the last: the model learns its
    own weighting over encoder depth (``casual_audio_encoder.weights``).
    """

    def __init__(self, audio_encoder, audio_processor) -> None:
        super().__init__()
        self.audio_encoder = audio_encoder
        self.audio_processor = audio_processor

    def _load_waveform(self, audio_path: str) -> tuple[np.ndarray, np.ndarray, int]:
        """Returns (mono 16kHz waveform for wav2vec2, native waveform to mux into the video, native sample rate)."""
        try:
            import librosa
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError("Speech-to-video needs librosa to decode audio. Install it with "
                              "`uv pip install librosa`.") from exc

        # librosa reads local files only.
        local_path, cleanup = audio_path, False
        url = urlparse(audio_path)
        if url.scheme in ("http", "https"):
            with tempfile.NamedTemporaryFile(suffix=Path(url.path).suffix or ".wav", delete=False) as tmp:
                with urllib.request.urlopen(audio_path) as response:
                    tmp.write(response.read())
                local_path, cleanup = tmp.name, True
        try:
            native, native_rate = librosa.load(local_path, sr=None, mono=False)
        finally:
            if cleanup:
                os.unlink(local_path)
        mono = librosa.to_mono(native) if native.ndim > 1 else native
        encoder_input = librosa.resample(mono, orig_sr=native_rate, target_sr=WAV2VEC_SAMPLE_RATE)
        return encoder_input, native, int(native_rate)

    def _bucket_to_frames(self, features: torch.Tensor, num_frames: int, fps: int, window: int = 0) -> torch.Tensor:
        """Pick the feature window around each video frame's own timestamp; ``features`` is [B, num_layers, T, C] at
        REFERENCE_VIDEO_RATE."""
        batch, num_layers, total, dim = features.shape
        # Keep the ratio fractional: rounding 30/16 to 1 makes a 5s video read only 2.6s of audio, and nothing
        # errors -- the lips just drift.
        step = REFERENCE_VIDEO_RATE / float(fps)
        span = max(1, int(round(step)))
        silence = features.new_zeros(batch, num_layers, dim * (2 * window + 1))
        out = []
        for i in range(num_frames):
            centre = int(round(i * step))
            if centre >= total:
                # Past the end of the track: silence rather than looping the last sound.
                out.append(silence)
                continue
            idx = [min(max(centre + offset * span, 0), total - 1) for offset in range(-window, window + 1)]
            out.append(features[:, :, idx].flatten(start_dim=-2))
        return torch.stack(out, dim=0).permute(1, 2, 3, 0)  # [B, num_layers, C, num_frames]

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        device = self.audio_encoder.device
        waveform, native, native_rate = self._load_waveform(batch.audio_path)
        # Kept for the saved video; the pipeline trims it once the final frame count is known.
        batch.extra["audio"] = native
        batch.extra["audio_sample_rate"] = native_rate
        inputs = self.audio_processor(waveform, sampling_rate=WAV2VEC_SAMPLE_RATE, return_tensors="pt")

        with torch.no_grad():
            outputs = self.audio_encoder(inputs.input_values.to(device), output_hidden_states=True)
        # [num_layers, B, T, C] -> [B, num_layers, T, C]. The batch axis has to
        # stay explicit: ``squeeze(1)`` only drops it while B == 1, and a 4-D
        # tensor then gets its batch axis read as time by the resampler below.
        features = torch.stack(outputs.hidden_states).permute(1, 0, 2, 3)
        features = _resample_features(features, WAV2VEC_FEATURE_RATE, REFERENCE_VIDEO_RATE)

        assert batch.num_frames is not None and batch.fps is not None
        audio_frames = batch.extra.get(EXTRA_AUDIO_FRAMES, batch.num_frames)
        batch.audio_embeds = self._bucket_to_frames(features, audio_frames, batch.fps)
        logger.info("Encoded %s -> audio embeds %s", batch.audio_path, tuple(batch.audio_embeds.shape))
        return batch

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("audio_path", batch.audio_path, lambda v: isinstance(v, str) and bool(v))
        result.add_check("num_frames", batch.num_frames, lambda v: isinstance(v, int) and v > 0)
        result.add_check("fps", batch.fps, lambda v: isinstance(v, int) and v > 0)
        return result

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        expected = batch.extra.get(EXTRA_AUDIO_FRAMES, batch.num_frames)
        result.add_check("audio_embeds", batch.audio_embeds, lambda v: v is not None and v.shape[-1] == expected)
        result.add_check("audio", batch.extra.get("audio"), lambda v: v is not None)
        return result
