# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 Preview pipeline configuration (540p text-to-video + audio).

Defaults follow ``configs/magi2_preview.json`` and the ``540p`` preset of
SandAI-org/MAGI-2-preview (revision 073c84f2). The DiT denoises video and
audio latents jointly; the video is decoded with the Wan2.2 (z=48) VAE and
the audio with Stable Audio Open's autoencoder. The ``refiner_*`` fields
follow ``configs/magi2_refiner.json`` and the ``1080p`` preset (preview DiT,
then the refiner DiT, then the Turbo VAE).
"""

from dataclasses import dataclass, field

from fastvideo.configs.models import DiTConfig, EncoderConfig, VAEConfig
from fastvideo.configs.models.dits.magi2 import Magi2PreviewConfig
from fastvideo.configs.models.encoders import Qwen3_5TextConfig
from fastvideo.configs.pipelines.base import PipelineConfig
from fastvideo.models.wan.vae_config import WanVAEConfig

# The release's default negative prompt (inference/pipeline/inference_engine.py:
# DEFAULT_NEGATIVE_PROMPT). It covers the picture, the sound and the speech,
# because CFG steers video and audio with the same unconditional branch.
MAGI2_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
    "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly "
    "drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy "
    "background, three legs, many people in the background, walking backwards"
    ", low quality, worst quality, poor quality, noise, background noise, hiss, hum, buzz, crackle, static, "
    "compression artifacts, MP3 artifacts, digital clipping, distortion, muffled, muddy, unclear, echo, reverb, "
    "room echo, over-reverberated, hollow sound, distant, washed out, harsh, shrill, piercing, grating, tinny, "
    "thin sound, boomy, bass-heavy, flat EQ, over-compressed, abrupt cut, jarring transition, sudden silence, "
    "looping artifact, music, instrumental, sirens, alarms, crowd noise, unrelated sound effects, chaotic, "
    "disorganized, messy, cheap sound"
    ", emotionless, flat delivery, deadpan, lifeless, apathetic, robotic, mechanical, monotone, flat intonation, "
    "undynamic, boring, reading from a script, AI voice, synthetic, text-to-speech, TTS, insincere, fake emotion, "
    "exaggerated, overly dramatic, melodramatic, cheesy, cringey, hesitant, unconfident, tired, weak voice, "
    "stuttering, stammering, mumbling, slurred speech, mispronounced, bad articulation, lisp, vocal fry, creaky "
    "voice, mouth clicks, lip smacks, wet mouth sounds, heavy breathing, audible inhales, plosives, p-pops, "
    "coughing, clearing throat, sneezing, speaking too fast, rushed, speaking too slow, dragged out, unnatural "
    "pauses, awkward silence, choppy, disconnected, multiple speakers, two voices, background talking, out of tune, "
    "off-key, autotune artifacts")


@dataclass
class Magi2T2VConfig(PipelineConfig):
    """MAGI-2 Preview text-to-video (with generated audio)."""

    dit_config: DiTConfig = field(default_factory=Magi2PreviewConfig)
    vae_config: VAEConfig = field(default_factory=WanVAEConfig)
    text_encoder_configs: tuple[EncoderConfig, ...] = field(default_factory=lambda: (Qwen3_5TextConfig(), ))
    text_encoder_precisions: tuple[str, ...] = field(default_factory=lambda: ("bf16", ))
    dit_precision: str = "bf16"
    vae_precision: str = "fp32"
    # The scheduler's config (shift 7.0) decides; see scheduler/scheduler_config.json.
    flow_shift: float | None = None

    # Guidance: the request's guidance_scale is the video scale (5.0); audio
    # tokens use their own scale.
    audio_guidance_scale: float = 7.0
    negative_prompt: str = MAGI2_NEGATIVE_PROMPT

    # Prompt encoding: raw prompt (JSON prompts are first rendered to compact
    # markdown), no chat template, hidden_states[-3] of Qwen3.5-27B.
    text_encoder_skip_layers: int = 2
    text_max_sequence_length: int = 7000

    # Latent geometry. The preview latent covers 10 s at 25 fps with temporal
    # stride 8 (32 latents); decoded with the Wan2.2 VAE it is a 12.5 fps clip.
    audio_latent_fps: float = 25.0
    audio_latent_channels: int = 64
    audio_time_stretch: float = 441.0 / 512.0

    # 1080p refiner (configs/magi2_refiner.json; runs when the generator is
    # built with refine_enabled=True). The preview latent is upsampled to
    # twice the frame rate and this size, re-noised to step
    # ``refiner_noise_level`` of a zero-terminal-SNR DDPM schedule and refined
    # with flow UniPC at ``refiner_flow_shift``. ``refine_num_inference_steps``
    # / ``refine_guidance_scale`` on the generator override the step count and
    # the video CFG scale.
    refiner_height: int = 1088
    refiner_width: int = 1920
    refiner_num_inference_steps: int = 5
    refiner_guidance_scale: float = 2.0
    refiner_flow_shift: float = 5.0
    refiner_noise_level: int = 220
    # Keep the preview DiT's weights in host memory from the refiner through
    # the video decode (and the refiner's while the preview samples), like the
    # release's ROUNDTRIP offload. Both models plus the refiner's 1080p
    # activations do not fit in a 180 GB GPU at num_gpus=2, and the preview
    # plus the Turbo VAE decode do not fit in a 94 GB GPU at num_gpus=4.
    refiner_offload_preview: bool = True
    # Video decoder: "wan" (Wan2.2 VAE), "turbo" (the release's Turbo VAE
    # decoder, bf16) or "auto" (Turbo after the refiner, Wan otherwise).
    video_decoder: str = "auto"

    def __post_init__(self) -> None:
        if self.video_decoder not in ("auto", "wan", "turbo"):
            raise ValueError(f"video_decoder must be 'auto', 'wan' or 'turbo', got {self.video_decoder!r}")
        self.vae_config.load_encoder = False
        self.vae_config.load_decoder = True
        self.text_encoder_configs[0].arch_config.output_hidden_states = True
