# SPDX-License-Identifier: Apache-2.0
"""Stages of the Kandinsky S2V 1.0 speech-to-video pipeline.

Ported from the reference Diffusers modular pipeline
(``diffusers.modular_pipelines.kandinsky_s2v``, huggingface/diffusers#15164):

* the input stage loads the reference frame and the speech track and picks the
  resolution bucket from the frame;
* the conditioning stage plans the chunks the track needs and encodes the prompt
  and the speech with Qwen2.5-Omni (Thinker hidden states and audio-tower
  features) plus a CLIP pooled embedding; under sequence parallelism only rank 0
  holds the Thinker, encodes, and broadcasts the embeddings;
* the reference stage encodes the frame into a VAE latent;
* the denoising stage runs the chunk loop: each chunk is denoised from fresh
  noise, conditioned on the reference, its own slice of the speech and the
  FramePack memory of the chunks before it;
* the decoding stage decodes every chunk, joins them and trims the video to the
  track; under sequence parallelism the chunks are decoded on different ranks.

Every random draw (the VAE posterior, then each chunk's noise) comes from the
request's single CPU generator, in the reference's order.
"""
from __future__ import annotations

import math
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import PIL.Image
import torch
from diffusers.utils.torch_utils import randn_tensor
from tqdm.auto import tqdm

from fastvideo.distributed import get_local_torch_device
from fastvideo.distributed.parallel_state import (get_sp_group, get_sp_parallel_rank, get_sp_world_size,
                                                  model_parallel_is_initialized)
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.forward_context import set_forward_context
from fastvideo.logger import init_logger
from fastvideo.models.dits.kandinsky_s2v import audio_group_lengths
from fastvideo.models.loader.component_loader import TransformerLoader
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.base import PipelineStage
from fastvideo.pipelines.stages.decoding import DecodingStage
from fastvideo.pipelines.stages.input_validation import InputValidationStage
from fastvideo.pipelines.stages.text_encoding import TextEncodingStage
from fastvideo.pipelines.stages.validators import VerificationResult
from fastvideo.utils import PRECISION_TO_TYPE

logger = init_logger(__name__)

SYSTEM_PROMPT = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
                 "capable of perceiving auditory and visual inputs, as well as generating "
                 "text and speech.")
AUDIO_SAMPLE_RATE = 16000
AUDIO_TOKENS_PER_SECOND = 25
AUDIO_TOKEN_TOLERANCE = 0.95
_AUDIO_DOWNLOAD_TIMEOUT_S = 60
TEMPORAL_COMPRESSION_RATIO = 4
SPATIAL_COMPRESSION_RATIO = 8

# The reference S2V prompt. Text conditioning is not optional: an empty prompt
# yields zero text tokens and the cross-attention has nothing to attend to.
DEFAULT_PROMPT = (
    "The video presents a stable medium close-up of a subject facing the camera directly. The subject "
    "exhibits natural, lifelike body dynamics: the head and shoulders move fluidly with the rhythm of "
    "speech. The lighting is even, maintaining a balanced natural exposure to clearly define facial "
    "features without washout. Throughout the sequence, the subject engages in continuous speech marked by "
    "precise, high-fidelity articulation. The lips move in a rhythmic, natural pattern: alternating "
    "between brief firm closures and relaxed openings. During these openings, the tips of the upper teeth "
    "are momentarily and realistically visible, exhibiting natural enamel texture. The upper lip lifts "
    "subtly over the teeth during enunciation, while the jaw performs minimal vertical oscillations "
    "synchronized with the speech cadence. Facial micro-expressions are active yet restrained; eyebrows "
    "rise and lower slightly with minute asymmetry. The eyes maintain a steady, engaged gaze forward, "
    "punctuated by smooth, deliberate blinks. ")

# ``batch.extra`` keys shared between the stages.
EXTRA_WAVEFORM = "kandinsky_s2v_waveform"  # mono float32 at AUDIO_SAMPLE_RATE, for the encoder
EXTRA_AUDIO_EMBEDS = "kandinsky_s2v_audio_embeds"
EXTRA_POOLED = "kandinsky_s2v_pooled_prompt_embeds"
EXTRA_NUM_CHUNKS = "kandinsky_s2v_num_chunks"
EXTRA_TRACK_SECONDS = "kandinsky_s2v_track_seconds"
EXTRA_REFERENCE = "kandinsky_s2v_reference_latents"
EXTRA_LATENT_CHUNKS = "kandinsky_s2v_latent_chunks"


def align(size: int, multiple: int) -> int:
    return (size // multiple) * multiple


def select_resolution(image: PIL.Image.Image, resolutions: tuple[tuple[int, int], ...]) -> tuple[int, int]:
    """Pick the ``(height, width)`` bucket closest in aspect ratio to the image."""
    aspect = image.width / image.height
    return min(resolutions, key=lambda res: abs(aspect - res[1] / res[0]))


def pad_waveform_with_silence(waveform: np.ndarray, target_duration: float) -> np.ndarray:
    """Append silence so a waveform at AUDIO_SAMPLE_RATE covers ``target_duration``."""
    original = waveform.shape[0] / AUDIO_SAMPLE_RATE
    if target_duration <= original + 0.01:
        return waveform
    pad_samples = int((target_duration - original) * AUDIO_SAMPLE_RATE)
    return np.concatenate([waveform, np.zeros(pad_samples, dtype=waveform.dtype)])


def split_audio_embeds(audio_embeds: torch.Tensor, chunks: int) -> list[torch.Tensor]:
    """Split ``(S_audio, D)`` evenly over the chunks, dropping the ragged tail."""
    usable = (audio_embeds.shape[0] // chunks) * chunks
    if usable == 0:
        raise ValueError(f"{audio_embeds.shape[0]} audio tokens cannot be split into {chunks} chunks")
    return list(audio_embeds[:usable].view(chunks, -1, audio_embeds.shape[1]).unbind(0))


def audio_rope_pos(num_audio_tokens: int, duration: int, device: torch.device) -> torch.Tensor:
    """Audio token -> index of the latent frame it belongs to."""
    lengths = torch.tensor(audio_group_lengths(num_audio_tokens, duration), device=device)
    return torch.arange(duration, device=device).repeat_interleave(lengths).to(torch.int32)


def memory_coefs(arch) -> tuple[tuple[int, int, int], ...]:
    return (tuple(arch.patch_proj1x_coef), tuple(arch.patch_proj2x_coef), tuple(arch.patch_proj4x_coef))


def init_memory(arch, height: int, width: int, device: torch.device) -> list[torch.Tensor]:
    """Zero FramePack memory for the first chunk, in ``[1x, 2x, 4x]`` order; fp32 like the latents."""
    patch_size = arch.patch_size
    buffers = []
    for bucket, coef in zip(arch.frame_buckets, memory_coefs(arch), strict=True):
        h_mult, w_mult = patch_size[1] * coef[1], patch_size[2] * coef[2]
        buffers.append(
            torch.zeros(bucket,
                        align(height, h_mult),
                        align(width, w_mult),
                        arch.in_visual_dim,
                        dtype=torch.float32,
                        device=device))
    return buffers


def roll_memory(arch, latents: torch.Tensor) -> list[torch.Tensor]:
    """The tail of this chunk becomes the next chunk's memory, in ``[1x, 2x, 4x]`` order."""
    patch_size = arch.patch_size
    needed = sum(arch.frame_buckets)
    if latents.shape[0] < needed:
        raise ValueError(f"latents have {latents.shape[0]} frames but the FramePack memory window "
                         f"sum(frame_buckets)={needed} requires at least that many")
    offsets = [0]
    for bucket in arch.frame_buckets:
        offsets.append(offsets[-1] + bucket)
    height, width = latents.shape[1], latents.shape[2]
    buffers = []
    for i, coef in enumerate(memory_coefs(arch)):
        window = latents[latents.shape[0] - offsets[i + 1]:latents.shape[0] - offsets[i]]
        h_mult, w_mult = patch_size[1] * coef[1], patch_size[2] * coef[2]
        buffers.append(window[:, :align(height, h_mult), :align(width, w_mult), :].clone())
    return buffers


def memory_rope_pos(arch, memory: list[torch.Tensor], device: torch.device) -> list[list[torch.Tensor]]:
    """RoPE positions for ``[1x, 2x, 4x]`` memory, which sits at negative temporal indices."""
    patch_size = arch.patch_size
    bounds = [0]
    for bucket in arch.frame_buckets:
        bounds.append(bounds[-1] + bucket)
    out = []
    for i, (buffer, coef) in enumerate(zip(memory, memory_coefs(arch), strict=True)):
        height = buffer.shape[1] // patch_size[1]
        width = buffer.shape[2] // patch_size[2]
        out.append([
            torch.arange(-bounds[i + 1], -bounds[i], coef[0], device=device),
            torch.arange(0, height, coef[1], device=device),
            torch.arange(0, width, coef[2], device=device),
        ])
    return out


def single_generator(batch: ForwardBatch) -> torch.Generator | None:
    generator = batch.generator
    if isinstance(generator, list):
        if len(generator) != 1:
            raise ValueError("Kandinsky S2V generates one video per call; got several generators")
        return generator[0]
    return generator


def sp_world_size() -> int:
    return get_sp_world_size() if model_parallel_is_initialized() else 1


def sp_rank() -> int:
    return get_sp_parallel_rank() if model_parallel_is_initialized() else 0


def chunk_seconds(num_latent_frames: int, fps: int) -> float:
    return ((num_latent_frames - 1) * TEMPORAL_COMPRESSION_RATIO + 1) / fps


class KandinskyS2VInputStage(InputValidationStage):
    """Loads the speech track, picks the resolution bucket from the reference frame, then validates."""

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        config = fastvideo_args.pipeline_config
        if batch.image_path is None and batch.pil_image is None:
            raise ValueError("Kandinsky S2V needs a reference frame: pass `image_path`")
        if not batch.audio_path:
            raise ValueError("Kandinsky S2V needs a speech track: pass `audio_path`")
        if not math.isfinite(batch.guidance_scale) or abs(batch.guidance_scale - 1.0) > 1e-6:
            raise ValueError(f"The pi-Flow distilled Kandinsky S2V checkpoints run without classifier-free guidance "
                             f"(it is distilled into the student); guidance_scale must be 1.0, got "
                             f"{batch.guidance_scale}")
        if not isinstance(batch.prompt, str):
            raise ValueError("`prompt` must be a string; batching is not supported")
        # Checked here because an empty prompt fails as a reshape error deep inside the transformer.
        if not batch.prompt.strip():
            raise ValueError("`prompt` must not be empty; the preset's default prompt is the reference one")
        if batch.num_videos_per_prompt != 1:
            raise ValueError("Kandinsky S2V generates one video per call")
        if batch.fps != 25:
            logger.warning("Kandinsky S2V was trained at 25 fps; generating at %s fps changes the chunk length",
                           batch.fps)

        if batch.pil_image is None:
            from diffusers.utils import load_image
            batch.pil_image = load_image(batch.image_path)
        image = batch.pil_image.convert("RGB")
        batch.pil_image = image
        batch.height, batch.width = select_resolution(image, tuple(config.allowed_resolutions))
        logger.info("Kandinsky S2V: %dx%d (height x width) from a %dx%d reference frame", batch.height, batch.width,
                    image.height, image.width)
        # InputValidationStage would reload the image from image_path; it is loaded already.
        image_path, batch.image_path = batch.image_path, None
        try:
            batch = super().forward(batch, fastvideo_args)
        finally:
            batch.image_path = image_path

        waveform, native, native_rate = self._load_audio(batch.audio_path)
        if waveform.shape[0] == 0:
            raise ValueError(f"the speech track {batch.audio_path} is empty")
        batch.extra[EXTRA_WAVEFORM] = waveform
        batch.extra["audio"] = native
        batch.extra["audio_sample_rate"] = native_rate
        return batch

    @staticmethod
    def _load_audio(audio_path: str) -> tuple[np.ndarray, np.ndarray, int]:
        """(mono float32 waveform at 16 kHz for the encoder, native track, native sample rate)."""
        try:
            import librosa
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError("Kandinsky S2V needs librosa to decode audio; install it with "
                              "`uv pip install librosa`.") from exc
        # librosa reads local files only; image_path already accepts URLs, so audio does too.
        local_path, cleanup = audio_path, False
        if urlparse(audio_path).scheme in ("http", "https"):
            suffix = Path(urlparse(audio_path).path).suffix or ".wav"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                local_path, cleanup = tmp.name, True
        try:
            if cleanup:
                with urllib.request.urlopen(audio_path, timeout=_AUDIO_DOWNLOAD_TIMEOUT_S) as response, \
                        open(local_path, "wb") as out:
                    shutil.copyfileobj(response, out)
            waveform, _ = librosa.load(local_path, sr=AUDIO_SAMPLE_RATE)
            native, native_rate = librosa.load(local_path, sr=None, mono=False)
        finally:
            if cleanup:
                os.unlink(local_path)
        return waveform.astype(np.float32), native, int(native_rate)


class KandinskyS2VConditioningStage(PipelineStage):
    """Plans the chunks the track needs, then encodes the prompt and the speech.

    Qwen2.5-Omni Thinker hidden states of the prompt and its audio-tower features
    of the speech come from one forward; CLIP supplies the pooled prompt embedding.

    Under sequence parallelism every rank needs the same embeddings, so rank 0
    encodes and broadcasts them; the other ranks do not load the 7B Thinker at all
    (see ``KandinskyS2VDistilledPipeline.required_config_modules``).
    """

    def __init__(self, text_encoder, tokenizer, clip_stage: TextEncodingStage) -> None:
        super().__init__()
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.clip_stage = clip_stage

    @torch.no_grad()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        config = fastvideo_args.pipeline_config
        waveform = batch.extra[EXTRA_WAVEFORM]
        seconds_per_chunk = chunk_seconds(config.num_latent_frames, int(batch.fps))
        track_seconds = waveform.shape[0] / AUDIO_SAMPLE_RATE
        num_chunks = max(1, math.ceil(track_seconds / seconds_per_chunk))
        target_seconds = num_chunks * seconds_per_chunk

        # The speech encoder truncates its input; chunks past its limit would split too few speech tokens and drift
        # out of sync. Refused here, before any encoding is spent on it.
        extractor = self.tokenizer.feature_extractor
        max_seconds = extractor.n_samples / extractor.sampling_rate
        if target_seconds > max_seconds + 0.01:
            raise ValueError(f"{num_chunks} chunks need {target_seconds:g} s of speech, but the speech encoder "
                             f"truncates at {max_seconds:g} s; trim the track")

        payload: dict[str, Any] | None = None
        if sp_rank() == 0:
            try:
                payload = self._encode(batch, fastvideo_args, waveform, target_seconds)
            except Exception as exc:
                # The other ranks wait for the embeddings: tell them before raising, or they hang.
                if sp_world_size() > 1:
                    get_sp_group().broadcast_tensor_dict({"error": f"{type(exc).__name__}: {exc}"}, src=0)
                raise
        if sp_world_size() > 1:
            payload = get_sp_group().broadcast_tensor_dict(payload, src=0)
        assert payload is not None
        if "error" in payload:
            raise RuntimeError(f"Kandinsky S2V: sequence-parallel rank 0 failed to encode: {payload['error']}")
        prompt_embeds, pooled, audio_embeds = payload["prompt_embeds"], payload["pooled"], payload["audio_embeds"]

        batch.prompt_embeds = [prompt_embeds]
        batch.extra[EXTRA_POOLED] = pooled
        batch.extra[EXTRA_AUDIO_EMBEDS] = audio_embeds
        batch.extra[EXTRA_NUM_CHUNKS] = num_chunks
        batch.extra[EXTRA_TRACK_SECONDS] = track_seconds
        logger.info("Kandinsky S2V: %.2f s of speech -> %d chunk(s), %d prompt and %d speech tokens", track_seconds,
                    num_chunks, prompt_embeds.shape[0], audio_embeds.shape[0])
        return batch

    def _encode(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs, waveform: np.ndarray,
                target_seconds: float) -> dict[str, Any]:
        device = get_local_torch_device()
        text_encoder = self.text_encoder
        home = next(text_encoder.parameters()).device
        if home != device:
            text_encoder.to(device)
        try:
            prompt_embeds, audio_embeds = self._encode_qwen_omni(batch.prompt,
                                                                 pad_waveform_with_silence(waveform, target_seconds),
                                                                 target_seconds, device)
        finally:
            if home != device:
                text_encoder.to(home)

        # The feature extractor truncates beyond its own chunk_length, and a short tensor would just be split
        # thinner, desyncing the speech silently. Checked rather than trusted.
        expected_tokens = round(target_seconds * AUDIO_TOKENS_PER_SECOND)
        if audio_embeds.shape[0] < expected_tokens * AUDIO_TOKEN_TOLERANCE:
            raise ValueError(f"the speech encoder returned {audio_embeds.shape[0]} tokens for "
                             f"{target_seconds:.1f} s, expected about {expected_tokens}")

        pooled = self.clip_stage.encode_text(batch.prompt, fastvideo_args, encoder_index=[1], return_type="list")[0]
        # On the device, contiguous: broadcast over the sequence-parallel device group.
        return {
            "prompt_embeds": prompt_embeds.to(device).contiguous(),
            "pooled": pooled.to(device).contiguous(),
            "audio_embeds": audio_embeds.to(device).contiguous(),
        }

    def _encode_qwen_omni(self, prompt: str, audio: np.ndarray, audio_end: float,
                          device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        tokenizer, text_encoder = self.tokenizer, self.text_encoder
        conversation = [
            {
                "role": "system",
                "content": [{
                    "type": "text",
                    "text": SYSTEM_PROMPT
                }]
            },
            {
                "role":
                "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    },
                    {
                        "type": "audio",
                        "audio": audio,
                        "audio_start": 0.0,
                        "audio_end": audio_end
                    },
                ],
            },
        ]
        chat_text = tokenizer.apply_chat_template([conversation], add_generation_prompt=False, tokenize=False)
        inputs = tokenizer(
            text=chat_text,
            # Cut to the seconds the chunks cover.
            audio=[audio[:int(AUDIO_SAMPLE_RATE * audio_end)]],
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False,
        )
        inputs = inputs.to(device).to(text_encoder.dtype)

        output = text_encoder(**inputs, output_hidden_states=True, return_dict=True)
        prompt_embeds = self._slice_user_text(output.hidden_states[-1], inputs)
        audio_embeds = text_encoder.get_audio_features(inputs["input_features"],
                                                       inputs["feature_attention_mask"]).last_hidden_state
        return prompt_embeds, audio_embeds

    def _slice_user_text(self, hidden_states: torch.Tensor, inputs: Any) -> torch.Tensor:
        """Keep only the hidden states of the user's own text span."""
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask", torch.ones_like(input_ids))
        seq_len = input_ids.shape[1]
        device = input_ids.device

        im_start_id = self.tokenizer.tokenizer.convert_tokens_to_ids("<|im_start|>")
        audio_start_token_id = self.text_encoder.config.audio_start_token_id
        user_role_len = len(self.tokenizer.tokenizer("user\n", add_special_tokens=False).input_ids)

        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        last_im_start = torch.where(input_ids == im_start_id, positions, -1).max(dim=1).values
        start = (last_im_start + 1 + user_role_len).unsqueeze(1)
        end = torch.where(input_ids == audio_start_token_id, positions, seq_len - 2).min(dim=1).values.unsqueeze(1)
        mask = (positions >= start) & (positions < end) & (attention_mask == 1)
        return hidden_states[mask]


class KandinskyS2VReferenceStage(PipelineStage):
    """Encodes the reference frame, resized and center-cropped to the bucket, into a scaled latent."""

    def __init__(self, vae) -> None:
        super().__init__()
        self.vae = vae

    @staticmethod
    def preprocess(image: PIL.Image.Image, height: int, width: int) -> torch.Tensor:
        """``(1, 3, H, W)`` in ``[-1, 1]``, resized to cover the bucket and center-cropped.

        With the rounding the model was trained with; the Diffusers processor's own
        ``resize_mode="crop"`` rounds differently and shifts some aspect ratios by a pixel.
        """
        scale = max(width / image.width, height / image.height)
        resized = image.resize((round(image.width * scale), round(image.height * scale)),
                               resample=PIL.Image.Resampling.BILINEAR)
        left, top = round((resized.width - width) / 2), round((resized.height - height) / 2)
        cropped = resized.crop((left, top, left + width, top + height))
        array = np.asarray(cropped, dtype=np.float32) / 255.0
        return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0

    @torch.no_grad()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        device = get_local_torch_device()
        vae = self.vae.to(device)
        vae_dtype = PRECISION_TO_TYPE[fastvideo_args.pipeline_config.vae_precision]
        image = self.preprocess(batch.pil_image, int(batch.height), int(batch.width))
        image = image.to(device=device, dtype=vae_dtype).unsqueeze(2)  # (1, 3, 1, H, W)
        # The posterior is sampled, so it takes the request's generator like every other draw.
        latent = vae.encode(image).sample(single_generator(batch))
        latent = (latent * vae.scaling_factor).permute(0, 2, 3, 4, 1).squeeze(1)  # (1, H/8, W/8, C)
        batch.extra[EXTRA_REFERENCE] = latent
        if fastvideo_args.vae_cpu_offload:
            vae.to("cpu")
        return batch


class KandinskyS2VDenoisingStage(PipelineStage):
    """The chunk loop: one pi-Flow sampling per chunk, FramePack memory rolled from one chunk to the next."""

    def __init__(self, transformer, scheduler) -> None:
        super().__init__()
        self.transformer = transformer
        self.scheduler = scheduler

    @torch.no_grad()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        if not fastvideo_args.model_loaded["transformer"]:
            self.transformer = TransformerLoader().load(fastvideo_args.model_paths["transformer"], fastvideo_args)
            fastvideo_args.model_loaded["transformer"] = True
        config = fastvideo_args.pipeline_config
        arch = self.transformer.config.arch_config
        patch_size = arch.patch_size
        num_latent_frames = config.num_latent_frames
        if num_latent_frames < sum(arch.frame_buckets):
            raise ValueError(f"num_latent_frames must be >= {sum(arch.frame_buckets)}, the FramePack memory window "
                             f"sum(frame_buckets), got {num_latent_frames}")

        device = get_local_torch_device()
        dtype = PRECISION_TO_TYPE[config.dit_precision]
        generator = single_generator(batch)
        scale_factor = tuple(config.scale_factor)

        reference = batch.extra[EXTRA_REFERENCE].to(device)
        reference = reference[:, :align(reference.shape[1], patch_size[1]), :align(reference.shape[2], patch_size[2])]
        latent_height, latent_width = reference.shape[1], reference.shape[2]
        reference_hidden_states = reference.to(dtype).unsqueeze(0)
        prompt_embeds = batch.prompt_embeds[0].to(device=device, dtype=dtype).unsqueeze(0)
        pooled = batch.extra[EXTRA_POOLED].to(device=device, dtype=dtype)
        text_rope_pos = torch.arange(prompt_embeds.shape[1], device=device)
        num_chunks = batch.extra[EXTRA_NUM_CHUNKS]
        audio_chunks = split_audio_embeds(batch.extra[EXTRA_AUDIO_EMBEDS].to(device=device, dtype=dtype), num_chunks)

        visual_rope_pos = [
            torch.arange(num_latent_frames, device=device),
            torch.arange(latent_height // patch_size[1], device=device),
            torch.arange(latent_width // patch_size[2], device=device),
        ]
        reference_rope_pos = [
            torch.tensor([arch.index_rope_ref_image], device=device),
            torch.arange(latent_height // patch_size[1], device=device),
            torch.arange(latent_width // patch_size[2], device=device),
        ]
        # Latents and memory stay fp32; only the forward runs in the transformer's dtype.
        memory = init_memory(arch, latent_height, latent_width, device)
        noise_shape = (num_latent_frames, latent_height, latent_width, arch.in_visual_dim)

        latent_chunks: list[torch.Tensor] = []
        for k in range(num_chunks):
            latents = randn_tensor(noise_shape, generator=generator, device=device, dtype=torch.float32)
            chunk_audio = audio_chunks[k].unsqueeze(0)
            shared_kwargs = {
                "reference_hidden_states": reference_hidden_states,
                "memory_hidden_states": tuple(m.unsqueeze(0).to(dtype) for m in reversed(memory)),
                "visual_rope_pos": visual_rope_pos,
                "reference_rope_pos": reference_rope_pos,
                "memory_rope_pos": tuple(reversed(memory_rope_pos(arch, memory, device))),
                "audio_rope_pos": audio_rope_pos(chunk_audio.shape[1], num_latent_frames, device),
                "scale_factor": scale_factor,
            }
            self.scheduler.set_timesteps(batch.num_inference_steps, device=device)
            timesteps = self.scheduler.timesteps
            for i, t in enumerate(tqdm(timesteps, desc=f"chunk {k + 1}/{num_chunks}", leave=False)):
                # No autocast: the model keeps its time embedding, modulation and norms in fp32 itself.
                with set_forward_context(current_timestep=i, attn_metadata=None, forward_batch=batch):
                    noise_pred = self.transformer(
                        hidden_states=latents.unsqueeze(0).to(dtype),
                        encoder_hidden_states=prompt_embeds,
                        timestep=t.expand(1).to(latents.dtype),
                        audio_hidden_states=chunk_audio,
                        pooled_projections=pooled,
                        text_rope_pos=text_rope_pos,
                        **shared_kwargs,
                    )
                latents = self.scheduler.step(noise_pred.squeeze(0).float(), t, latents, return_dict=False)[0]
            latent_chunks.append(latents)
            if k + 1 < num_chunks:
                memory = roll_memory(arch, latents)

        batch.extra[EXTRA_LATENT_CHUNKS] = latent_chunks
        return batch


class KandinskyS2VDecodingStage(DecodingStage):
    """Decodes each chunk, joins the chunks and trims the video to the speech track."""

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        # The latents are per chunk, in batch.extra, not in batch.latents.
        result = VerificationResult()
        result.add_check("latent_chunks", batch.extra.get(EXTRA_LATENT_CHUNKS), lambda v: isinstance(v, list) and v)
        return result

    @torch.no_grad()
    def decode(self, latents: torch.Tensor, fastvideo_args: FastVideoArgs) -> torch.Tensor:
        """As ``DecodingStage.decode``, but mapped to ``[0, 1]`` in fp32, as the reference does.

        The decode itself runs under the VAE's autocast; taking ``x / 2 + 0.5`` of its bf16
        output instead would round every pixel to bf16 near 0.5 (steps of 2**-9).
        """
        config = fastvideo_args.pipeline_config
        device = get_local_torch_device()
        vae = self.vae.to(device)  # in place: Module.to returns the module itself
        vae_dtype = PRECISION_TO_TYPE[config.vae_decode_precision or config.vae_precision]
        autocast = vae_dtype != torch.float32 and not fastvideo_args.disable_autocast
        if config.vae_tiling:
            vae.enable_tiling()
        latents = latents.to(device) / vae.scaling_factor
        with torch.autocast(device_type="cuda", dtype=vae_dtype, enabled=autocast):
            image = vae.decode(latents if autocast else latents.to(vae_dtype))
        return (image.float() / 2 + 0.5).clamp(0, 1)

    @torch.no_grad()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        latent_chunks = batch.extra.pop(EXTRA_LATENT_CHUNKS)
        if fastvideo_args.output_type == "latent":
            # (T, H, W, C) per chunk -> (1, C, T_total, H, W)
            batch.output = torch.cat([c.permute(3, 0, 1, 2) for c in latent_chunks], dim=1).unsqueeze(0)
            return batch
        # Chunks are independent once denoised: under sequence parallelism rank r decodes
        # chunks r, r + N, ..., all at once, then each chunk is broadcast from its owner.
        size, rank = sp_world_size(), sp_rank()
        own = {
            k: self.decode(latents.permute(3, 0, 1, 2).unsqueeze(0), fastvideo_args).cpu()
            for k, latents in enumerate(latent_chunks) if k % size == rank
        }
        decoded = []
        if size == 1:
            decoded = [own[k] for k in range(len(latent_chunks))]
        else:
            device = get_local_torch_device()
            vae_arch = fastvideo_args.pipeline_config.vae_config.arch_config
            for k, latents in enumerate(latent_chunks):
                num_latent_frames, height, width, _ = latents.shape
                shape = (1, 3, (num_latent_frames - 1) * vae_arch.temporal_compression_ratio + 1,
                         height * vae_arch.spatial_compression_ratio, width * vae_arch.spatial_compression_ratio)
                owner = k % size
                chunk = own[k].to(device) if owner == rank else torch.empty(shape, dtype=torch.float32, device=device)
                decoded.append(get_sp_group().broadcast(chunk, src=owner).cpu())
        frames = torch.cat(decoded, dim=2)  # (1, 3, T, H, W) in [0, 1]
        num_frames = min(frames.shape[2], int(batch.extra[EXTRA_TRACK_SECONDS] * batch.fps))
        batch.output = frames[:, :, :num_frames]
        batch.num_frames = num_frames
        if fastvideo_args.vae_cpu_offload:
            self.vae.to("cpu")
        return batch
