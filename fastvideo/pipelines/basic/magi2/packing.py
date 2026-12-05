# SPDX-License-Identifier: Apache-2.0
# Adapted from SandAI-org/MAGI-2-preview (Apache-2.0), revision 073c84f2,
# inference/pipeline/preview_data_proxy.py.
"""Token packing for the MAGI-2 Preview DiT.

Each sample becomes ``[video tokens | audio tokens | text tokens]``, followed
for image-to-video by ``[special token | image tokens]`` per reference image,
and the samples of one CFG step (cond, uncond) are concatenated into one
sequence.
Alongside the tokens the packer builds the RoPE coordinates, the modality of
every token and the per-token timestep sinusoids the DiT expects.

Video latents use patch size 1, so every latent voxel is one token. Text
tokens sit at negative time positions; audio tokens are spread over the
video's latent time axis through their reference size. Reference images sit
past the clip on the time axis (``T + 2 + k`` for image ``k``) with diffusion
time 0; their special token routes as text and their patches as video.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from fastvideo.models.dits.magi2.layers import Modality, get_coords, sinusoidal_embedding_1d


@dataclass
class Magi2RefImage:
    """A clean conditioning image: its VAE latent and its prompt special token."""

    latent: torch.Tensor  # [C, 1, H, W]
    special_token: torch.Tensor  # [C_text]


@dataclass
class Magi2Sample:
    """One sample of a packed step; tensors are unbatched."""

    video: torch.Tensor  # [C, T, H, W]
    audio: torch.Tensor  # [L_audio, C_audio]
    text: torch.Tensor  # [L_text, C_text]
    t: torch.Tensor | float  # diffusion time in [0, 1]
    ref_images: list[Magi2RefImage] = field(default_factory=list)


@dataclass
class Magi2Packed:
    tokens: torch.Tensor  # [L, C_max]
    coords: torch.Tensor  # [L, 9]
    modality: torch.Tensor  # [L] int32
    time_tokens: torch.Tensor  # [L, time_channel_dim]
    seqlens: list[int]
    video_shapes: list[tuple[int, int, int, int]]
    audio_lengths: list[int]
    audio_channels: list[int]


def _sample_coords(t: int, h: int, w: int, audio_len: int, text_len: int, device: torch.device,
                   dtype: torch.dtype) -> torch.Tensor:
    video = get_coords((t, h, w), (t, h, w), device=device, dtype=dtype)
    audio_ref_t = (audio_len - 1) // 8 + 1
    audio = get_coords((audio_len, 1, 1), (audio_ref_t, 1, 1), device=device, dtype=dtype)
    text = get_coords((text_len, 1, 1), (1, 1, 1), offset_thw=(-text_len, 0, 0), device=device, dtype=dtype)
    return torch.cat([video, audio, text], dim=0)


def _ref_image_coords(t_offset: int, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """The special token's row, then the image's ``(1, h, w)`` grid, at time ``t_offset``."""
    special = torch.tensor([[t_offset, -1, -1, 1, h, w, 1, h, w]], device=device, dtype=dtype)
    grid = get_coords((1, h, w), (1, h, w), offset_thw=(t_offset, 0, 0), device=device, dtype=dtype)
    return torch.cat([special, grid], dim=0)


def pack(samples: list[Magi2Sample], time_channel_dim: int = 64) -> Magi2Packed:
    device = samples[0].video.device
    dtype = samples[0].video.dtype
    feats: list[torch.Tensor] = []
    coords: list[torch.Tensor] = []
    modality: list[torch.Tensor] = []
    times: list[torch.Tensor] = []
    seqlens: list[int] = []
    video_shapes, audio_lengths, audio_channels = [], [], []
    for sample in samples:
        c, t, h, w = sample.video.shape
        video_tokens = sample.video.reshape(c, t * h * w).transpose(0, 1)
        n_video, n_audio, n_text = video_tokens.shape[0], sample.audio.shape[0], sample.text.shape[0]
        feats += [video_tokens, sample.audio, sample.text]
        coords.append(_sample_coords(t, h, w, n_audio, n_text, device, dtype))
        modality.append(
            torch.cat([
                torch.full((n_video, ), int(Modality.VIDEO), dtype=torch.int32, device=device),
                torch.full((n_audio, ), int(Modality.AUDIO), dtype=torch.int32, device=device),
                torch.full((n_text, ), int(Modality.TEXT), dtype=torch.int32, device=device),
            ]))
        t_value = torch.as_tensor(sample.t, device=device, dtype=dtype)
        times.append(
            torch.cat([
                t_value.expand(n_video + n_audio).to(torch.float32),
                torch.zeros(n_text, device=device),
            ]))
        n_ref = 0
        for k, ref in enumerate(sample.ref_images):
            c_ref, _, h_ref, w_ref = ref.latent.shape
            n_image = h_ref * w_ref
            feats += [ref.special_token.reshape(1, -1), ref.latent.reshape(c_ref, n_image).transpose(0, 1)]
            coords.append(_ref_image_coords(t + 2 + k, h_ref, w_ref, device, dtype))
            modality.append(
                torch.cat([
                    torch.full((1, ), int(Modality.TEXT), dtype=torch.int32, device=device),
                    torch.full((n_image, ), int(Modality.VIDEO), dtype=torch.int32, device=device),
                ]))
            times.append(torch.zeros(1 + n_image, device=device))
            n_ref += 1 + n_image
        seqlens.append(n_video + n_audio + n_text + n_ref)
        video_shapes.append((c, t, h, w))
        audio_lengths.append(n_audio)
        audio_channels.append(sample.audio.shape[-1])
    width = max(f.shape[-1] for f in feats)
    tokens = torch.cat([F.pad(f.to(device=device, dtype=dtype), (0, width - f.shape[-1])) for f in feats], dim=0)
    raw_t = torch.cat(times, dim=0)
    time_tokens = sinusoidal_embedding_1d(time_channel_dim, raw_t) if time_channel_dim > 0 else raw_t.new_zeros(
        raw_t.shape[0], 0)
    return Magi2Packed(tokens=tokens,
                       coords=torch.cat(coords, dim=0),
                       modality=torch.cat(modality, dim=0),
                       time_tokens=time_tokens,
                       seqlens=seqlens,
                       video_shapes=video_shapes,
                       audio_lengths=audio_lengths,
                       audio_channels=audio_channels)


def unpack(packed: Magi2Packed, output: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Split the DiT output back into per-sample video ``[C,T,H,W]`` and audio ``[L,C]``."""
    videos, audios = [], []
    start = 0
    for seqlen, (c, t, h, w), n_audio, c_audio in zip(packed.seqlens,
                                                      packed.video_shapes,
                                                      packed.audio_lengths,
                                                      packed.audio_channels,
                                                      strict=False):
        n_video = t * h * w
        rows = output[start:start + seqlen]
        videos.append(rows[:n_video, :c].transpose(0, 1).reshape(c, t, h, w))
        audios.append(rows[n_video:n_video + n_audio, :c_audio])
        start += seqlen
    return videos, audios
