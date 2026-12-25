# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F


def calculate_shift(
    image_seq_len: int,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
) -> float:
    slope = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    intercept = base_shift - slope * base_seq_len
    return image_seq_len * slope + intercept


def get_num_latent_chunks(num_frames: int, num_latent_frames_per_chunk: int, temporal_scale_factor: int) -> int:
    return max(1, math.ceil(num_frames / ((num_latent_frames_per_chunk - 1) * temporal_scale_factor + 1)))


def get_generated_pixel_frames(num_latent_frames: int, temporal_scale_factor: int) -> int:
    return (num_latent_frames - 1) // temporal_scale_factor * temporal_scale_factor + 1


def build_helios_frame_indices(
    history_sizes: Sequence[int],
    num_latent_frames_per_chunk: int,
    keep_first_frame: bool,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if len(history_sizes) != 3:
        raise ValueError(f"Helios requires three history sizes, got {list(history_sizes)}")
    if not keep_first_frame:
        raise ValueError("The initial FastVideo Helios T2V port requires keep_first_frame=True")
    n_long, n_mid, n_short = history_sizes
    first_idx, long_idx, mid_idx, one_idx, cur_idx = torch.arange(
        1 + n_long + n_mid + n_short + num_latent_frames_per_chunk,
        device=device,
    ).split((1, n_long, n_mid, n_short, num_latent_frames_per_chunk))
    return cur_idx.unsqueeze(0), torch.cat(
        (first_idx, one_idx)).unsqueeze(0), mid_idx.unsqueeze(0), long_idx.unsqueeze(0)


def downsample_to_pyramid_base(latents: torch.Tensor, num_stages: int) -> torch.Tensor:
    bsz, ch, frames, h, w = latents.shape
    flat = latents.permute(0, 2, 1, 3, 4).reshape(bsz * frames, ch, h, w)
    for _ in range(num_stages - 1):
        h, w = h // 2, w // 2
        flat = F.interpolate(flat, size=(h, w), mode="bilinear") * 2
    return flat.reshape(bsz, frames, ch, h, w).permute(0, 2, 1, 3, 4)


def _randn_tensor(
    shape: tuple[int, ...],
    generator: torch.Generator | list[torch.Generator],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if isinstance(generator, list):
        if len(generator) != shape[0]:
            raise ValueError(f"Expected one generator per batch item ({shape[0]}), got {len(generator)}")
        return torch.cat(
            [torch.randn((1, *shape[1:]), generator=g, device=g.device, dtype=dtype).to(device) for g in generator],
            dim=0)
    return torch.randn(shape, generator=generator, device=generator.device, dtype=dtype).to(device)


def sample_block_noise(
    scheduler,
    shape: tuple[int, int, int, int, int],
    patch_size: tuple[int, int, int],
    device: torch.device,
    generator: torch.Generator | list[torch.Generator],
) -> torch.Tensor:
    gen = generator[0] if isinstance(generator, list) else generator
    bsz, ch, frames, h, w = shape
    _, ph, pw = patch_size
    if h % ph or w % pw:
        raise ValueError(f"Noise shape {(h, w)} must be divisible by patch {(ph, pw)}")
    blk, gamma = ph * pw, scheduler.config.gamma
    cov = torch.eye(blk, device=device) * (1 + gamma) - torch.ones(blk, blk, device=device) * gamma
    cov += torch.eye(blk, device=device) * 1e-8
    chol = torch.linalg.cholesky(cov.float())
    gh, gw = h // ph, w // pw
    z = torch.randn(bsz * ch * frames * gh * gw, blk, generator=gen, device=gen.device).to(device)
    return (z @ chol.T).view(bsz, ch, frames, gh, gw, ph, pw).permute(0, 1, 2, 3, 5, 4, 6).reshape(shape)
