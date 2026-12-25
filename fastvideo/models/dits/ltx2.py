# SPDX-License-Identifier: Apache-2.0
"""
LTX-2 transformer implementation
"""

from dataclasses import dataclass, replace
from enum import Enum
import functools
import math
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from fastvideo.attention.backends.sdpa import SDPAMetadata
from fastvideo.attention.layer import DistributedAttention, LocalAttention
from fastvideo.attention.selector import effective_attention_backend
from fastvideo.configs.models.dits import LTX2VideoConfig
from fastvideo.distributed.communication_op import (
    sequence_model_parallel_all_gather,
    sequence_model_parallel_all_gather_with_unpad,
    sequence_model_parallel_all_to_all_4D,
    sequence_model_parallel_shard,
)
from fastvideo.distributed.parallel_state import get_sp_parallel_rank, get_sp_world_size
from fastvideo.forward_context import get_forward_context, set_forward_context
from fastvideo.layers.linear import ReplicatedLinear
from fastvideo.layers.quantization.base_config import QuantizationConfig
from fastvideo.logger import init_logger
from fastvideo.models.dits.base import BaseDiT
from fastvideo.platforms import AttentionBackendEnum

logger = init_logger(__name__)

# QuACK provides a fast NVFP4 RMSNorm used only for the LTX-2.3 refine stage.
# Import defensively: upstream installs without QuACK must still work, simply
# falling back to ``torch.nn.functional.rms_norm`` (the non-refine path).
try:
    from quack import rmsnorm as _quack_rmsnorm
except Exception:  # pragma: no cover - optional dependency
    _quack_rmsnorm = None


def _is_ltx2_refine_stage() -> bool:
    """Return True when running LTX-2 stage-2 refinement denoising.

    Only the refine stage uses the QuACK fast path; everything else (and any
    install lacking QuACK) uses the standard Torch RMSNorm, which reproduces
    LTX-2.0 numerics exactly.
    """
    if _quack_rmsnorm is None:
        return False
    try:
        forward_batch = get_forward_context().forward_batch
    except AssertionError:
        return False
    return forward_batch is not None and forward_batch.extra.get("ltx2_fp4_stage_profile") == "refine"


def _functional_rms_norm(x: torch.Tensor, eps: float, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Out-of-place RMSNorm equivalent to ``torch.nn.functional.rms_norm``.

    ``F.rms_norm`` / ``nn.RMSNorm`` decompose under AOTAutograd into an
    in-place ``variance.add_(eps)`` (an ``aten.copy_`` into the computed
    ``mean``). AOTAutograd's ``assert_functional_graph`` requires every
    ``copy_`` destination to be a graph input, so this trips when the DiT is
    compiled through the ``torch.compile(backend="torch_tensorrt")`` path
    (Dynamo -> AOTAutograd functionalization -> torch-tensorrt), breaking
    TensorRT + sequence-parallel (Ulysses) export. Computing ``variance + eps``
    out-of-place keeps the graph functional. Numerically matches
    ``F.rms_norm`` (fp32 accumulation, dtype restored to the input)."""
    input_dtype = x.dtype
    hidden = x.to(torch.float32)
    variance = hidden.pow(2).mean(-1, keepdim=True)
    out = (hidden * torch.rsqrt(variance + eps)).to(input_dtype)
    if weight is not None:
        # A weight dtype differing from x (e.g. fp32 params under autocast)
        # would promote the output; keep the input-dtype guarantee.
        out = out * weight
    return out.to(input_dtype)


def _rms_norm_dispatch(x: torch.Tensor, eps: float, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Use QuACK RMSNorm only for LTX-2 refine stage, else Torch RMSNorm."""
    if _is_ltx2_refine_stage():
        return _quack_rmsnorm(x, weight=weight, eps=eps)
    # Official LTX-2 runs the DiT natively in bf16 with no autocast, so its
    # rms_norm outputs stay bf16 on every torch version. torch 2.12 added
    # rms_norm to autocast's float32 cast policy (aten/src/ATen/autocast_mode.h),
    # which under our autocast(bfloat16) forward returns float32 instead. Restore
    # the input dtype to match the official numerics (and torch <= 2.11 behavior),
    # so autocast-blind consumers downstream (e.g. the flash-attention custom op)
    # don't receive upcast q/k.
    return _functional_rms_norm(x, eps, weight)


class StageAwareRMSNorm(nn.RMSNorm):
    """Use torch.nn.RMSNorm for base stage and QuACK for refine stage.

    When QuACK is unavailable or outside the refine stage this behaves
    identically to ``torch.nn.RMSNorm`` (LTX-2.0 q_norm/k_norm behavior).
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__(hidden_size, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms_norm_dispatch(x, self.eps, self.weight)


def _supports_prequantized_input(linear: ReplicatedLinear) -> bool:
    """Whether ``linear``'s quant method is willing to accept a
    pre-quantized ``(x_fp4, x_scale, x_global_sf)`` input tuple.

    Used by the LTX-2 attention forward path so that a single input
    tensor can be quantized once and reused across q/k/v projections
    when they share the same source (self-attention).
    """
    quant_method = getattr(linear, "quant_method", None)
    if not callable(getattr(quant_method, "quantize_input", None)):
        return False
    wants_prequant = getattr(quant_method, "wants_prequantized_input", None)
    if callable(wants_prequant):
        try:
            return bool(wants_prequant())
        except Exception:
            return False
    return True


def _linear_project_with_optional_prequant(
    linear: ReplicatedLinear,
    x: torch.Tensor,
    pre_quantized: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
) -> torch.Tensor:
    """Project ``x`` through ``linear``, optionally bypassing the
    in-method quantize step when ``pre_quantized`` is supplied.

    When the linear's quant method does not support pre-quantized
    inputs (e.g. ``UnquantizedLinearMethod``), falls back to the
    standard ``linear(x)`` call and discards the bias-pass-through
    tuple element.
    """
    if pre_quantized is None or not _supports_prequantized_input(linear):
        return linear(x)[0]
    bias = linear.bias if not linear.skip_bias_add else None
    return linear.quant_method.apply(linear, x, bias=bias, pre_quantized=pre_quantized)  # type: ignore[union-attr]


def get_timestep_embedding(
    timesteps: torch.Tensor,
    embedding_dim: int,
    flip_sin_to_cos: bool = False,
    downscale_freq_shift: float = 1,
    scale: float = 1,
    max_period: int = 10000,
) -> torch.Tensor:
    """Sinusoidal timestep embedding used by LTX-2 AdaLN."""
    if len(timesteps.shape) != 1:
        raise ValueError("Timesteps should be a 1d-array")

    half_dim = embedding_dim // 2
    exponent = -math.log(max_period) * torch.arange(start=0, end=half_dim, dtype=torch.float32, device=timesteps.device)
    exponent = exponent / (half_dim - downscale_freq_shift)

    emb = scale * (timesteps[:, None].float() * torch.exp(exponent)[None, :])
    sin, cos = torch.sin(emb), torch.cos(emb)
    emb = torch.cat([cos, sin] if flip_sin_to_cos else [sin, cos], dim=-1)

    if embedding_dim % 2 == 1:
        emb = F.pad(emb, (0, 1, 0, 0))
    return emb


class TimestepEmbedding(torch.nn.Module):
    """Two-layer MLP to project timestep embeddings."""

    def __init__(
        self,
        in_channels: int,
        time_embed_dim: int,
        out_dim: int | None = None,
        post_act_fn: str | None = None,
        cond_proj_dim: int | None = None,
        sample_proj_bias: bool = True,
    ):
        super().__init__()
        self.linear_1 = torch.nn.Linear(in_channels, time_embed_dim, sample_proj_bias)
        self.cond_proj = torch.nn.Linear(cond_proj_dim, in_channels, bias=False) if cond_proj_dim is not None else None
        self.act = torch.nn.SiLU()
        self.linear_2 = torch.nn.Linear(time_embed_dim, out_dim if out_dim is not None else time_embed_dim,
                                        sample_proj_bias)
        self.post_act = None

    def forward(self, sample: torch.Tensor, condition: torch.Tensor | None = None) -> torch.Tensor:
        if condition is not None:
            sample = sample + self.cond_proj(condition)
        return self.linear_2(self.act(self.linear_1(sample)))


class Timesteps(torch.nn.Module):
    """Sinusoidal timestep embedding wrapper with scaling knobs."""

    def __init__(self, num_channels: int, flip_sin_to_cos: bool, downscale_freq_shift: float, scale: int = 1):
        super().__init__()
        self.num_channels = num_channels
        self.flip_sin_to_cos = flip_sin_to_cos
        self.downscale_freq_shift = downscale_freq_shift
        self.scale = scale

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        return get_timestep_embedding(
            timesteps,
            self.num_channels,
            flip_sin_to_cos=self.flip_sin_to_cos,
            downscale_freq_shift=self.downscale_freq_shift,
            scale=self.scale,
        )


class PixArtAlphaCombinedTimestepSizeEmbeddings(torch.nn.Module):
    """PixArt-Alpha timestep embedding used by LTX-2 AdaLN."""

    def __init__(self, embedding_dim: int, size_emb_dim: int):
        super().__init__()
        self.outdim = size_emb_dim
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)

    def forward(self, timestep: torch.Tensor, hidden_dtype: torch.dtype) -> torch.Tensor:
        return self.timestep_embedder(self.time_proj(timestep).to(dtype=hidden_dtype))


class AdaLayerNormSingle(torch.nn.Module):
    """AdaLN-single modulation that emits scale/shift/gates for LTX-2."""

    def __init__(self, embedding_dim: int, embedding_coefficient: int = 6):
        super().__init__()
        self.emb = PixArtAlphaCombinedTimestepSizeEmbeddings(embedding_dim, size_emb_dim=embedding_dim // 3)
        self.silu = torch.nn.SiLU()
        self.linear = torch.nn.Linear(embedding_dim, embedding_coefficient * embedding_dim, bias=True)

    def forward(self,
                timestep: torch.Tensor,
                hidden_dtype: torch.dtype | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        embedded_timestep = self.emb(timestep, hidden_dtype=hidden_dtype)
        return self.linear(self.silu(embedded_timestep)), embedded_timestep


# Number of AdaLN scale/shift/gate rows. LTX-2.0 emits 6 (shift/scale/gate for
# self-attn and FFN). LTX-2.3 with cross_attention_adaln emits 3 extra rows for
# the text cross-attention shift/scale/gate.
ADALN_NUM_BASE_PARAMS = 6
ADALN_NUM_CROSS_ATTN_PARAMS = 3


def adaln_embedding_coefficient(cross_attention_adaln: bool) -> int:
    return ADALN_NUM_BASE_PARAMS + (ADALN_NUM_CROSS_ATTN_PARAMS if cross_attention_adaln else 0)


class PixArtAlphaTextProjection(torch.nn.Module):
    """Caption projection MLP used by LTX-2."""

    def __init__(self, in_features: int, hidden_size: int, out_features: int | None = None, act_fn: str = "gelu_tanh"):
        super().__init__()
        if out_features is None:
            out_features = hidden_size
        self.linear_1 = torch.nn.Linear(in_features=in_features, out_features=hidden_size, bias=True)
        if act_fn == "gelu_tanh":
            self.act_1 = torch.nn.GELU(approximate="tanh")
        elif act_fn == "silu":
            self.act_1 = torch.nn.SiLU()
        else:
            raise ValueError(f"Unknown activation function: {act_fn}")
        self.linear_2 = torch.nn.Linear(in_features=hidden_size, out_features=out_features, bias=True)

    def forward(self, caption: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.act_1(self.linear_1(caption)))


class GELUApprox(nn.Module):
    """Linear + tanh-approximate GELU used by LTX-2 FFN."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.proj = ReplicatedLinear(in_features,
                                     out_features,
                                     bias=bias,
                                     quant_config=quant_config,
                                     prefix=f"{prefix}.fc_in")
        self.act = nn.GELU(approximate="tanh")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.proj(x)[0])


class FeedForward(nn.Module):
    """LTX-2 FFN: GELUApprox -> Identity -> Linear."""

    def __init__(
        self,
        dim: int,
        dim_out: int,
        mult: int = 4,
        bias: bool = True,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        inner_dim = int(dim * mult)
        project_in = GELUApprox(dim, inner_dim, bias=bias, quant_config=quant_config, prefix=f"{prefix}.ffn")
        project_out = ReplicatedLinear(inner_dim,
                                       dim_out,
                                       bias=bias,
                                       quant_config=quant_config,
                                       prefix=f"{prefix}.ffn.fc_out")
        self.net = nn.ModuleList([project_in, nn.Identity(), project_out])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net[2](self.net[1](self.net[0](x)))[0]


class VideoLatentShape(tuple):
    """Helper for (B, C, T, H, W) latent shapes."""

    @property
    def batch(self) -> int:
        return self[0]

    @property
    def channels(self) -> int:
        return self[1]

    @property
    def frames(self) -> int:
        return self[2]

    @property
    def height(self) -> int:
        return self[3]

    @property
    def width(self) -> int:
        return self[4]

    @staticmethod
    def from_torch_shape(shape: torch.Size) -> "VideoLatentShape":
        return VideoLatentShape(shape)

    def to_torch_shape(self) -> torch.Size:
        return torch.Size(self)


class AudioLatentShape(tuple):
    """Helper for (B, C, T, F) audio latent shapes."""

    @property
    def batch(self) -> int:
        return self[0]

    @property
    def channels(self) -> int:
        return self[1]

    @property
    def frames(self) -> int:
        return self[2]

    @property
    def mel_bins(self) -> int:
        return self[3]

    def to_torch_shape(self) -> torch.Size:
        return torch.Size(self)

    @staticmethod
    def from_torch_shape(shape: torch.Size) -> "AudioLatentShape":
        return AudioLatentShape(shape)

    @staticmethod
    def from_duration(
        batch: int,
        duration: float,
        channels: int,
        mel_bins: int,
        sample_rate: int,
        hop_length: int,
        audio_latent_downsample_factor: int,
    ) -> "AudioLatentShape":
        latents_per_second = float(sample_rate) / float(hop_length) / float(audio_latent_downsample_factor)
        return AudioLatentShape((batch, channels, round(duration * latents_per_second), mel_bins))


class VideoLatentPatchifier:
    """Patchify/unpatchify latent tokens for LTX-2."""

    def __init__(self, patch_size: int):
        self._patch_size = (1, patch_size, patch_size)

    @property
    def patch_size(self) -> tuple[int, int, int]:
        return self._patch_size

    def get_token_count(self, tgt_shape: VideoLatentShape) -> int:
        return math.prod(tgt_shape.to_torch_shape()[2:]) // math.prod(self._patch_size)

    def patchify(self, latents: torch.Tensor) -> torch.Tensor:
        p1, p2, p3 = self._patch_size
        return rearrange(latents, "b c (f p1) (h p2) (w p3) -> b (f h w) (c p1 p2 p3)", p1=p1, p2=p2, p3=p3)

    def unpatchify(self, latents: torch.Tensor, output_shape: VideoLatentShape) -> torch.Tensor:
        p1, p2, p3 = self._patch_size
        return rearrange(latents,
                         "b (f h w) (c p q) -> b c f (h p) (w q)",
                         f=output_shape.frames // p1,
                         h=output_shape.height // p2,
                         w=output_shape.width // p3,
                         p=p2,
                         q=p3)

    def get_patch_grid_bounds(self, output_shape: VideoLatentShape, device: torch.device | None = None) -> torch.Tensor:
        """Get patch grid bounds (start, end) for RoPE computation: [B, 3, T, 2]."""
        sizes = (output_shape.frames, output_shape.height, output_shape.width)
        axes = [
            torch.arange(start=0, end=size, step=step, device=device)
            for size, step in zip(sizes, self._patch_size, strict=True)
        ]
        patch_starts = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=0)
        patch_size_delta = torch.tensor(self._patch_size, device=patch_starts.device,
                                        dtype=patch_starts.dtype).view(3, 1, 1, 1)
        latent_coords = torch.stack((patch_starts, patch_starts + patch_size_delta), dim=-1)
        return repeat(latent_coords, "c f h w bounds -> b c (f h w) bounds", b=output_shape.batch, bounds=2)


class AudioLatentPatchifier:
    """Patchify/unpatchify audio latents and compute timing bounds."""

    def __init__(
        self,
        patch_size: int,
        sample_rate: int,
        hop_length: int,
        audio_latent_downsample_factor: int,
        is_causal: bool = True,
        shift: int = 0,
    ) -> None:
        self.hop_length = hop_length
        self.sample_rate = sample_rate
        self.audio_latent_downsample_factor = audio_latent_downsample_factor
        self.is_causal = is_causal
        self.shift = shift
        self._patch_size = (1, patch_size, patch_size)

    def get_token_count(self, tgt_shape: AudioLatentShape) -> int:
        return tgt_shape.frames

    def patchify(self, latents: torch.Tensor) -> torch.Tensor:
        return rearrange(latents, "b c t f -> b t (c f)")

    def unpatchify(self, latents: torch.Tensor, output_shape: AudioLatentShape) -> torch.Tensor:
        return rearrange(latents, "b t (c f) -> b c t f", c=output_shape.channels, f=output_shape.mel_bins)

    def get_patch_grid_bounds(self, output_shape: AudioLatentShape, device: torch.device | None = None) -> torch.Tensor:
        """Get patch grid bounds (start, end) in seconds for audio RoPE computation: [B, 1, T, 2]."""
        timings = [
            self._get_audio_latent_time_in_sec(first, output_shape.frames + first, torch.float32, device)
            for first in (self.shift, self.shift + 1)
        ]
        return torch.stack([t.unsqueeze(0).expand(output_shape.batch, -1).unsqueeze(1) for t in timings], dim=-1)

    def _get_audio_latent_time_in_sec(self, start_latent: int, end_latent: int, dtype: torch.dtype,
                                      device: torch.device | None) -> torch.Tensor:
        audio_latent_frame = torch.arange(start_latent, end_latent, dtype=dtype, device=device or torch.device("cpu"))
        audio_mel_frame = audio_latent_frame * self.audio_latent_downsample_factor
        if self.is_causal:
            causal_offset = 1
            audio_mel_frame = (audio_mel_frame + causal_offset - self.audio_latent_downsample_factor).clamp(min=0)
        return audio_mel_frame * self.hop_length / self.sample_rate


def _get_pixel_coords(
    latent_coords: torch.Tensor,
    scale_factors: tuple[int, int, int],
    fps: float | None,
    causal_fix: bool = True,
) -> torch.Tensor:
    broadcast_shape = [1] * latent_coords.ndim
    broadcast_shape[1] = -1
    scale_tensor = torch.tensor(scale_factors, device=latent_coords.device, dtype=torch.float32).view(*broadcast_shape)
    pixel_coords = latent_coords.to(torch.float32) * scale_tensor
    if causal_fix:
        pixel_coords[:, 0, ...] = (pixel_coords[:, 0, ...] + 1 - scale_factors[0]).clamp(min=0)
    if fps:
        pixel_coords[:, 0, ...] = pixel_coords[:, 0, ...] / fps
    return pixel_coords


def _to_denoised(
    sample: torch.Tensor,
    velocity: torch.Tensor,
    sigma: torch.Tensor,
    calc_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if isinstance(sigma, torch.Tensor):
        sigma = sigma.to(calc_dtype)
    while sigma.ndim < sample.ndim:
        sigma = sigma.unsqueeze(-1)
    return (sample.to(calc_dtype) - velocity.to(calc_dtype) * sigma).to(sample.dtype)


class LTXRopeType(Enum):
    """LTX-2 rotary variants (interleaved vs split)."""
    INTERLEAVED = "interleaved"
    SPLIT = "split"


DEFAULT_LTX2_SCALE_FACTORS = (8, 32, 32)
DEFAULT_LTX2_AUDIO_CHANNELS = 8
DEFAULT_LTX2_AUDIO_MEL_BINS = 16
DEFAULT_LTX2_AUDIO_SAMPLE_RATE = 16000
DEFAULT_LTX2_AUDIO_HOP_LENGTH = 160
DEFAULT_LTX2_AUDIO_DOWNSAMPLE = 4
# The vocoder upsamples from mel spectrograms (16kHz sample rate) to 24kHz audio
DEFAULT_LTX2_VOCODER_OUTPUT_SAMPLE_RATE = 24000


def apply_ltx_rotary_emb(
    input_tensor: torch.Tensor,
    freqs_cis: tuple[torch.Tensor, torch.Tensor],
    rope_type: LTXRopeType = LTXRopeType.INTERLEAVED,
) -> torch.Tensor:
    """Apply LTX-2 rotary embeddings to a tensor."""
    if rope_type == LTXRopeType.INTERLEAVED:
        return _apply_ltx_interleaved_rotary_emb(input_tensor, *freqs_cis)
    if rope_type == LTXRopeType.SPLIT:
        return _apply_ltx_split_rotary_emb(input_tensor, *freqs_cis)
    raise ValueError(f"Invalid rope type: {rope_type}")


def apply_ltx_rotary_emb_4d(
    input_tensor: torch.Tensor,
    freqs_cis: tuple[torch.Tensor, torch.Tensor],
    rope_type: LTXRopeType = LTXRopeType.INTERLEAVED,
) -> torch.Tensor:
    """Apply LTX-2 rotary embeddings to a 4D tensor [B, H, T, D].

    This is used for applying RoPE after all-to-all in distributed attention,
    where the tensor is already in [B, H, T, D] format.
    """
    if rope_type == LTXRopeType.INTERLEAVED:
        # Interleaved doesn't have per-head rotations, so cos/sin [B, T, inner_dim] broadcast
        return _apply_ltx_interleaved_rotary_emb(input_tensor, *freqs_cis)
    if rope_type == LTXRopeType.SPLIT:
        # For split, cos/sin already have shape [B, H, T, D/2]
        return _rotate_split_halves(input_tensor, *freqs_cis)
    raise ValueError(f"Invalid rope type: {rope_type}")


def _apply_ltx_interleaved_rotary_emb(input_tensor: torch.Tensor, cos_freqs: torch.Tensor,
                                      sin_freqs: torch.Tensor) -> torch.Tensor:
    t1, t2 = rearrange(input_tensor, "... (d r) -> ... d r", r=2).unbind(dim=-1)
    input_tensor_rot = rearrange(torch.stack((-t2, t1), dim=-1), "... d r -> ... (d r)")
    return input_tensor * cos_freqs + input_tensor_rot * sin_freqs


def _rotate_split_halves(input_tensor: torch.Tensor, cos_freqs: torch.Tensor, sin_freqs: torch.Tensor) -> torch.Tensor:
    split_input = rearrange(input_tensor, "... (d r) -> ... d r", d=2)
    output = split_input * cos_freqs.unsqueeze(-2)
    output[..., :1, :].addcmul_(-sin_freqs.unsqueeze(-2), split_input[..., 1:, :])
    output[..., 1:, :].addcmul_(sin_freqs.unsqueeze(-2), split_input[..., :1, :])
    return rearrange(output, "... d r -> ... (d r)")


def _apply_ltx_split_rotary_emb(input_tensor: torch.Tensor, cos_freqs: torch.Tensor,
                                sin_freqs: torch.Tensor) -> torch.Tensor:
    if input_tensor.ndim != 4 and cos_freqs.ndim == 4:
        b, h, t, _ = cos_freqs.shape
        input_tensor = input_tensor.reshape(b, t, h, -1).swapaxes(1, 2)
        return _rotate_split_halves(input_tensor, cos_freqs, sin_freqs).swapaxes(1, 2).reshape(b, t, -1)
    return _rotate_split_halves(input_tensor, cos_freqs, sin_freqs)


def _generate_ltx_freq_grid(positional_embedding_theta: float, positional_embedding_max_pos_count: int, inner_dim: int,
                            dtype: torch.dtype) -> torch.Tensor:
    theta = positional_embedding_theta
    exponents = torch.linspace(
        math.log(1, theta),
        math.log(theta, theta),
        inner_dim // (2 * positional_embedding_max_pos_count),
        dtype=dtype,
    )
    return (torch.pow(theta, exponents) * math.pi / 2).to(dtype=torch.float32)


_generate_ltx_freq_grid_float64 = functools.partial(_generate_ltx_freq_grid, dtype=torch.float64)
_generate_ltx_freq_grid_pytorch = functools.partial(_generate_ltx_freq_grid, dtype=torch.float32)
_cached_generate_ltx_freq_grid_float64 = functools.lru_cache(maxsize=5)(_generate_ltx_freq_grid_float64)
_cached_generate_ltx_freq_grid_pytorch = functools.lru_cache(maxsize=5)(_generate_ltx_freq_grid_pytorch)


def generate_ltx_freq_grid_float64(positional_embedding_theta: float, positional_embedding_max_pos_count: int,
                                   inner_dim: int) -> torch.Tensor:
    """Generate an eager-cached, compile-safe float64 LTX-2 rotary grid."""
    generate = (_generate_ltx_freq_grid_float64
                if torch.compiler.is_compiling() else _cached_generate_ltx_freq_grid_float64)
    return generate(positional_embedding_theta, positional_embedding_max_pos_count, inner_dim)


def generate_ltx_freq_grid_pytorch(positional_embedding_theta: float, positional_embedding_max_pos_count: int,
                                   inner_dim: int) -> torch.Tensor:
    """Generate an eager-cached, compile-safe float32 LTX-2 rotary grid."""
    generate = (_generate_ltx_freq_grid_pytorch
                if torch.compiler.is_compiling() else _cached_generate_ltx_freq_grid_pytorch)
    return generate(positional_embedding_theta, positional_embedding_max_pos_count, inner_dim)


def _ltx_get_fractional_positions(indices_grid: torch.Tensor, max_pos: list[int]) -> torch.Tensor:
    n_pos_dims = indices_grid.shape[1]
    if n_pos_dims != len(max_pos):
        raise ValueError(f"Number of position dimensions ({n_pos_dims}) must match max_pos length ({len(max_pos)})")
    return torch.stack([indices_grid[:, i] / max_pos[i] for i in range(n_pos_dims)], dim=-1)


def _ltx_generate_freqs(indices: torch.Tensor, indices_grid: torch.Tensor, max_pos: list[int],
                        use_middle_indices_grid: bool) -> torch.Tensor:
    if use_middle_indices_grid:
        indices_grid = (indices_grid[..., 0] + indices_grid[..., 1]) / 2.0
    elif len(indices_grid.shape) == 4:
        indices_grid = indices_grid[..., 0]

    fractional_positions = _ltx_get_fractional_positions(indices_grid, max_pos)
    indices = indices.to(device=fractional_positions.device)
    return (indices * (fractional_positions.unsqueeze(-1) * 2 - 1)).transpose(-1, -2).flatten(2)


def _ltx_pad_freqs(cos_freq: torch.Tensor, sin_freq: torch.Tensor, pad_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad with the identity rotation (cos 1, sin 0)."""
    if pad_size != 0:
        cos_freq = torch.cat([torch.ones_like(cos_freq[:, :, :pad_size]), cos_freq], dim=-1)
        sin_freq = torch.cat([torch.zeros_like(sin_freq[:, :, :pad_size]), sin_freq], dim=-1)
    return cos_freq, sin_freq


def _ltx_split_freqs_cis(freqs: torch.Tensor, pad_size: int,
                         num_attention_heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    cos_freq, sin_freq = _ltx_pad_freqs(freqs.cos(), freqs.sin(), pad_size)
    b, t, _ = cos_freq.shape
    return (cos_freq.reshape(b, t, num_attention_heads, -1).swapaxes(1, 2),
            sin_freq.reshape(b, t, num_attention_heads, -1).swapaxes(1, 2))


def _ltx_interleaved_freqs_cis(freqs: torch.Tensor, pad_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    return _ltx_pad_freqs(freqs.cos().repeat_interleave(2, dim=-1), freqs.sin().repeat_interleave(2, dim=-1), pad_size)


def precompute_ltx_freqs_cis(
    indices_grid: torch.Tensor,
    dim: int,
    out_dtype: torch.dtype,
    theta: float = 10000.0,
    max_pos: list[int] | None = None,
    use_middle_indices_grid: bool = False,
    num_attention_heads: int = 32,
    rope_type: LTXRopeType = LTXRopeType.INTERLEAVED,
    freq_grid_generator: Callable[[float, int, int], torch.Tensor] = generate_ltx_freq_grid_pytorch,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute LTX-2 rotary cos/sin grids for (t, x, y) positions."""
    if max_pos is None:
        max_pos = [20, 2048, 2048]

    indices = freq_grid_generator(theta, indices_grid.shape[1], dim)
    freqs = _ltx_generate_freqs(indices, indices_grid, max_pos, use_middle_indices_grid)

    if rope_type == LTXRopeType.SPLIT:
        cos_freq, sin_freq = _ltx_split_freqs_cis(freqs, dim // 2 - freqs.shape[-1], num_attention_heads)
    else:
        cos_freq, sin_freq = _ltx_interleaved_freqs_cis(freqs, dim % (2 * indices_grid.shape[1]))
    return cos_freq.to(out_dtype), sin_freq.to(out_dtype)


@dataclass(frozen=True)
class TransformerArgs:
    """Pack transformer inputs for LTX-2 blocks."""
    x: torch.Tensor
    context: torch.Tensor
    context_mask: torch.Tensor | None
    timesteps: torch.Tensor
    embedded_timestep: torch.Tensor
    positional_embeddings: torch.Tensor
    cross_positional_embeddings: torch.Tensor | None
    cross_scale_shift_timestep: torch.Tensor | None
    cross_gate_timestep: torch.Tensor | None
    enabled: bool
    # LTX-2.3 cross-attention AdaLN prompt timestep embedding (None for 2.0).
    prompt_timestep: torch.Tensor | None = None


@dataclass(frozen=True)
class Modality:
    """Lightweight modality container for LTX-2 inputs."""
    enabled: bool
    latent: torch.Tensor
    timesteps: torch.Tensor
    positions: torch.Tensor
    context: torch.Tensor
    context_mask: torch.Tensor | None = None
    # LTX-2.3 cross-attention AdaLN sigma timestep (None for 2.0).
    sigma: torch.Tensor | None = None
    # LTX-2.5 per-token keyframe marker, shaped (B, T, 1).
    keyframes_mask: torch.Tensor | None = None


KeyframesEmbeddingProvider = Callable[[], torch.Tensor | None]


def apply_keyframes_absolute_embedding(
    hidden_states: torch.Tensor,
    keyframes_mask: torch.Tensor | None,
    embedding_provider: KeyframesEmbeddingProvider | None,
) -> torch.Tensor:
    """Apply the learned LTX-2.5 marker to projected keyframe tokens."""
    if embedding_provider is None or keyframes_mask is None:
        return hidden_states
    embedding = embedding_provider()
    if embedding is None:
        return hidden_states
    mask = (keyframes_mask > 0).to(dtype=hidden_states.dtype)
    return hidden_states + mask * embedding.to(dtype=hidden_states.dtype)


class TransformerArgsPreprocessor:
    """Prepare LTX-2 transformer inputs (patchify, AdaLN, rope)."""

    def __init__(  # noqa: PLR0913
        self,
        patchify_proj: torch.nn.Linear,
        adaln: AdaLayerNormSingle,
        caption_projection: PixArtAlphaTextProjection,
        inner_dim: int,
        max_pos: list[int],
        num_attention_heads: int,
        use_middle_indices_grid: bool,
        timestep_scale_multiplier: int,
        double_precision_rope: bool,
        positional_embedding_theta: float,
        rope_type: LTXRopeType,
        prompt_adaln: AdaLayerNormSingle | None = None,
        keyframes_embedding_provider: KeyframesEmbeddingProvider | None = None,
    ) -> None:
        self.patchify_proj = patchify_proj
        self.adaln = adaln
        self.caption_projection = caption_projection
        self.inner_dim = inner_dim
        self.max_pos = max_pos
        self.num_attention_heads = num_attention_heads
        self.use_middle_indices_grid = use_middle_indices_grid
        self.timestep_scale_multiplier = timestep_scale_multiplier
        self.double_precision_rope = double_precision_rope
        self.positional_embedding_theta = positional_embedding_theta
        self.rope_type = rope_type
        # LTX-2.3 cross-attention AdaLN prompt timestep embedder (None for 2.0).
        self.prompt_adaln = prompt_adaln
        self.keyframes_embedding_provider = keyframes_embedding_provider

    def _prepare_timestep(self,
                          timestep: torch.Tensor,
                          batch_size: int,
                          hidden_dtype: torch.dtype,
                          adaln: AdaLayerNormSingle | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        adaln = self.adaln if adaln is None else adaln
        timestep = timestep * self.timestep_scale_multiplier
        timestep, embedded_timestep = adaln(timestep.flatten(), hidden_dtype=hidden_dtype)
        return (timestep.view(batch_size, -1, timestep.shape[-1]),
                embedded_timestep.view(batch_size, -1, embedded_timestep.shape[-1]))

    def _prepare_context(
        self,
        context: torch.Tensor,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        context = context.to(device=x.device, dtype=x.dtype)
        if attention_mask is not None:
            attention_mask = attention_mask.to(x.device)
        # When ``caption_proj_before_connector`` is set the caption projection
        # lives in the text encoder, so it is None here and we skip it.
        if self.caption_projection is not None:
            context = self.caption_projection(context).view(x.shape[0], -1, x.shape[-1])
        return context, attention_mask

    def _prepare_attention_mask(self, attention_mask: torch.Tensor | None, x_dtype: torch.dtype) -> torch.Tensor | None:
        if attention_mask is None or torch.is_floating_point(attention_mask):
            return attention_mask
        return (attention_mask - 1).to(x_dtype).reshape(
            (attention_mask.shape[0], 1, -1, attention_mask.shape[-1])) * torch.finfo(x_dtype).max

    def _prepare_positional_embeddings(
        self,
        positions: torch.Tensor,
        inner_dim: int,
        max_pos: list[int],
        use_middle_indices_grid: bool,
        num_attention_heads: int,
        x_dtype: torch.dtype,
    ) -> torch.Tensor:
        return precompute_ltx_freqs_cis(
            positions,
            dim=inner_dim,
            out_dtype=x_dtype,
            theta=self.positional_embedding_theta,
            max_pos=max_pos,
            use_middle_indices_grid=use_middle_indices_grid,
            num_attention_heads=num_attention_heads,
            rope_type=self.rope_type,
            freq_grid_generator=(generate_ltx_freq_grid_float64
                                 if self.double_precision_rope else generate_ltx_freq_grid_pytorch),
        )

    def prepare(self, modality: Modality) -> TransformerArgs:
        # `rearrange`-produced latent tokens can be non-contiguous with large
        # leading strides. Materialize a contiguous view before Linear to avoid
        # invalid BF16 GEMM descriptors on some CUDA/cuBLAS stacks.
        latent = modality.latent
        if not latent.is_contiguous():
            latent = latent.contiguous()
        x = self.patchify_proj(latent)
        x = apply_keyframes_absolute_embedding(x, modality.keyframes_mask, self.keyframes_embedding_provider)
        timestep, embedded_timestep = self._prepare_timestep(modality.timesteps, x.shape[0], latent.dtype)
        prompt_timestep = None
        if self.prompt_adaln is not None and modality.sigma is not None:
            prompt_timestep, _ = self._prepare_timestep(modality.sigma, x.shape[0], latent.dtype, self.prompt_adaln)
        context, attention_mask = self._prepare_context(modality.context, x, modality.context_mask)
        attention_mask = self._prepare_attention_mask(attention_mask, latent.dtype)
        pe = self._prepare_positional_embeddings(
            positions=modality.positions,
            inner_dim=self.inner_dim,
            max_pos=self.max_pos,
            use_middle_indices_grid=self.use_middle_indices_grid,
            num_attention_heads=self.num_attention_heads,
            x_dtype=latent.dtype,
        )
        return TransformerArgs(
            x=x,
            context=context,
            context_mask=attention_mask,
            timesteps=timestep,
            embedded_timestep=embedded_timestep,
            positional_embeddings=pe,
            cross_positional_embeddings=None,
            cross_scale_shift_timestep=None,
            cross_gate_timestep=None,
            enabled=modality.enabled,
            prompt_timestep=prompt_timestep,
        )


class MultiModalTransformerArgsPreprocessor:
    """Prepare transformer args for audio/video cross-attention paths."""

    def __init__(  # noqa: PLR0913
        self,
        patchify_proj: torch.nn.Linear,
        adaln: AdaLayerNormSingle,
        caption_projection: PixArtAlphaTextProjection,
        cross_scale_shift_adaln: AdaLayerNormSingle,
        cross_gate_adaln: AdaLayerNormSingle,
        inner_dim: int,
        max_pos: list[int],
        num_attention_heads: int,
        cross_pe_max_pos: int,
        use_middle_indices_grid: bool,
        audio_cross_attention_dim: int,
        timestep_scale_multiplier: int,
        double_precision_rope: bool,
        positional_embedding_theta: float,
        rope_type: LTXRopeType,
        av_ca_timestep_scale_multiplier: int,
        prompt_adaln: AdaLayerNormSingle | None = None,
        keyframes_embedding_provider: KeyframesEmbeddingProvider | None = None,
    ) -> None:
        self.simple_preprocessor = TransformerArgsPreprocessor(
            patchify_proj=patchify_proj,
            adaln=adaln,
            caption_projection=caption_projection,
            inner_dim=inner_dim,
            max_pos=max_pos,
            num_attention_heads=num_attention_heads,
            use_middle_indices_grid=use_middle_indices_grid,
            timestep_scale_multiplier=timestep_scale_multiplier,
            double_precision_rope=double_precision_rope,
            positional_embedding_theta=positional_embedding_theta,
            rope_type=rope_type,
            prompt_adaln=prompt_adaln,
            keyframes_embedding_provider=keyframes_embedding_provider,
        )
        self.cross_scale_shift_adaln = cross_scale_shift_adaln
        self.cross_gate_adaln = cross_gate_adaln
        self.cross_pe_max_pos = cross_pe_max_pos
        self.audio_cross_attention_dim = audio_cross_attention_dim
        self.av_ca_timestep_scale_multiplier = av_ca_timestep_scale_multiplier

    def prepare(self, modality: Modality) -> TransformerArgs:
        transformer_args = self.simple_preprocessor.prepare(modality)
        cross_pe = self.simple_preprocessor._prepare_positional_embeddings(
            positions=modality.positions[:, 0:1, :],
            inner_dim=self.audio_cross_attention_dim,
            max_pos=[self.cross_pe_max_pos],
            use_middle_indices_grid=True,
            num_attention_heads=self.simple_preprocessor.num_attention_heads,
            x_dtype=modality.latent.dtype,
        )

        cross_scale_shift_timestep, cross_gate_timestep = self._prepare_cross_attention_timestep(
            timestep=modality.timesteps,
            timestep_scale_multiplier=self.simple_preprocessor.timestep_scale_multiplier,
            batch_size=transformer_args.x.shape[0],
            hidden_dtype=modality.latent.dtype,
        )

        return replace(
            transformer_args,
            cross_positional_embeddings=cross_pe,
            cross_scale_shift_timestep=cross_scale_shift_timestep,
            cross_gate_timestep=cross_gate_timestep,
        )

    def _prepare_cross_attention_timestep(
        self,
        timestep: torch.Tensor,
        timestep_scale_multiplier: int,
        batch_size: int,
        hidden_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        timestep = (timestep * timestep_scale_multiplier).flatten()
        av_ca_factor = self.av_ca_timestep_scale_multiplier / timestep_scale_multiplier

        scale_shift_timestep, _ = self.cross_scale_shift_adaln(timestep, hidden_dtype=hidden_dtype)
        gate_noise_timestep, _ = self.cross_gate_adaln(timestep * av_ca_factor, hidden_dtype=hidden_dtype)
        return (scale_shift_timestep.view(batch_size, -1, scale_shift_timestep.shape[-1]),
                gate_noise_timestep.view(batch_size, -1, gate_noise_timestep.shape[-1]))


@dataclass
class TransformerConfig:
    """Attention/FFN dims for LTX-2 transformer blocks."""
    dim: int
    heads: int
    d_head: int
    context_dim: int
    # LTX-2.3 gated extensions (default OFF == LTX-2.0 behavior).
    apply_gated_attention: bool = False
    cross_attention_adaln: bool = False
    ff_bias: bool = True


class LTXDistributedAttention(DistributedAttention):
    """LTX-2 specialized DistributedAttention that handles LTX-style RoPE internally."""

    def __init__(self, num_heads: int, head_size: int, rope_type: LTXRopeType, *args, **kwargs) -> None:
        super().__init__(num_heads, head_size, *args, **kwargs)
        self.rope_type = rope_type

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        original_seq_len: int,
        replicated_q: torch.Tensor | None = None,
        replicated_k: torch.Tensor | None = None,
        replicated_v: torch.Tensor | None = None,
        gate_compress: torch.Tensor | None = None,
        ltx_freqs_cis: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass with LTX-2 style RoPE application.

        Args:
            q: Query tensor [batch_size, seq_len, num_heads, head_dim]
            k: Key tensor [batch_size, seq_len, num_heads, head_dim]
            v: Value tensor [batch_size, seq_len, num_heads, head_dim]
            replicated_q: Replicated query tensor for text tokens
            replicated_k: Replicated key tensor
            replicated_v: Replicated value tensor
            original_seq_len: Original (unpadded) full sequence length
            ltx_freqs_cis: LTX-2 style RoPE (cos, sin) with shape [B, H, T, D]

        Returns:
            Tuple of output tensor and optional replicated output
        """
        assert q.dim() == 4 and k.dim() == 4 and v.dim() == 4, "Expected 4D tensors"
        batch_size, _, num_heads, _ = q.shape
        heads_per_rank = num_heads // get_sp_world_size()
        head_start = get_sp_parallel_rank() * heads_per_rank
        local_heads = slice(head_start, head_start + heads_per_rank)
        ctx_attn_metadata = get_forward_context().attn_metadata

        # Stack QKV(G) along the batch dimension: [3 or 4 * batch, seq_len, num_heads, head_dim]
        use_vsa = self.backend == AttentionBackendEnum.VIDEO_SPARSE_ATTN
        if use_vsa:
            assert (replicated_q is None and replicated_k is None
                    and replicated_v is None), "Replicated QKV is not supported for VSA now"
            if gate_compress is None:
                raise ValueError("gate_compress must be provided when using VIDEO_SPARSE_ATTN")
            qkv = torch.cat([q, k, v, gate_compress], dim=0)
        else:
            qkv = torch.cat([q, k, v], dim=0)

        # After all-to-all, each rank has the full sequence but only a subset of heads
        qkv = sequence_model_parallel_all_to_all_4D(qkv, scatter_dim=2, gather_dim=1)
        pad_seq_len = qkv.shape[1] - original_seq_len
        qkv = qkv[:, :original_seq_len, :, :]

        # Apply LTX-2 style RoPE after all-to-all (when we have full sequence)
        if ltx_freqs_cis is not None:
            # Slice to this rank's heads: [B, H/SP, T, D]
            local_freqs = tuple(freqs[:, local_heads, :original_seq_len, :] for freqs in ltx_freqs_cis)
            # Apply RoPE to Q and K together (first 2*batch_size in dim 0), as [2*B, H/SP, T, D]
            qk_part = apply_ltx_rotary_emb_4d(qkv[:batch_size * 2].transpose(1, 2), local_freqs, self.rope_type)
            qkv[:batch_size * 2] = qk_part.transpose(1, 2)

        qkv = self.attn_impl.preprocess_qkv(qkv, ctx_attn_metadata)

        replicated_output = None
        if use_vsa:
            q, k, v, gate_compress = qkv.chunk(4, dim=0)
            output = self.attn_impl.forward(  # type: ignore[call-arg]
                q, k, v, gate_compress, ctx_attn_metadata)
        else:
            # Concatenate with replicated QKV if provided
            if replicated_q is not None:
                assert replicated_k is not None and replicated_v is not None
                replicated_qkv = torch.cat([replicated_q, replicated_k, replicated_v], dim=0)
                qkv = torch.cat([qkv, replicated_qkv[:, :, local_heads]], dim=1)
            q, k, v = qkv.chunk(3, dim=0)
            output = self.attn_impl.forward(q, k, v, ctx_attn_metadata)
            if replicated_q is not None:
                replicated_output = sequence_model_parallel_all_gather(output[:, original_seq_len:].contiguous(), dim=2)
                output = output[:, :original_seq_len]

        # Redistribute back if using sequence parallelism
        output = self.attn_impl.postprocess_output(output, ctx_attn_metadata)
        output = F.pad(output, (0, 0, 0, 0, 0, pad_seq_len))
        return sequence_model_parallel_all_to_all_4D(output, scatter_dim=1, gather_dim=2), replicated_output


class LTXLocalAttention(LocalAttention):
    """LTX-2 specialized LocalAttention that handles LTX-style RoPE internally."""

    def __init__(self, num_heads: int, head_size: int, rope_type: LTXRopeType, *args, **kwargs) -> None:
        super().__init__(num_heads, head_size, *args, **kwargs)
        self.rope_type = rope_type

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate_compress: torch.Tensor | None = None,
        ltx_freqs_cis: tuple[torch.Tensor, torch.Tensor] | None = None,
        ltx_k_freqs_cis: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Forward pass with LTX-2 style RoPE application.

        Args:
            q: Query tensor [batch_size, seq_len, num_heads, head_dim]
            k: Key tensor [batch_size, seq_len, num_heads, head_dim]
            v: Value tensor [batch_size, seq_len, num_heads, head_dim]
            ltx_freqs_cis: LTX-2 style RoPE (cos, sin) for Q with shape [B, H, T, D]
            ltx_k_freqs_cis: LTX-2 style RoPE (cos, sin) for K (if different from Q)

        Returns:
            Output tensor after local attention
        """
        assert q.dim() == 4 and k.dim() == 4 and v.dim() == 4, "Expected 4D tensors"

        ctx_attn_metadata = get_forward_context().attn_metadata

        # Apply LTX-2 style RoPE on [B, H, T, D]
        if ltx_freqs_cis is not None:
            # Use separate K RoPE if provided (for cross-attention), otherwise use same as Q
            k_freqs = ltx_k_freqs_cis if ltx_k_freqs_cis is not None else ltx_freqs_cis
            q = apply_ltx_rotary_emb_4d(q.transpose(1, 2), ltx_freqs_cis, self.rope_type).transpose(1, 2)
            k = apply_ltx_rotary_emb_4d(k.transpose(1, 2), k_freqs, self.rope_type).transpose(1, 2)

        if self.backend == AttentionBackendEnum.VIDEO_SPARSE_ATTN:
            if gate_compress is None:
                raise ValueError("gate_compress must be provided when using VIDEO_SPARSE_ATTN")
            return self.attn_impl.forward(  # type: ignore[call-arg]
                q, k, v, gate_compress, ctx_attn_metadata)
        return self.attn_impl.forward(q, k, v, ctx_attn_metadata)


class _LTXAttentionBase(nn.Module):
    """Projections, RMSNorm and output gating shared by the local and distributed LTX-2 attention blocks."""

    def __init__(
        self,
        query_dim: int,
        context_dim: int | None,
        heads: int,
        dim_head: int,
        norm_eps: float,
        rope_type: LTXRopeType,
        supported_attention_backends: tuple[AttentionBackendEnum, ...],
        apply_gated_attention: bool = False,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        inner_dim = dim_head * heads
        context_dim = query_dim if context_dim is None else context_dim

        self.heads = heads
        self.dim_head = dim_head
        self.rope_type = rope_type

        def linear(in_dim: int, out_dim: int, name: str) -> ReplicatedLinear:
            return ReplicatedLinear(in_dim, out_dim, bias=True, quant_config=quant_config, prefix=f"{prefix}.{name}")

        # StageAwareRMSNorm is identical to torch.nn.RMSNorm outside the
        # LTX-2.3 refine stage, so default-off behavior matches LTX-2.0.
        self.q_norm = StageAwareRMSNorm(inner_dim, eps=norm_eps)
        self.k_norm = StageAwareRMSNorm(inner_dim, eps=norm_eps)
        self.to_q = linear(query_dim, inner_dim, "to_q")
        self.to_k = linear(context_dim, inner_dim, "to_k")
        self.to_v = linear(context_dim, inner_dim, "to_v")
        # LTX-2.3 gated attention. DISTINCT from the VSA-QAT to_gate_compress
        # gate below: this gate multiplies the *self-attention output* by
        # 2*sigmoid(to_gate_logits(x)). None (default) == LTX-2.0 behavior.
        self.to_gate_logits = linear(query_dim, heads, "to_gate_logits") if apply_gated_attention else None
        self.to_out = nn.ModuleList([linear(inner_dim, query_dim, "to_out"), nn.Identity()])

        self.attn = self._build_attn(supported_attention_backends, prefix)
        self.to_gate_compress = (linear(context_dim, inner_dim, "to_gate_compress")
                                 if self.attn.backend == AttentionBackendEnum.VIDEO_SPARSE_ATTN else None)

    def _build_attn(self, supported_attention_backends: tuple[AttentionBackendEnum, ...], prefix: str) -> nn.Module:
        raise NotImplementedError

    def _project(self, x: torch.Tensor, context: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
        """Return (q, k, v, gate_compress) as [B, L, heads, dim_head] plus the raw output-gate logits."""
        context = x if context is None else context

        q_pre_quantized = (
            self.to_q.quant_method.quantize_input(x)  # type: ignore[union-attr]
            if _supports_prequantized_input(self.to_q) else None)
        kv_pre_quantized = None
        if (_supports_prequantized_input(self.to_k) and _supports_prequantized_input(self.to_v)):
            if context is x and q_pre_quantized is not None:
                kv_pre_quantized = q_pre_quantized
            else:
                kv_pre_quantized = self.to_k.quant_method.quantize_input(  # type: ignore[union-attr]
                    context)

        q = _linear_project_with_optional_prequant(self.to_q, x, q_pre_quantized)
        k = _linear_project_with_optional_prequant(self.to_k, context, kv_pre_quantized)
        v = _linear_project_with_optional_prequant(self.to_v, context, kv_pre_quantized)
        gate_logits = self.to_gate_logits(x)[0] if self.to_gate_logits is not None else None
        gate_compress = self.to_gate_compress(context)[0] if self.to_gate_compress is not None else None

        q, k = self.q_norm(q), self.k_norm(k)
        b, q_len, _ = q.shape
        k_len = k.shape[1]
        q = q.view(b, q_len, self.heads, self.dim_head)
        k = k.view(b, k_len, self.heads, self.dim_head)
        v = v.view(b, k_len, self.heads, self.dim_head)
        if gate_compress is not None:
            gate_compress = gate_compress.view(b, k_len, self.heads, self.dim_head)
        return q, k, v, gate_compress, gate_logits

    def _project_out(self, out: torch.Tensor, gate_logits: torch.Tensor | None, b: int, q_len: int) -> torch.Tensor:
        # LTX-2.3 gated attention: scale the attention output per-head by
        # 2*sigmoid(gate_logits). No-op for LTX-2.0 (gate_logits is None).
        if gate_logits is not None:
            out = out.view(b, q_len, self.heads, self.dim_head)
            gates = 2.0 * torch.sigmoid(gate_logits).to(out.dtype)
            out = out * gates.unsqueeze(-1)
        out = self.to_out[0](out.reshape(b, q_len, -1))[0]
        return self.to_out[1](out)


class LTXSelfAttention(_LTXAttentionBase):
    """LTX-2 attention block with RMSNorm + FastVideo LocalAttention."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.attn_masked = self._build_attn((AttentionBackendEnum.TORCH_SDPA, ),
                                            default_backend=AttentionBackendEnum.TORCH_SDPA)

    def _build_attn(self,
                    supported_attention_backends: tuple[AttentionBackendEnum, ...],
                    prefix: str = "",
                    **kwargs) -> LTXLocalAttention:
        return LTXLocalAttention(num_heads=self.heads,
                                 head_size=self.dim_head,
                                 rope_type=self.rope_type,
                                 dropout_rate=0,
                                 softmax_scale=None,
                                 causal=False,
                                 supported_attention_backends=supported_attention_backends,
                                 **kwargs)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        pe: tuple[torch.Tensor, torch.Tensor] | None = None,
        k_pe: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        # RoPE is applied inside LTXLocalAttention
        q, k, v, gate_compress, gate_logits = self._project(x, context)
        if mask is not None:
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
            if mask.ndim == 3:
                mask = mask.unsqueeze(1)
            try:
                forward_ctx = get_forward_context()
                current_timestep = forward_ctx.current_timestep
                forward_batch = forward_ctx.forward_batch
            except AssertionError:
                current_timestep = 0
                forward_batch = None
            with set_forward_context(
                    current_timestep=current_timestep,
                    attn_metadata=SDPAMetadata(current_timestep=current_timestep, attn_mask=mask),
                    forward_batch=forward_batch,
            ):
                out = self.attn_masked(q, k, v, ltx_freqs_cis=pe, ltx_k_freqs_cis=k_pe)
        else:
            out = self.attn(q, k, v, gate_compress=gate_compress, ltx_freqs_cis=pe, ltx_k_freqs_cis=k_pe)
        return self._project_out(out, gate_logits, q.shape[0], q.shape[1])


class LTXDistributedSelfAttention(_LTXAttentionBase):
    """LTX-2 attention block with RMSNorm + LTXDistributedAttention for SP."""

    def _build_attn(self, supported_attention_backends: tuple[AttentionBackendEnum, ...],
                    prefix: str) -> LTXDistributedAttention:
        return LTXDistributedAttention(num_heads=self.heads,
                                       head_size=self.dim_head,
                                       rope_type=self.rope_type,
                                       causal=False,
                                       supported_attention_backends=supported_attention_backends,
                                       prefix=f"{prefix}.attn")

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        pe: tuple[torch.Tensor, torch.Tensor] | None = None,
        k_pe: tuple[torch.Tensor, torch.Tensor] | None = None,
        original_seq_len: int | None = None,
    ) -> torch.Tensor:
        """Forward pass for distributed self-attention.

        Args:
            x: Query tensor [B, L, C]
            context: Key/Value tensor [B, L, C], or None for self-attention
            pe: Rotary position embeddings for Q (cos, sin) with shape [B, H, T_full, D]
                NOTE: For SP, this must be the FULL sequence RoPE, not sharded!
            k_pe: Rotary position embeddings for K (cos, sin), or None to use pe
            original_seq_len: Original (unpadded) full sequence length
        """
        q, k, v, gate_compress, gate_logits = self._project(x, context)
        # RoPE is applied inside LTXDistributedAttention AFTER the all-to-all,
        # when each rank has the full sequence (but subset of heads).
        if original_seq_len is None:
            raise ValueError("original_seq_len must be provided for distributed attention")
        out, _ = self.attn(q, k, v, original_seq_len, gate_compress=gate_compress, ltx_freqs_cis=pe)
        return self._project_out(out, gate_logits, q.shape[0], q.shape[1])


def _build_attn_keep_mask(values: torch.Tensor, skip_flag: bool | torch.Tensor) -> torch.Tensor:
    """STG keep-mask for self-attention.

    Returns a per-sample multiplier (1 keep, 0 perturb) broadcastable over
    ``values``. Supports both the LTX-2.0 bool flag and an LTX-2.3 per-sample
    tensor ``[B]`` (1/True == perturb). When skip_flag is False/0 the multiplier
    is all ones, reproducing the un-skipped LTX-2.0 path.

    The ``idx == stg_block_idx`` gate lives in the eager
    ``_process_transformer_blocks`` caller, not here: reading the per-instance
    ``self.idx`` inside the compiled block forward forces torch.compile to
    specialize a distinct graph per block (48x), blowing the Dynamo recompile
    limit and defeating regional compilation. The caller only passes a truthy
    ``skip_flag`` to the configured STG block, so applying it unconditionally is
    equivalent while keeping the graph identical across all 48 blocks.
    """
    bsz = values.shape[0]
    keep = torch.ones((bsz, ), device=values.device, dtype=values.dtype)
    if torch.is_tensor(skip_flag):
        if skip_flag.ndim == 0:
            perturb = skip_flag.reshape(1).expand(bsz)
        else:
            if skip_flag.shape[0] != bsz:
                raise ValueError("Per-sample STG mask batch size mismatch: "
                                 f"got {skip_flag.shape[0]}, expected {bsz}")
            perturb = skip_flag.reshape(bsz)
        keep = 1.0 - perturb.to(device=values.device, dtype=values.dtype)
    elif bool(skip_flag):
        keep.zero_()
    return keep.view(bsz, *([1] * (values.ndim - 1)))


def _gather_and_trim(x: torch.Tensor, pe: tuple[torch.Tensor, torch.Tensor] | None) -> torch.Tensor:
    """All-gather a sharded sequence and drop the sharding padding (``pe`` covers the original length)."""
    x = sequence_model_parallel_all_gather(x, dim=1)
    return x if pe is None else x[:, :pe[0].shape[2], :]


class BasicAVTransformerBlock(torch.nn.Module):
    """LTX-2 transformer block (audio/video + cross attention + FFN)."""

    def __init__(
        self,
        idx: int,
        video: TransformerConfig | None = None,
        audio: TransformerConfig | None = None,
        rope_type: LTXRopeType = LTXRopeType.INTERLEAVED,
        norm_eps: float = 1e-6,
        use_distributed_attention: bool = False,
        cross_attention_adaln: bool = False,
        stg_block_idx: int = 29,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.idx = idx
        self.use_distributed_attention = use_distributed_attention
        # LTX-2.3 cross-attention AdaLN + per-sample STG (defaults reproduce 2.0).
        self.cross_attention_adaln = cross_attention_adaln
        self.stg_block_idx = stg_block_idx

        # Choose attention class based on SP mode
        # Self-attention and audio-video cross-attention use DistributedAttention when SP > 1
        # Text cross-attention uses LocalAttention (text embeddings are replicated)
        SelfAttnCls = LTXDistributedSelfAttention if use_distributed_attention else LTXSelfAttention
        CrossAttnCls = LTXSelfAttention  # Text cross-attention is always local
        audio_attn_backends = (AttentionBackendEnum.FLASH_ATTN, AttentionBackendEnum.TORCH_SDPA)
        video_attn_backends = audio_attn_backends + (AttentionBackendEnum.ATTN_QAT_INFER,
                                                     AttentionBackendEnum.ATTN_QAT_TRAIN)
        video_self_attn_backends = video_attn_backends + (AttentionBackendEnum.VIDEO_SPARSE_ATTN, )
        block_prefix = f"{prefix}.blocks.{idx}"

        def build_attn(name: str, attn_cls: type[_LTXAttentionBase], query: TransformerConfig, context_dim: int | None,
                       head_config: TransformerConfig,
                       backends: tuple[AttentionBackendEnum, ...]) -> _LTXAttentionBase:
            return attn_cls(
                query_dim=query.dim,
                context_dim=context_dim,
                heads=head_config.heads,
                dim_head=head_config.d_head,
                norm_eps=norm_eps,
                rope_type=rope_type,
                supported_attention_backends=backends,
                apply_gated_attention=query.apply_gated_attention,
                quant_config=quant_config,
                prefix=f"{block_prefix}.{name}",
            )

        # 6 rows for LTX-2.0; 9 rows when cross_attention_adaln adds the
        # text cross-attention shift/scale/gate.
        sst_size = adaln_embedding_coefficient(cross_attention_adaln)
        if video is not None:
            self.attn1 = build_attn("attn1", SelfAttnCls, video, None, video, video_self_attn_backends)
            self.attn2 = build_attn("attn2", CrossAttnCls, video, video.context_dim, video, video_attn_backends)
            self.ff = FeedForward(video.dim,
                                  dim_out=video.dim,
                                  bias=video.ff_bias,
                                  quant_config=quant_config,
                                  prefix=block_prefix)
            self.scale_shift_table = torch.nn.Parameter(torch.empty(sst_size, video.dim))

        if audio is not None:
            self.audio_attn1 = build_attn("audio_attn1", SelfAttnCls, audio, None, audio, audio_attn_backends)
            self.audio_attn2 = build_attn("audio_attn2", CrossAttnCls, audio, audio.context_dim, audio,
                                          audio_attn_backends)
            self.audio_ff = FeedForward(audio.dim,
                                        dim_out=audio.dim,
                                        bias=audio.ff_bias,
                                        quant_config=quant_config,
                                        prefix=f"{block_prefix}.audio")
            self.audio_scale_shift_table = torch.nn.Parameter(torch.empty(sst_size, audio.dim))

        if audio is not None and video is not None:
            # Both directions use the audio head layout and local attention - the
            # context is gathered from all SP ranks in forward()
            self.audio_to_video_attn = build_attn("audio_to_video_attn", LTXSelfAttention, video, audio.dim, audio,
                                                  audio_attn_backends)
            self.video_to_audio_attn = build_attn("video_to_audio_attn", LTXSelfAttention, audio, video.dim, audio,
                                                  audio_attn_backends)
            self.scale_shift_table_a2v_ca_audio = torch.nn.Parameter(torch.empty(5, audio.dim))
            self.scale_shift_table_a2v_ca_video = torch.nn.Parameter(torch.empty(5, video.dim))

        # LTX-2.3 cross-attention AdaLN prompt scale/shift tables (only created
        # when cross_attention_adaln is enabled, so absent for LTX-2.0).
        if self.cross_attention_adaln and video is not None:
            self.prompt_scale_shift_table = torch.nn.Parameter(torch.empty(2, video.dim))
        if self.cross_attention_adaln and audio is not None:
            self.audio_prompt_scale_shift_table = torch.nn.Parameter(torch.empty(2, audio.dim))

        self.norm_eps = norm_eps

    def _register_fsdp_backward_hooks_on_output(self, vx, ax):
        """Register backward hooks on output tensors to trigger FSDP2 unshard.

        FSDP2's module-level backward hooks don't fire when the module returns
        dataclass outputs. We must register hooks directly on the output tensors.
        """
        if not hasattr(self, 'unshard'):
            return  # Not wrapped by FSDP2

        def hook(grad):
            self.unshard()
            return grad

        for x in (vx, ax):
            if x is not None and x.requires_grad:
                x.register_hook(hook)

    def get_ada_values(self, scale_shift_table: torch.Tensor, batch_size: int, timestep: torch.Tensor,
                       indices: slice) -> tuple[torch.Tensor, ...]:
        num_ada_params = scale_shift_table.shape[0]
        return (scale_shift_table[indices].unsqueeze(0).unsqueeze(0).to(device=timestep.device, dtype=timestep.dtype) +
                timestep.reshape(batch_size, timestep.shape[1], num_ada_params, -1)[:, :, indices, :]).unbind(dim=2)

    def get_av_ca_ada_values(
        self,
        scale_shift_table: torch.Tensor,
        batch_size: int,
        scale_shift_timestep: torch.Tensor,
        gate_timestep: torch.Tensor,
        num_scale_shift_values: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        scale_shift_ada_values = self.get_ada_values(scale_shift_table[:num_scale_shift_values, :], batch_size,
                                                     scale_shift_timestep, slice(None, None))
        gate_ada_values = self.get_ada_values(scale_shift_table[num_scale_shift_values:, :], batch_size, gate_timestep,
                                              slice(None, None))

        return tuple(t.squeeze(2) for t in (*scale_shift_ada_values, *gate_ada_values))

    def _apply_text_cross_attention(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        attn: Callable,
        scale_shift_table: torch.Tensor,
        prompt_scale_shift_table: torch.Tensor | None,
        timestep: torch.Tensor,
        prompt_timestep: torch.Tensor | None,
        context_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Text cross-attention with optional LTX-2.3 cross-attention AdaLN.

        When ``cross_attention_adaln`` is False this is exactly the LTX-2.0
        path: ``attn(rms_norm(x), context=context, mask=context_mask)``.
        """
        if self.cross_attention_adaln:
            # The 3 extra AdaLN rows (6..9) carry text cross-attn shift/scale/gate.
            shift_q, scale_q, gate = self.get_ada_values(scale_shift_table, x.shape[0], timestep, slice(6, 9))
            return apply_cross_attention_adaln(
                x=x,
                context=context,
                attn=attn,
                q_shift=shift_q,
                q_scale=scale_q,
                q_gate=gate,
                prompt_scale_shift_table=prompt_scale_shift_table,
                prompt_timestep=prompt_timestep,
                context_mask=context_mask,
                norm_eps=self.norm_eps,
            )
        return attn(_rms_norm_dispatch(x, eps=self.norm_eps), context=context, mask=context_mask)

    def _run_self_and_text_attention(
        self,
        args: TransformerArgs,
        self_attn: nn.Module,
        text_attn: nn.Module,
        scale_shift_table: torch.Tensor,
        prompt_scale_shift_table: torch.Tensor | None,
        original_seq_len: int | None,
        skip_self_attn: bool | torch.Tensor,
    ) -> torch.Tensor:
        """Self-attention then text cross-attention for one modality."""
        x = args.x
        shift, scale, gate = self.get_ada_values(scale_shift_table, x.shape[0], args.timesteps, slice(0, 3))
        norm_x = _rms_norm_dispatch(x, eps=self.norm_eps) * (1 + scale) + shift
        keep_mask = _build_attn_keep_mask(x, skip_self_attn)
        sp_kwargs = {"original_seq_len": original_seq_len} if self.use_distributed_attention else {}
        x = x + self_attn(norm_x, pe=args.positional_embeddings, **sp_kwargs) * gate * keep_mask
        # Text cross-attention: no SP mask needed (text is replicated).
        return x + self._apply_text_cross_attention(
            x=x,
            context=args.context,
            attn=text_attn,
            scale_shift_table=scale_shift_table,
            prompt_scale_shift_table=prompt_scale_shift_table,
            timestep=args.timesteps,
            prompt_timestep=args.prompt_timestep,
            context_mask=args.context_mask,
        )

    def _run_feed_forward(self, x: torch.Tensor, timesteps: torch.Tensor, scale_shift_table: torch.Tensor,
                          ff: nn.Module) -> torch.Tensor:
        # slice(3, 6) selects the FFN shift/scale/gate. Identical to
        # slice(3, None) for the 6-row LTX-2.0 table, but correct for the
        # 9-row cross_attention_adaln table (rows 6..9 are the cross-attn).
        shift, scale, gate = self.get_ada_values(scale_shift_table, x.shape[0], timesteps, slice(3, 6))
        return x + ff(_rms_norm_dispatch(x, eps=self.norm_eps) * (1 + scale) + shift) * gate

    def forward(
        self,
        video: TransformerArgs | None,
        audio: TransformerArgs | None,
        video_original_seq_len: int | None = None,
        audio_original_seq_len: int | None = None,
        skip_cross_modal_attn: bool = False,
        skip_video_self_attn: bool | torch.Tensor = False,
        skip_audio_self_attn: bool | torch.Tensor = False,
    ) -> tuple[TransformerArgs | None, TransformerArgs | None]:
        """Forward pass for transformer block.

        Args:
            video: Video transformer args
            audio: Audio transformer args
            video_original_seq_len: Original unpadded video sequence length
            audio_original_seq_len: Original unpadded audio sequence length
            skip_cross_modal_attn: If True, skip A2V and V2A cross-modal
                attention (used for the modality-isolated CFG pass).
            skip_video_self_attn: If True, skip video self-attention
                in this block (used for STG perturbed pass).
            skip_audio_self_attn: If True, skip audio self-attention
                in this block (used for STG perturbed pass).
        """
        vx = video.x if video is not None else None
        ax = audio.x if audio is not None else None

        run_vx = video is not None and video.enabled and vx.numel() > 0
        run_ax = audio is not None and audio.enabled and ax.numel() > 0

        if run_vx:
            vx = self._run_self_and_text_attention(video, self.attn1, self.attn2, self.scale_shift_table,
                                                   getattr(self, "prompt_scale_shift_table", None),
                                                   video_original_seq_len, skip_video_self_attn)
        if run_ax:
            ax = self._run_self_and_text_attention(audio, self.audio_attn1, self.audio_attn2,
                                                   self.audio_scale_shift_table,
                                                   getattr(self, "audio_prompt_scale_shift_table", None),
                                                   audio_original_seq_len, skip_audio_self_attn)

        if run_vx and run_ax and not skip_cross_modal_attn:
            vx_norm3 = _rms_norm_dispatch(vx, eps=self.norm_eps)
            ax_norm3 = _rms_norm_dispatch(ax, eps=self.norm_eps)

            a_scale_a2v, a_shift_a2v, a_scale_v2a, a_shift_v2a, gate_v2a = self.get_av_ca_ada_values(
                self.scale_shift_table_a2v_ca_audio, ax.shape[0], audio.cross_scale_shift_timestep,
                audio.cross_gate_timestep)
            v_scale_a2v, v_shift_a2v, v_scale_v2a, v_shift_v2a, gate_a2v = self.get_av_ca_ada_values(
                self.scale_shift_table_a2v_ca_video, vx.shape[0], video.cross_scale_shift_timestep,
                video.cross_gate_timestep)
            video_pe, audio_pe = video.cross_positional_embeddings, audio.cross_positional_embeddings

            # Audio-to-video cross-attention: Q from video (sharded), K/V from audio
            vx_scaled = vx_norm3 * (1 + v_scale_a2v) + v_shift_a2v
            ax_scaled = ax_norm3 * (1 + a_scale_a2v) + a_shift_a2v
            video_q_pe = video_pe
            if self.use_distributed_attention:
                # Gathered audio context may have padding, trim to original length
                ax_scaled = _gather_and_trim(ax_scaled, audio_pe)
                # Video Q: video tokens divide evenly (adjusted upstream), so simple slicing works
                if video_pe is not None:
                    local_seq_len = vx_scaled.shape[1]
                    start_idx = get_sp_parallel_rank() * local_seq_len
                    video_q_pe = tuple(pe[:, :, start_idx:start_idx + local_seq_len, :] for pe in video_pe)
            vx = vx + self.audio_to_video_attn(vx_scaled, context=ax_scaled, pe=video_q_pe, k_pe=audio_pe) * gate_a2v

            # Video-to-audio cross-attention: Q from audio, K/V from video
            ax_scaled = ax_norm3 * (1 + a_scale_v2a) + a_shift_v2a
            vx_scaled = vx_norm3 * (1 + v_scale_v2a) + v_shift_v2a
            if self.use_distributed_attention:
                # For SP, gather both modalities and run cross-attention on full sequences
                # (audio is short, so no need to keep it sharded for cross-attention)
                ax_scaled = _gather_and_trim(ax_scaled, audio_pe)
                vx_scaled = _gather_and_trim(vx_scaled, video_pe)
            v2a_out = self.video_to_audio_attn(ax_scaled, context=vx_scaled, pe=audio_pe, k_pe=video_pe)
            if self.use_distributed_attention:
                # Shard the output back to match ax's sharding
                v2a_out, _ = sequence_model_parallel_shard(v2a_out, dim=1)
            ax = ax + v2a_out * gate_v2a

        if run_vx:
            vx = self._run_feed_forward(vx, video.timesteps, self.scale_shift_table, self.ff)
        if run_ax:
            ax = self._run_feed_forward(ax, audio.timesteps, self.audio_scale_shift_table, self.audio_ff)

        # Register FSDP2 backward hooks on output tensors (module-level hooks don't
        # fire for dataclass outputs, so we must hook the tensors directly)
        self._register_fsdp_backward_hooks_on_output(vx, ax)

        return (
            replace(video, x=vx) if video is not None else None,
            replace(audio, x=ax) if audio is not None else None,
        )


def apply_cross_attention_adaln(
    x: torch.Tensor,
    context: torch.Tensor,
    attn: Callable,
    q_shift: torch.Tensor,
    q_scale: torch.Tensor,
    q_gate: torch.Tensor,
    prompt_scale_shift_table: torch.Tensor | None,
    prompt_timestep: torch.Tensor | None,
    context_mask: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    """LTX-2.3 cross-attention AdaLN: modulate query (x) and key/value
    (context) by AdaLN scale/shift and gate the output.

    Only reached when ``cross_attention_adaln`` is enabled, so it never
    affects the LTX-2.0 path.
    """
    if prompt_scale_shift_table is None:
        raise ValueError("cross_attention_adaln requires a prompt scale/shift table.")
    batch_size = x.shape[0]
    kv_modulation = prompt_scale_shift_table[None, None].to(device=x.device, dtype=x.dtype)
    # LTX-2.5 can disable the prompt-side AdaLN MLP. In that mode the static
    # per-block table is the entire K/V modulation, making it timestep
    # independent and cacheable. Older checkpoints add the dynamic term.
    if prompt_timestep is not None:
        kv_modulation = kv_modulation + prompt_timestep.reshape(batch_size, prompt_timestep.shape[1], 2, -1)
    shift_kv, scale_kv = kv_modulation.unbind(dim=2)
    attn_input = _rms_norm_dispatch(x, eps=norm_eps) * (1 + q_scale) + q_shift
    encoder_hidden_states = context * (1 + scale_kv) + shift_kv
    return attn(attn_input, context=encoder_hidden_states, mask=context_mask) * q_gate


class LTXModelType(Enum):
    """Model type flags for LTX-2."""
    AudioVideo = "ltx av model"
    VideoOnly = "ltx video only model"
    AudioOnly = "ltx audio only model"

    def is_video_enabled(self) -> bool:
        return self in (LTXModelType.AudioVideo, LTXModelType.VideoOnly)

    def is_audio_enabled(self) -> bool:
        return self in (LTXModelType.AudioVideo, LTXModelType.AudioOnly)


class LTXModel(torch.nn.Module):
    """Core LTX-2 transformer stack for audio/video latents."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        model_type: LTXModelType = LTXModelType.AudioVideo,
        num_attention_heads: int = 32,
        attention_head_dim: int = 128,
        in_channels: int = 128,
        out_channels: int = 128,
        num_layers: int = 48,
        cross_attention_dim: int = 4096,
        norm_eps: float = 1e-06,
        caption_channels: int = 3840,
        positional_embedding_theta: float = 10000.0,
        positional_embedding_max_pos: list[int] | None = None,
        timestep_scale_multiplier: int = 1000,
        use_middle_indices_grid: bool = True,
        audio_num_attention_heads: int = 32,
        audio_attention_head_dim: int = 64,
        audio_in_channels: int = 128,
        audio_out_channels: int = 128,
        audio_cross_attention_dim: int = 2048,
        audio_positional_embedding_max_pos: list[int] | None = None,
        av_ca_timestep_scale_multiplier: int = 1,
        rope_type: LTXRopeType = LTXRopeType.INTERLEAVED,
        double_precision_rope: bool = False,
        cross_attention_adaln: bool = False,
        use_prompt_adaln_single: bool = True,
        ff_bias: bool = True,
        audio_ff_bias: bool = True,
        use_keyframes_abs_pos_embedding: bool = False,
        caption_proj_before_connector: bool = False,
        apply_gated_attention: bool = False,
        stg_block_idx: int = 29,
        use_distributed_attention: bool = False,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self._enable_gradient_checkpointing = False
        # LTX-2.3 gated extensions (all default OFF == LTX-2.0 behavior).
        self.cross_attention_adaln = cross_attention_adaln
        self.use_prompt_adaln_single = use_prompt_adaln_single
        self.ff_bias = ff_bias
        self.audio_ff_bias = audio_ff_bias
        self.use_keyframes_abs_pos_embedding = use_keyframes_abs_pos_embedding
        self.caption_proj_before_connector = caption_proj_before_connector
        self.apply_gated_attention = apply_gated_attention
        self.stg_block_idx = stg_block_idx
        self.use_middle_indices_grid = use_middle_indices_grid
        self.rope_type = rope_type
        self.double_precision_rope = double_precision_rope
        self.timestep_scale_multiplier = timestep_scale_multiplier
        self.positional_embedding_theta = positional_embedding_theta
        self.model_type = model_type
        cross_pe_max_pos = None

        if model_type.is_video_enabled():
            if positional_embedding_max_pos is None:
                positional_embedding_max_pos = [20, 2048, 2048]
            self.positional_embedding_max_pos = positional_embedding_max_pos
            self.num_attention_heads = num_attention_heads
            self.inner_dim = num_attention_heads * attention_head_dim
            self._init_video(
                in_channels=in_channels,
                out_channels=out_channels,
                caption_channels=caption_channels,
                norm_eps=norm_eps,
                create_caption_projection=not caption_proj_before_connector,
            )

        if model_type.is_audio_enabled():
            if audio_positional_embedding_max_pos is None:
                audio_positional_embedding_max_pos = [20]
            self.audio_positional_embedding_max_pos = audio_positional_embedding_max_pos
            self.audio_num_attention_heads = audio_num_attention_heads
            self.audio_inner_dim = self.audio_num_attention_heads * audio_attention_head_dim
            self._init_audio(
                in_channels=audio_in_channels,
                out_channels=audio_out_channels,
                caption_channels=caption_channels,
                norm_eps=norm_eps,
                create_caption_projection=not caption_proj_before_connector,
            )

        if model_type.is_video_enabled() and model_type.is_audio_enabled():
            cross_pe_max_pos = max(self.positional_embedding_max_pos[0], self.audio_positional_embedding_max_pos[0])
            self.av_ca_timestep_scale_multiplier = av_ca_timestep_scale_multiplier
            self.audio_cross_attention_dim = audio_cross_attention_dim
            self._init_audio_video(num_scale_shift_values=4)

        self._init_preprocessors(cross_pe_max_pos)
        self._init_transformer_blocks(
            num_layers=num_layers,
            attention_head_dim=attention_head_dim if model_type.is_video_enabled() else 0,
            cross_attention_dim=cross_attention_dim,
            audio_attention_head_dim=audio_attention_head_dim if model_type.is_audio_enabled() else 0,
            audio_cross_attention_dim=audio_cross_attention_dim,
            norm_eps=norm_eps,
            use_distributed_attention=use_distributed_attention,
            quant_config=quant_config,
            prefix=prefix,
        )

    def _keyframes_embedding(self) -> torch.Tensor | None:
        """Resolve the optional parameter at call time, matching upstream."""
        return getattr(self, "keyframes_abs_pos_embedding", None)

    def _init_video(
        self,
        in_channels: int,
        out_channels: int,
        caption_channels: int,
        norm_eps: float,
        create_caption_projection: bool = True,
    ) -> None:
        self.patchify_proj = torch.nn.Linear(in_channels, self.inner_dim, bias=True)
        self.keyframes_abs_pos_embedding = (
            torch.nn.Parameter(torch.zeros(1, self.inner_dim)) if self.use_keyframes_abs_pos_embedding else None)
        self.adaln_single = AdaLayerNormSingle(
            self.inner_dim, embedding_coefficient=adaln_embedding_coefficient(self.cross_attention_adaln))
        # When caption_proj_before_connector is set the caption projection
        # lives in the text encoder, so it is omitted here (LTX-2.3 layout).
        if create_caption_projection:
            self.caption_projection = PixArtAlphaTextProjection(in_features=caption_channels,
                                                                hidden_size=self.inner_dim)
        self.prompt_adaln_single = (
            AdaLayerNormSingle(self.inner_dim, embedding_coefficient=2)
            if self.cross_attention_adaln and self.use_prompt_adaln_single else None)
        self.scale_shift_table = torch.nn.Parameter(torch.empty(2, self.inner_dim))
        self.norm_out = torch.nn.LayerNorm(self.inner_dim, elementwise_affine=False, eps=norm_eps)
        self.proj_out = torch.nn.Linear(self.inner_dim, out_channels)

    def _init_audio(
        self,
        in_channels: int,
        out_channels: int,
        caption_channels: int,
        norm_eps: float,
        create_caption_projection: bool = True,
    ) -> None:
        self.audio_patchify_proj = torch.nn.Linear(in_channels, self.audio_inner_dim, bias=True)
        self.audio_adaln_single = AdaLayerNormSingle(
            self.audio_inner_dim, embedding_coefficient=adaln_embedding_coefficient(self.cross_attention_adaln))
        if create_caption_projection:
            self.audio_caption_projection = PixArtAlphaTextProjection(in_features=caption_channels,
                                                                      hidden_size=self.audio_inner_dim)
        self.audio_prompt_adaln_single = (
            AdaLayerNormSingle(self.audio_inner_dim, embedding_coefficient=2)
            if self.cross_attention_adaln and self.use_prompt_adaln_single else None)
        self.audio_scale_shift_table = torch.nn.Parameter(torch.empty(2, self.audio_inner_dim))
        self.audio_norm_out = torch.nn.LayerNorm(self.audio_inner_dim, elementwise_affine=False, eps=norm_eps)
        self.audio_proj_out = torch.nn.Linear(self.audio_inner_dim, out_channels)

    def _init_audio_video(self, num_scale_shift_values: int) -> None:
        self.av_ca_video_scale_shift_adaln_single = AdaLayerNormSingle(self.inner_dim,
                                                                       embedding_coefficient=num_scale_shift_values)
        self.av_ca_audio_scale_shift_adaln_single = AdaLayerNormSingle(self.audio_inner_dim,
                                                                       embedding_coefficient=num_scale_shift_values)
        self.av_ca_a2v_gate_adaln_single = AdaLayerNormSingle(self.inner_dim, embedding_coefficient=1)
        self.av_ca_v2a_gate_adaln_single = AdaLayerNormSingle(self.audio_inner_dim, embedding_coefficient=1)

    def _init_preprocessors(self, cross_pe_max_pos: int | None = None) -> None:
        common = {
            "use_middle_indices_grid": self.use_middle_indices_grid,
            "timestep_scale_multiplier": self.timestep_scale_multiplier,
            "double_precision_rope": self.double_precision_rope,
            "positional_embedding_theta": self.positional_embedding_theta,
            "rope_type": self.rope_type,
        }
        preprocessor_cls = TransformerArgsPreprocessor
        video_cross, audio_cross = {}, {}
        if self.model_type.is_video_enabled() and self.model_type.is_audio_enabled():
            preprocessor_cls = MultiModalTransformerArgsPreprocessor
            common.update(cross_pe_max_pos=cross_pe_max_pos,
                          audio_cross_attention_dim=self.audio_cross_attention_dim,
                          av_ca_timestep_scale_multiplier=self.av_ca_timestep_scale_multiplier)
            video_cross = {
                "cross_scale_shift_adaln": self.av_ca_video_scale_shift_adaln_single,
                "cross_gate_adaln": self.av_ca_a2v_gate_adaln_single,
            }
            audio_cross = {
                "cross_scale_shift_adaln": self.av_ca_audio_scale_shift_adaln_single,
                "cross_gate_adaln": self.av_ca_v2a_gate_adaln_single,
            }
        if self.model_type.is_video_enabled():
            self.video_args_preprocessor = preprocessor_cls(
                patchify_proj=self.patchify_proj,
                adaln=self.adaln_single,
                caption_projection=getattr(self, "caption_projection", None),
                inner_dim=self.inner_dim,
                max_pos=self.positional_embedding_max_pos,
                num_attention_heads=self.num_attention_heads,
                prompt_adaln=self.prompt_adaln_single,
                keyframes_embedding_provider=self._keyframes_embedding,
                **video_cross,
                **common,
            )
        if self.model_type.is_audio_enabled():
            self.audio_args_preprocessor = preprocessor_cls(
                patchify_proj=self.audio_patchify_proj,
                adaln=self.audio_adaln_single,
                caption_projection=getattr(self, "audio_caption_projection", None),
                inner_dim=self.audio_inner_dim,
                max_pos=self.audio_positional_embedding_max_pos,
                num_attention_heads=self.audio_num_attention_heads,
                prompt_adaln=self.audio_prompt_adaln_single,
                **audio_cross,
                **common,
            )

    def _init_transformer_blocks(
        self,
        num_layers: int,
        attention_head_dim: int,
        cross_attention_dim: int,
        audio_attention_head_dim: int,
        audio_cross_attention_dim: int,
        norm_eps: float,
        use_distributed_attention: bool = False,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        video_config = (TransformerConfig(
            dim=self.inner_dim,
            heads=self.num_attention_heads,
            d_head=attention_head_dim,
            context_dim=cross_attention_dim,
            apply_gated_attention=self.apply_gated_attention,
            cross_attention_adaln=self.cross_attention_adaln,
            ff_bias=self.ff_bias,
        ) if self.model_type.is_video_enabled() else None)
        audio_config = (TransformerConfig(
            dim=self.audio_inner_dim,
            heads=self.audio_num_attention_heads,
            d_head=audio_attention_head_dim,
            context_dim=audio_cross_attention_dim,
            apply_gated_attention=self.apply_gated_attention,
            cross_attention_adaln=self.cross_attention_adaln,
            ff_bias=self.audio_ff_bias,
        ) if self.model_type.is_audio_enabled() else None)
        self.use_distributed_attention = use_distributed_attention
        self.transformer_blocks = torch.nn.ModuleList([
            BasicAVTransformerBlock(
                idx=idx,
                video=video_config,
                audio=audio_config,
                rope_type=self.rope_type,
                norm_eps=norm_eps,
                use_distributed_attention=use_distributed_attention,
                cross_attention_adaln=self.cross_attention_adaln,
                stg_block_idx=self.stg_block_idx,
                quant_config=quant_config,
                prefix=prefix,
            ) for idx in range(num_layers)
        ])

    def _process_transformer_blocks(
        self,
        video: TransformerArgs | None,
        audio: TransformerArgs | None,
        video_original_seq_len: int | None = None,
        audio_original_seq_len: int | None = None,
        skip_cross_modal_attn: bool = False,
        skip_video_self_attn_blocks: list[int] | None = None,
        skip_audio_self_attn_blocks: list[int] | None = None,
    ) -> tuple[TransformerArgs | None, TransformerArgs | None]:
        # Convert once so per-block membership checks stay O(1).
        skip_video = set(skip_video_self_attn_blocks or [])
        skip_audio = set(skip_audio_self_attn_blocks or [])

        for idx, block in enumerate(self.transformer_blocks):
            # Preserve the original STG block condition in eager code so it does not introduce a block index guard in the compiled forward
            is_stg_block = idx == block.stg_block_idx
            video, audio = block(
                video=video,
                audio=audio,
                video_original_seq_len=video_original_seq_len,
                audio_original_seq_len=audio_original_seq_len,
                skip_cross_modal_attn=skip_cross_modal_attn,
                skip_video_self_attn=is_stg_block and idx in skip_video,
                skip_audio_self_attn=is_stg_block and idx in skip_audio,
            )
        return video, audio

    def _process_output(
        self,
        scale_shift_table: torch.Tensor,
        norm_out: torch.nn.LayerNorm,
        proj_out: torch.nn.Linear,
        x: torch.Tensor,
        embedded_timestep: torch.Tensor,
    ) -> torch.Tensor:
        scale_shift_values = (scale_shift_table[None, None].to(device=x.device, dtype=x.dtype) +
                              embedded_timestep[:, :, None])
        shift, scale = scale_shift_values[:, :, 0], scale_shift_values[:, :, 1]
        return proj_out(norm_out(x) * (1 + scale) + shift)

    def forward(
        self,
        video: Modality | None,
        audio: Modality | None,
        video_original_seq_len: int | None = None,
        audio_original_seq_len: int | None = None,
        skip_cross_modal_attn: bool = False,
        skip_video_self_attn_blocks: list[int] | None = None,
        skip_audio_self_attn_blocks: list[int] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Forward pass through the LTX model.

        Args:
            video: Video modality input
            audio: Audio modality input
            video_original_seq_len: Original unpadded video sequence length
            audio_original_seq_len: Original unpadded audio sequence length
            skip_cross_modal_attn: If True, skip A2V and V2A cross-modal
                attention in all transformer blocks (modality-isolated
                CFG pass).
            skip_video_self_attn_blocks: Block indices where video
                self-attention is skipped (STG perturbed pass).
            skip_audio_self_attn_blocks: Block indices where audio
                self-attention is skipped (STG perturbed pass).
        """
        if not self.model_type.is_video_enabled() and video is not None:
            raise ValueError("Video is not enabled for this model")
        if not self.model_type.is_audio_enabled() and audio is not None:
            raise ValueError("Audio is not enabled for this model")

        video_args = self.video_args_preprocessor.prepare(video) if video is not None else None
        audio_args = self.audio_args_preprocessor.prepare(audio) if audio is not None else None
        video_out, audio_out = self._process_transformer_blocks(
            video_args,
            audio_args,
            video_original_seq_len=video_original_seq_len,
            audio_original_seq_len=audio_original_seq_len,
            skip_cross_modal_attn=skip_cross_modal_attn,
            skip_video_self_attn_blocks=skip_video_self_attn_blocks,
            skip_audio_self_attn_blocks=skip_audio_self_attn_blocks,
        )

        vx = (self._process_output(self.scale_shift_table, self.norm_out, self.proj_out, video_out.x,
                                   video_out.embedded_timestep) if video_out is not None else None)
        ax = (self._process_output(self.audio_scale_shift_table, self.audio_norm_out, self.audio_proj_out, audio_out.x,
                                   audio_out.embedded_timestep) if audio_out is not None else None)
        return vx, ax


# Arch config fields that LTXModel takes under the same name.
_LTX_MODEL_ARCH_FIELDS = (
    "num_attention_heads", "attention_head_dim", "in_channels", "out_channels", "num_layers", "cross_attention_dim",
    "norm_eps", "caption_channels", "positional_embedding_theta", "positional_embedding_max_pos",
    "timestep_scale_multiplier", "use_middle_indices_grid", "double_precision_rope", "audio_num_attention_heads",
    "audio_attention_head_dim", "audio_in_channels", "audio_out_channels", "audio_cross_attention_dim",
    "audio_positional_embedding_max_pos", "av_ca_timestep_scale_multiplier", "cross_attention_adaln",
    "use_prompt_adaln_single", "ff_bias", "audio_ff_bias", "use_keyframes_abs_pos_embedding",
    "caption_proj_before_connector", "apply_gated_attention", "stg_block_idx")


class LTX2Transformer3DModel(BaseDiT):
    """
    LTX-2 transformer using native FastVideo LTX-2 modules.
    """

    param_names_mapping = LTX2VideoConfig().param_names_mapping
    reverse_param_names_mapping = LTX2VideoConfig().reverse_param_names_mapping
    lora_param_names_mapping = LTX2VideoConfig().lora_param_names_mapping
    _fsdp_shard_conditions = LTX2VideoConfig()._fsdp_shard_conditions
    _compile_conditions = LTX2VideoConfig()._compile_conditions

    def __init__(self, config: LTX2VideoConfig, hf_config: dict[str, Any]):
        super().__init__(config=config, hf_config=hf_config)

        arch = config.arch_config

        # Get SP world size for distributed attention
        sp_world_size = get_sp_world_size()
        use_vsa_backend = effective_attention_backend(config) == AttentionBackendEnum.VIDEO_SPARSE_ATTN
        use_distributed_attention = sp_world_size > 1 or use_vsa_backend

        # Validate that attention heads are divisible by SP world size
        if sp_world_size > 1:
            assert arch.num_attention_heads % sp_world_size == 0, (
                f"The number of video attention heads ({arch.num_attention_heads}) "
                f"must be divisible by the sequence parallel size ({sp_world_size})")
            assert arch.audio_num_attention_heads % sp_world_size == 0, (
                f"The number of audio attention heads ({arch.audio_num_attention_heads}) "
                f"must be divisible by the sequence parallel size ({sp_world_size})")
            logger.info(f"LTX2 sequence parallelism enabled with SP world size {sp_world_size}")
        elif use_vsa_backend:
            logger.info("LTX2 VSA enabled with SP world size 1; using distributed "
                        "attention path for VSA compatibility")

        self.model = LTXModel(
            model_type=LTXModelType.AudioVideo,
            rope_type=LTXRopeType(arch.rope_type),
            use_distributed_attention=use_distributed_attention,
            quant_config=config.quant_config,
            prefix=config.prefix,
            **{name: getattr(arch, name)
               for name in _LTX_MODEL_ARCH_FIELDS},
        )

        self.patchifier = VideoLatentPatchifier(patch_size=arch.patch_size[1])
        self.audio_patchifier = AudioLatentPatchifier(
            patch_size=DEFAULT_LTX2_AUDIO_MEL_BINS,
            sample_rate=DEFAULT_LTX2_AUDIO_SAMPLE_RATE,
            hop_length=DEFAULT_LTX2_AUDIO_HOP_LENGTH,
            audio_latent_downsample_factor=DEFAULT_LTX2_AUDIO_DOWNSAMPLE,
            is_causal=True,
            shift=0,
        )

        self.hidden_size = arch.num_attention_heads * arch.attention_head_dim
        self.num_attention_heads = arch.num_attention_heads
        self.num_channels_latents = arch.num_channels_latents

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | list[torch.Tensor],
        timestep: torch.LongTensor,
        encoder_hidden_states_image: torch.Tensor | list[torch.Tensor] | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        guidance=None,
        audio_hidden_states: torch.Tensor | None = None,
        audio_encoder_hidden_states: torch.Tensor | None = None,
        audio_timestep: torch.Tensor | None = None,
        audio_encoder_attention_mask: torch.Tensor | None = None,
        video_sigma: torch.Tensor | None = None,
        audio_sigma: torch.Tensor | None = None,
        keyframes_mask: torch.Tensor | None = None,
        skip_cross_modal_attn: bool = False,
        skip_video_self_attn_blocks: list[int] | None = None,
        skip_audio_self_attn_blocks: list[int] | None = None,
        video_position_offset_sec: float = 0.0,
        **kwargs,
    ) -> torch.Tensor:
        if isinstance(encoder_hidden_states, list):
            encoder_hidden_states = encoder_hidden_states[0]
        # Get SP parameters
        sp_world_size = get_sp_world_size()

        # Get fps for position computation
        fps = None
        try:
            forward_ctx = get_forward_context()
        except AssertionError:
            forward_ctx = None
        if forward_ctx is not None and forward_ctx.forward_batch is not None:
            fps_value = forward_ctx.forward_batch.fps
            if isinstance(fps_value, list):
                fps_value = fps_value[0] if fps_value else None
            if fps_value is not None:
                fps = float(fps_value)

        # Patchify video latents
        video_shape = VideoLatentShape.from_torch_shape(hidden_states.shape)
        latents = self.patchifier.patchify(hidden_states)
        # LTX-2.3 cross-attention AdaLN consumes a per-sample sigma timestep.
        # When the denoising stage does not supply one (LTX-2.0, or any caller
        # that omits it) derive it from the video timestep. The downstream
        # ``prompt_adaln`` is None for LTX-2.0 so this value is ignored there.
        if video_sigma is None:
            video_sigma = timestep[:, 0] if timestep.ndim > 1 else timestep

        # Shard video latents and timestep across SP ranks
        video_original_seq_len = latents.shape[1]
        video_padded_seq_len = video_original_seq_len
        video_timestep = timestep
        if keyframes_mask is not None:
            if keyframes_mask.ndim != 3 or keyframes_mask.shape[-1] != 1:
                raise ValueError("keyframes_mask must contain patchified per-token markers with shape (B, T, 1)")
            if keyframes_mask.shape[:2] != latents.shape[:2]:
                raise ValueError(
                    "keyframes_mask batch/sequence dimensions must match the patchified video latents: "
                    f"mask={tuple(keyframes_mask.shape)}, latents={tuple(latents.shape)}")
            keyframes_mask = keyframes_mask.to(device=latents.device)
        if sp_world_size > 1:
            latents, video_original_seq_len = sequence_model_parallel_shard(latents, dim=1)
            # Shard timestep along sequence dimension (timestep has shape [batch, seq_len])
            video_timestep, _ = sequence_model_parallel_shard(timestep, dim=1)
            if keyframes_mask is not None:
                keyframes_mask, _ = sequence_model_parallel_shard(keyframes_mask, dim=1)
            video_padded_seq_len = latents.shape[1] * sp_world_size
        # Compute RoPE positions for the FULL sequence (before sharding)
        # This is necessary because sequence sharding may not align to frame boundaries.
        # The full RoPE will be passed to DistributedAttention which applies it after
        # the all-to-all (when each rank has the full sequence but subset of heads).
        positions = self.patchifier.get_patch_grid_bounds(video_shape, device=hidden_states.device)
        positions = _get_pixel_coords(positions, DEFAULT_LTX2_SCALE_FACTORS, fps=fps, causal_fix=True)
        if video_position_offset_sec:
            positions[:, 0, ...] = positions[:, 0, ...] + float(video_position_offset_sec)
        positions = positions.to(hidden_states.dtype)

        # Pad positions to match padded sequence length for SP cross-attention
        if sp_world_size > 1 and video_padded_seq_len > video_original_seq_len:
            padding_needed = video_padded_seq_len - video_original_seq_len
            last_pos = positions[:, :, -1:, :].expand(-1, -1, padding_needed, -1)
            positions = torch.cat([positions, last_pos], dim=2)

        video_modality = Modality(
            enabled=True,
            latent=latents,
            timesteps=video_timestep,
            positions=positions,
            context=encoder_hidden_states,
            context_mask=encoder_attention_mask,
            sigma=video_sigma,
            keyframes_mask=keyframes_mask,
        )

        # Process audio modality if provided
        audio_modality = None
        audio_shape = None
        audio_original_seq_len = 0

        if audio_hidden_states is not None and audio_encoder_hidden_states is not None and audio_timestep is not None:
            audio_shape = AudioLatentShape.from_torch_shape(audio_hidden_states.shape)
            audio_latents = self.audio_patchifier.patchify(audio_hidden_states)
            if audio_sigma is None:
                audio_sigma = (audio_timestep[:, 0] if audio_timestep.ndim > 1 else audio_timestep)

            # Shard audio latents and timestep across SP ranks
            audio_original_seq_len = audio_latents.shape[1]
            if sp_world_size > 1:
                audio_latents, audio_original_seq_len = sequence_model_parallel_shard(audio_latents, dim=1)
                audio_timestep, _ = sequence_model_parallel_shard(audio_timestep, dim=1)

            # Compute audio RoPE positions for the FULL sequence (before sharding)
            # Same as video: full RoPE is applied after all-to-all in DistributedAttention
            audio_positions = self.audio_patchifier.get_patch_grid_bounds(audio_shape,
                                                                          device=audio_hidden_states.device)

            audio_modality = Modality(
                enabled=True,
                latent=audio_latents,
                timesteps=audio_timestep,
                positions=audio_positions,
                context=audio_encoder_hidden_states,
                context_mask=audio_encoder_attention_mask,
                sigma=audio_sigma,
            )

        # Run transformer with original sequence lengths
        video_out, audio_out = self.model(
            video=video_modality,
            audio=audio_modality,
            video_original_seq_len=video_original_seq_len,
            audio_original_seq_len=audio_original_seq_len,
            skip_cross_modal_attn=skip_cross_modal_attn,
            skip_video_self_attn_blocks=skip_video_self_attn_blocks,
            skip_audio_self_attn_blocks=skip_audio_self_attn_blocks,
        )

        # Denoised prediction
        video_out = _to_denoised(latents, video_out, video_timestep)
        if audio_out is not None and audio_modality is not None:
            audio_out = _to_denoised(audio_modality.latent, audio_out, audio_modality.timesteps)

        # Gather and unpad
        if sp_world_size > 1:
            video_out = sequence_model_parallel_all_gather_with_unpad(video_out, video_original_seq_len, dim=1)
            if audio_out is not None:
                audio_out = sequence_model_parallel_all_gather_with_unpad(audio_out, audio_original_seq_len, dim=1)

        # Unpatchify
        video_out = self.patchifier.unpatchify(video_out, output_shape=video_shape)
        if audio_out is None or audio_shape is None:
            return video_out
        audio_out = self.audio_patchifier.unpatchify(audio_out, output_shape=audio_shape)
        return video_out, audio_out


# Entry point for model registry
EntryClass = LTX2Transformer3DModel
