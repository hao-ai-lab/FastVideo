# SPDX-License-Identifier: Apache-2.0
"""Comfy ``int8_tensorwise`` + ConvRot overlay for the MiniMax-H3 video VAE decoder.

The export stores the ViT decoder's transformer linears as signed int8 with per-output channel scales and a JSON
``comfy_quant`` marker, ``{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}``. Weights were
rotated offline by a normalized regular Hadamard; inference rotates activations with the same matrix, row-quantizes
them, then runs int8 GEMM.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file

import fastvideo.envs as envs

from fastvideo.logger import init_logger

logger = init_logger(__name__)

INT8_CONVROT_FILENAME = "minimax_h3_video_vae_int8_convrot.safetensors"
_COM_FY_QUANT_SUFFIX = ".comfy_quant"
_DEFAULT_GROUP_SIZE = 256

_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def regular_hadamard(size: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Normalized regular Hadamard of order ``4**k`` (ConvRot Theorem 3.3)."""
    cache_key = (size, str(device), dtype)
    if cache_key in _HADAMARD_CACHE:
        return _HADAMARD_CACHE[cache_key]
    if size < 4 or (size & (size - 1)) != 0 or math.log(size, 4) % 1:
        raise ValueError(f"Regular Hadamard size must be a power of 4, got {size}")
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=dtype, device=device)
    hadamard = h4
    while hadamard.shape[0] < size:
        hadamard = torch.kron(hadamard, h4)
    _HADAMARD_CACHE[cache_key] = hadamard / math.sqrt(size)
    return _HADAMARD_CACHE[cache_key]


def rotate_activation(x: torch.Tensor, group_size: int) -> torch.Tensor:
    features = x.shape[-1]
    if features % group_size:
        raise ValueError(f"features {features} are not divisible by convrot group_size {group_size}")
    hadamard = regular_hadamard(group_size, device=x.device, dtype=x.dtype)
    return torch.matmul(x.reshape(*x.shape[:-1], features // group_size, group_size), hadamard).reshape(x.shape)


def parse_comfy_quant_marker(blob: torch.Tensor) -> dict[str, Any]:
    """Decode the uint8 JSON marker Comfy stores next to each quantized linear."""
    raw = bytes(blob.detach().cpu().contiguous().view(torch.uint8).numpy()).split(b"\x00", 1)[0]
    marker = json.loads(raw.decode("utf-8"))
    if not isinstance(marker, dict):
        raise ValueError("comfy_quant marker must be a JSON object")
    return marker


class Int8ConvRotLinear(nn.Module):
    """W8A8 linear matching Comfy ``int8_tensorwise`` (+ optional ConvRot)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool,
        convrot: bool,
        group_size: int,
    ) -> None:
        super().__init__()
        if convrot and in_features % group_size != 0:
            raise ValueError(
                f"ConvRot weights were rotated with group_size {group_size}, "
                f"but in_features {in_features} is not divisible by that group"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.convrot = convrot
        self.group_size = group_size
        self._transpose_view = envs.FASTVIDEO_H3_VAE_INT8_TRANSPOSE_VIEW.get()
        self._fused_dequant = envs.FASTVIDEO_H3_VAE_INT8_FUSED_DEQUANT.get()
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.int8))
        self.register_buffer("weight_scale", torch.empty(out_features, 1, dtype=torch.float32))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @staticmethod
    def _dequant_int8_gemm(
        acc: torch.Tensor,
        x_scale: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> torch.Tensor:
        # int32 acc is ~K·127² and overflows fp16 before 1/127 scales land.
        return acc.float() * x_scale.float() * weight_scale.t().float()

    def _rotated_rows(self, x: torch.Tensor) -> torch.Tensor:
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        return rotate_activation(x_2d, self.group_size) if self.convrot else x_2d

    def quantize_input(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_2d = self._rotated_rows(x)
        x_scale = x_2d.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30) / 127.0
        x_q = (x_2d / x_scale).round().clamp(-128, 127).to(torch.int8)
        # CUDA ``torch._int_mm`` needs more than 16 rows.
        if (pad := 17 - x_q.shape[0]) > 0:
            x_q, x_scale = F.pad(x_q, (0, 0, 0, pad)), F.pad(x_scale, (0, 0, 0, pad))
        return x_q, x_scale

    def forward_quantized(self, x_q: torch.Tensor, x_scale: torch.Tensor,
                          original_shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        rows = math.prod(original_shape[:-1])
        weight = self.weight.t()
        if not self._transpose_view:
            weight = weight.contiguous()
        acc = torch._int_mm(x_q, weight)[:rows]
        if self._fused_dequant and not torch.is_grad_enabled() and not torch.compiler.is_compiling():
            from fastvideo.models.vaes.minimax_h3_int8_kernels import fused_int8_dequant_bias
            return fused_int8_dequant_bias(acc, x_scale[:rows], self.weight_scale, self.bias, dtype).view(
                *original_shape[:-1], self.out_features)
        out = self._dequant_int8_gemm(acc, x_scale[:rows], self.weight_scale)
        if self.bias is not None:
            out = out + self.bias.float()
        return out.to(dtype=dtype).view(*original_shape[:-1], self.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type == "cuda" and x.shape[-1] % 8 == 0:
            return self.forward_quantized(*self.quantize_input(x), x.shape, x.dtype)
        out = F.linear(self._rotated_rows(x).float(), self.weight.float() * self.weight_scale.float())
        if self.bias is not None:
            out = out + self.bias.float()
        return out.to(dtype=x.dtype).view(*x.shape[:-1], self.out_features)


def shared_int8_projections(layers: tuple[nn.Module, ...], x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Reuse identical ConvRot/row quantization while retaining each projection's INT8 GEMM."""
    first = layers[0]
    if not (x.is_cuda and x.shape[-1] % 8 == 0 and all(isinstance(layer, Int8ConvRotLinear) for layer in layers)
            and all((layer.in_features, layer.convrot, layer.group_size)
                    == (first.in_features, first.convrot, first.group_size) for layer in layers)):
        return tuple(layer(x) for layer in layers)
    x_q, x_scale = first.quantize_input(x)
    return tuple(layer.forward_quantized(x_q, x_scale, x.shape, x.dtype) for layer in layers)


def _int8_linear_from_tensors(
    weight: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
    marker: dict[str, Any],
) -> Int8ConvRotLinear:
    if weight.dtype != torch.int8:
        raise ValueError(f"expected int8 weight, got {weight.dtype}")
    if scale.ndim == 1:
        scale = scale.unsqueeze(1)
    convrot = bool(marker.get("convrot", False))
    group_size = int(marker.get("convrot_groupsize", _DEFAULT_GROUP_SIZE)) if convrot else _DEFAULT_GROUP_SIZE
    if marker.get("format") not in (None, "int8_tensorwise"):
        raise ValueError(f"unsupported comfy_quant format {marker.get('format')!r}")
    layer = Int8ConvRotLinear(weight.shape[1], weight.shape[0], bias=bias is not None, convrot=convrot,
                              group_size=group_size)
    layer.weight.copy_(weight)
    layer.weight_scale.copy_(scale.to(torch.float32))
    if bias is not None:
        layer.bias.data.copy_(bias)
    return layer


def _split_qkv(
    weight: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
    marker: dict[str, Any],
    *,
    heads: int,
    dim_head: int,
) -> tuple[Int8ConvRotLinear, Int8ConvRotLinear, Int8ConvRotLinear]:
    """Undo Comfy fused QKV: per-head ``[q, k, v]`` then stacked heads."""
    expected = heads * 3 * dim_head
    if weight.shape[0] != expected:
        raise ValueError(f"fused to_qkv out_features {weight.shape[0]} != heads*3*dim_head {expected}")
    if scale.ndim == 1:
        scale = scale.unsqueeze(1)
    in_features = weight.shape[1]
    pieces = [
        _int8_linear_from_tensors(
            weight.view(heads, 3, dim_head, in_features)[:, index].reshape(heads * dim_head, in_features),
            scale.view(heads, 3, dim_head, 1)[:, index].reshape(heads * dim_head, 1),
            None if bias is None else bias.view(heads, 3, dim_head)[:, index].reshape(heads * dim_head),
            marker,
        ) for index in range(3)
    ]
    return pieces[0], pieces[1], pieces[2]


def _swap_swiglu_halves(tensor: torch.Tensor) -> torch.Tensor:
    """Comfy ``[gate; value]`` → FastVideo ``[value; gate]`` along out_features."""
    if tensor.shape[0] % 2:
        raise ValueError(f"SwiGLU packed rows {tensor.shape[0]} are not even")
    half = tensor.shape[0] // 2
    return torch.cat([tensor[half:], tensor[:half]], dim=0)


def overlay_minimax_h3_int8_convrot_decoder(vae: nn.Module, checkpoint_path: str | Path) -> int:
    """Swap H3 VAE decoder transformer linears for Comfy int8-convrot weights.

    Dense decoder tensors that the export still stores in float (embed, norms,
    scales, ``proj_out``) are copied onto the matching FastVideo modules.
    Returns the number of quantized linears installed.
    """
    path = Path(checkpoint_path)
    tensors = safetensors_load_file(str(path))
    decoder = getattr(vae, "decoder", None)
    if decoder is None:
        raise ValueError("MiniMax-H3 VAE overlay expected a `.decoder` module")

    def copy_dense(module: nn.Module, name: str, key: str) -> None:
        if key in tensors:
            parent, _, leaf = name.rpartition(".")
            getattr(module.get_submodule(parent), leaf).data.copy_(tensors[key])

    if "decoder.x_embedder.weight" in tensors and hasattr(decoder, "proj_in"):
        decoder.proj_in.weight.data.copy_(tensors["decoder.x_embedder.weight"])
        if decoder.proj_in.bias is not None and "decoder.x_embedder.bias" in tensors:
            decoder.proj_in.bias.data.copy_(tensors["decoder.x_embedder.bias"])
    for name in (
            "decoder.register_tokens",
            "decoder.norm_out.weight",
            "decoder.norm_out.bias",
            "decoder.proj_out.weight",
            "decoder.proj_out.bias",
    ):
        copy_dense(decoder, name.removeprefix("decoder."), name)

    def packed(name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, dict[str, Any]]:
        marker = parse_comfy_quant_marker(tensors[f"{name}{_COM_FY_QUANT_SUFFIX}"])
        return tensors[f"{name}.weight"], tensors[f"{name}.weight_scale"], tensors.get(f"{name}.bias"), marker

    quantized = 0
    for index, block in enumerate(decoder.transformer_blocks):
        prefix = f"decoder.transformer_blocks.{index}"
        attn, ff = block.attn, block.ff
        attn.to_q, attn.to_k, attn.to_v = _split_qkv(*packed(f"{prefix}.attn.to_qkv"),
                                                     heads=int(attn.heads),
                                                     dim_head=int(attn.dim_head))
        attn.to_out[0] = _int8_linear_from_tensors(*packed(f"{prefix}.attn.to_out"))
        *w1, w1_marker = packed(f"{prefix}.ff.w1")
        w1 = [None if tensor is None else _swap_swiglu_halves(tensor) for tensor in w1]
        ff.net[0].proj = _int8_linear_from_tensors(*w1, w1_marker)
        ff.net[2] = _int8_linear_from_tensors(*packed(f"{prefix}.ff.w2"))
        quantized += 6
        for dense_name in ("norm1.weight", "norm2.weight", "scale1", "scale2"):
            copy_dense(block, dense_name, f"{prefix}.{dense_name}")

    decoder.to(next(vae.parameters()).device)
    logger.info("Overlaid MiniMax-H3 int8-convrot VAE decoder: %s linears from %s", quantized, path)
    return quantized


def is_int8_convrot_vae_path(path: str | Path) -> bool:
    return any("int8_convrot" in os.path.basename(name) for name in (str(path), os.path.realpath(str(path))))


def dense_vae_safetensors(paths: list[str]) -> list[str]:
    """Drop the ConvRot overlay so it is not loaded as a dense VAE shard."""
    return [path for path in paths if not is_int8_convrot_vae_path(path)]


def find_int8_convrot_vae_path(model_path: str | Path) -> Path | None:
    candidate = Path(model_path) / INT8_CONVROT_FILENAME
    return candidate if candidate.is_file() else None


def int8_convrot_overlay_to_apply(model_path: str | Path) -> Path | None:
    """The ConvRot overlay shipped in ``model_path``, unless ``FASTVIDEO_H3_VAE_INT8_OVERLAY=0`` skips it."""
    path = find_int8_convrot_vae_path(model_path)
    if path is not None and not envs.FASTVIDEO_H3_VAE_INT8_OVERLAY.get():
        logger.info("Skipping MiniMax-H3 INT8 ConvRot VAE overlay %s (FASTVIDEO_H3_VAE_INT8_OVERLAY=0); "
                    "decoding with the dense weights", path)
        return None
    return path
