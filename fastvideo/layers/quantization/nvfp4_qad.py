# SPDX-License-Identifier: Apache-2.0
"""NVFP4 quantization-aware distillation (QAD) for the MiniMax-H3 DiT block linears.

``NVFP4QADLinearMethod`` replaces a ``ReplicatedLinear``'s ``quant_method``
in place, so parameter names, FSDP sharding and checkpoints are unchanged.
Its forward *is* the deployed NVFP4 GEMM, computed from the layer's current
(BF16-cast) master weight exactly as the packed export and
``NVFP4QuantizeMethod.apply`` compute it:

* weight: RTN NVFP4 with global scale ``448 * 6 / amax(W)`` (the converter's
  ``quantize_dense_linear``; ModelOpt max calibration gives the same codes);
* activation: per-16 E4M3 block scales under a global scale that is
  ``static`` (``448 * 6 / calibrated amax``, the FFN linears) or ``unit``
  (1.0, attention projections and VSA gates);
* GEMM: FlashInfer ``mm_fp4`` with ``alpha = (1 / weight_sf) / input_sf``.

With gradients enabled the forward runs inside a straight-through estimator
whose backward is full precision. ``enabled =
False`` delegates to the original method, so a disabled student is the
teacher bit for bit.
"""
from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

FP4_RANGE = 448.0 * 6.0
H3_BLOCK_LINEAR = re.compile(
    r"transformer_blocks\.(\d+)\.(attn\.to_q|attn\.to_k|attn\.to_v|attn\.to_out|attn\.to_gate_compress|ff\.fc_in|ff\.fc_out)$"
)
STATIC_SUFFIXES = ("ff.fc_in", "ff.fc_out")


def weight_global_sf(weight: torch.Tensor) -> torch.Tensor:
    """``448 * 6 / amax(|W|)`` in fp32, as the packed-export converter computes it.

    The max of a BF16 tensor is exact in BF16, so one BF16 reduction gives the converter's value
    (``weight.float().abs().nan_to_num().max()``) for finite weights without fp32 temporaries.
    """
    return FP4_RANGE / torch.nan_to_num(weight.abs().amax().float()).clamp(min=1e-12)


def nvfp4_gemm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None,
               input_global_sf: torch.Tensor) -> torch.Tensor:
    from fastvideo.layers.quantization.nvfp4_config import _mm_fp4, _mm_fp4_backend, _nvfp4_quantize, _require_flashinfer

    sf_layout, _, _ = _require_flashinfer()
    layout = sf_layout.layout_128x4
    w_bf16 = weight.to(torch.bfloat16).contiguous()
    w_sf = weight_global_sf(w_bf16)
    w_q, w_scale = _nvfp4_quantize(w_bf16, w_sf, sfLayout=layout, do_shuffle=False)

    orig_shape = x.shape
    x_bf16 = x.to(torch.bfloat16).reshape(-1, orig_shape[-1]).contiguous()
    x_q, x_scale = _nvfp4_quantize(x_bf16, input_global_sf, sfLayout=layout, do_shuffle=False)

    y = _mm_fp4(x_q,
                w_q.T,
                x_scale,
                w_scale.T, (1.0 / w_sf) / input_global_sf,
                torch.bfloat16,
                None,
                backend=_mm_fp4_backend())
    if bias is not None:
        y = y + bias.to(y.dtype)
    return y.view(*orig_shape[:-1], w_bf16.shape[0])


class _NVFP4STE(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, weight, bias, input_global_sf):  # type: ignore[override]
        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        return nvfp4_gemm(x, weight, bias, input_global_sf)

    @staticmethod
    def backward(ctx, grad_out):  # type: ignore[override]
        x, weight = ctx.saved_tensors
        g2d = grad_out.reshape(-1, grad_out.shape[-1])
        grad_x = (g2d @ weight.to(g2d.dtype)).reshape(x.shape).to(x.dtype)
        grad_w = (g2d.t() @ x.reshape(-1, x.shape[-1]).to(g2d.dtype)).to(weight.dtype)
        return grad_x, grad_w, (g2d.sum(dim=0) if ctx.has_bias else None), None


class NVFP4QADLinearMethod:

    def __init__(self,
                 original: Any,
                 prefix: str,
                 act_scale: str,
                 input_amax: float | None = None,
                 allow_uncalibrated: bool = False) -> None:
        if act_scale not in ("static", "unit"):
            raise ValueError(f"act_scale must be 'static' or 'unit', got {act_scale!r}")
        if act_scale == "static" and not allow_uncalibrated and (input_amax is None or not input_amax > 0):
            raise ValueError(f"{prefix}: a static activation scale needs a positive calibrated amax")
        self.original = original
        self.prefix = prefix
        self.act_scale = act_scale
        self.input_amax: float | None = None if input_amax is None else float(input_amax)
        self.enabled = True
        # Calibration: run the original (dense) path and fold each input's abs-max into ``observed_amax``.
        self.calibrating = False
        self.observed_amax: torch.Tensor | None = None
        self._sf: dict[torch.device, torch.Tensor] = {}

    def set_input_amax(self, amax: float) -> None:
        if not amax > 0:
            raise ValueError(f"{self.prefix}: calibrated amax must be positive, got {amax}")
        self.input_amax = float(amax)
        self._sf.clear()

    def input_global_sf(self, device: torch.device) -> torch.Tensor:
        if self.act_scale == "static" and self.input_amax is None:
            raise RuntimeError(f"{self.prefix}: static activation scale used before calibration")
        cached = self._sf.get(device)
        if cached is None:
            val = 1.0 if self.act_scale == "unit" else FP4_RANGE / max(self.input_amax or 0.0, 1e-12)
            cached = self._sf[device] = torch.tensor(val, dtype=torch.float32, device=device)
        return cached

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        if self.calibrating:
            cur = x.detach().abs().amax().float()
            self.observed_amax = cur if self.observed_amax is None else torch.maximum(self.observed_amax, cur)
            return self.original.apply(layer, x, bias)
        if not self.enabled:
            return self.original.apply(layer, x, bias)
        sf = self.input_global_sf(x.device)
        if torch.is_grad_enabled() and (layer.weight.requires_grad or x.requires_grad):
            return _NVFP4STE.apply(x, layer.weight, bias, sf)
        return nvfp4_gemm(x, layer.weight, bias, sf)

    def __getattr__(self, name: str) -> Any:
        # Callers probe optional quant-method hooks (e.g. wants_prequantized_input); fall back to the original.
        # Before __init__ (copy.deepcopy, unpickling) there is no original: AttributeError keeps hasattr working.
        if "original" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.__dict__["original"], name)


@dataclass(frozen=True)
class NVFP4QADPlan:
    quantize_attention: bool = True
    quantize_gate: bool = True
    quantize_ffn: bool = True
    skip_blocks: tuple[int, ...] = ()


def load_amax_table(path: str | Path) -> dict[str, float]:
    """``FASTVIDEO_NVFP4_ACT_AMAX``-format JSON (``b<block>.<sub>`` or full prefix -> amax or {"all": amax})."""
    return {k: float(v["all"] if isinstance(v, dict) else v) for k, v in json.loads(Path(path).read_text()).items()}


def _amax_for(table: dict[str, float], name: str, block: str, sub: str) -> float | None:
    for cand in (name, f"b{block}.{sub}", f"transformer_blocks.{block}.{sub}"):
        if cand in table:
            return table[cand]
    return None


def _plan_includes(plan: NVFP4QADPlan, sub: str) -> bool:
    if sub.startswith("ff."):
        return plan.quantize_ffn
    if sub == "attn.to_gate_compress":
        return plan.quantize_gate
    return plan.quantize_attention if sub.startswith("attn.to_") else True


def install_nvfp4_qad(transformer: torch.nn.Module,
                      amax_table: dict[str, float] | None,
                      plan: NVFP4QADPlan,
                      allow_uncalibrated: bool = False) -> dict[str, NVFP4QADLinearMethod]:
    """Install QAD methods on the selected block linears; returns them by module name.

    FFN linears take ``static`` scales from ``amax_table`` (required unless
    ``allow_uncalibrated``, which leaves them for ``calibrate``); attention
    projections and gates use the unit scale, as the deployed export does.
    """
    lookup = amax_table or {}
    installed: dict[str, NVFP4QADLinearMethod] = {}
    for raw_name, mod in transformer.named_modules():
        # Activation checkpointing wraps blocks; key everything by the checkpoint (unwrapped) name.
        name = raw_name.replace("_checkpoint_wrapped_module.", "")
        match = H3_BLOCK_LINEAR.search(name)
        if match is None or not hasattr(mod, "quant_method"):
            continue
        block, sub = match.group(1), match.group(2)
        if int(block) in plan.skip_blocks or not _plan_includes(plan, sub):
            continue
        base = mod.quant_method.original if isinstance(mod.quant_method, NVFP4QADLinearMethod) else mod.quant_method
        if sub in STATIC_SUFFIXES:
            amax = _amax_for(lookup, name, block, sub)
            if amax is None and not allow_uncalibrated:
                raise KeyError(f"no calibrated input amax for {name} (key b{block}.{sub}); run Stage A calibration")
            method = NVFP4QADLinearMethod(base, name, "static", amax, allow_uncalibrated=allow_uncalibrated)
        else:
            method = NVFP4QADLinearMethod(base, name, "unit")
        mod.quant_method = method
        installed[name] = method
    if not installed:
        raise ValueError("no MiniMax-H3 block linears matched; is this a MiniMax-H3 transformer?")
    return installed


@contextlib.contextmanager
def calibrating(methods: dict[str, NVFP4QADLinearMethod]) -> Iterator[None]:
    """Max-calibrate the static linears that have no amax yet (dense forwards while active).

    On exit the observed maxima are all-reduced (MAX) over the default process
    group, so every rank, including each sequence-parallel shard, agrees.
    """
    targets = {k: m for k, m in methods.items() if m.act_scale == "static" and m.input_amax is None}
    for m in targets.values():
        m.calibrating, m.observed_amax = True, None
    try:
        yield
    finally:
        for m in targets.values():
            m.calibrating = False
    if not targets:
        return
    ordered = sorted(targets)
    fallback_dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None
    dev = next((m.observed_amax.device for m in targets.values() if m.observed_amax is not None), fallback_dev)
    buf = torch.stack([(targets[k].observed_amax if targets[k].observed_amax is not None else torch.zeros(
        (), device=dev)).float() for k in ordered])
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(buf, op=torch.distributed.ReduceOp.MAX)
    for k, val in zip(ordered, buf.tolist(), strict=True):
        if not val > 0:
            raise RuntimeError(f"{k} saw no activations during calibration")
        targets[k].set_input_amax(val)


def set_nvfp4_qad_enabled(methods: dict[str, NVFP4QADLinearMethod], enabled: bool) -> None:
    for m in methods.values():
        m.enabled = enabled


def nvfp4_qad_export_scales(methods: dict[str, NVFP4QADLinearMethod]) -> dict[str, float]:
    """The static FFN amax values the export must carry (``--act-amax`` input of the packed converter)."""
    out: dict[str, float] = {}
    for name, m in methods.items():
        match = H3_BLOCK_LINEAR.search(name)
        if m.act_scale == "static" and match is not None:
            out[f"b{match.group(1)}.{match.group(2)}"] = float(m.input_amax or 0.0)
    return out


__all__ = [
    "NVFP4QADLinearMethod",
    "NVFP4QADPlan",
    "calibrating",
    "install_nvfp4_qad",
    "load_amax_table",
    "nvfp4_gemm",
    "nvfp4_qad_export_scales",
    "set_nvfp4_qad_enabled",
    "weight_global_sf",
]
