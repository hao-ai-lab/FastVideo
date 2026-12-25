# SPDX-License-Identifier: Apache-2.0

import importlib
import sys
from collections.abc import Callable
from pathlib import Path

import torch

import fastvideo.envs as envs
from fastvideo.attention.backends.abstract import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
)
from fastvideo.logger import init_logger

logger = init_logger(__name__)

_project_root = Path(__file__).resolve().parents[3]
_kernel_root = _project_root / "fastvideo-kernel"
_kernel_python_root = _kernel_root / "python"
_attn_qat_infer: Callable[..., torch.Tensor] | None = None
_attn_qat_infer_import_attempted = False


def _ensure_kernel_paths() -> None:
    for path in map(str, (_project_root, _kernel_root, _kernel_python_root)):
        if path not in sys.path:
            sys.path.insert(0, path)


def _get_attn_qat_infer() -> Callable[..., torch.Tensor] | None:
    global _attn_qat_infer, _attn_qat_infer_import_attempted

    if not _attn_qat_infer_import_attempted:
        _attn_qat_infer_import_attempted = True
        # Prefer the in-repo kernel implementation during local development.
        _ensure_kernel_paths()
        try:
            _attn_qat_infer = importlib.import_module("attn_qat_infer").sageattn_blackwell
        except ImportError:
            _attn_qat_infer = None
    return _attn_qat_infer


# Consumer-Blackwell compute capabilities the modified SageAttention3 FP4
# kernel is compiled for (sm_120a / sm_121a -- see fastvideo-kernel/README.md).
_SUPPORTED_DEVICE_CAPABILITIES = frozenset({(12, 0), (12, 1)})

# Datacenter-Blackwell capabilities served by the FP4 FA4 kernel
# (flash-attention-fp4 @ fp4, sm_100a/sm_103a) through #1221's plumbing:
# per-16 block-scaled NVFP4 Q/K (E4M3 scale factors), BF16 P/V. This is a
# DIFFERENT quantization scheme from the sm_12x CUTLASS extension above --
# ATTN_QAT_TRAIN simulates the CUTLASS scheme, so sm_100/sm_103 deployment
# carries a train-sim mismatch that is measured (MS-SSIM gate), not assumed.
_FA4_FP4_CAPABILITIES = frozenset({(10, 0), (10, 3)})

# The fork is written against the cutlass-dsl 4.4 API surface; the validated
# (GB200-proven) install set below also needs nvidia-cutlass-dsl-libs-base==4.4.2,
# the fork on PYTHONPATH, CUTE_DSL_ENABLE_TVM_FFI=1, and FASTVIDEO_FA4=1 (the fork
# ships no compiled FA2, so dense attention paths need the FA4 opt-in). dsl 4.6-era
# installs fail at CuTe JIT trace (cute.make_fragment was removed at module level).
_FA4_INSTALL_HINT = ("install flash-attention-fp4 (branch fp4) from "
                     "https://github.com/hao-ai-lab/flash-attention-fp4 with "
                     "nvidia-cutlass-dsl==4.4.2, quack-kernels==0.4.1, "
                     "flashinfer-python==0.6.8 and FASTVIDEO_FA4=1; "
                     "see docs/inference/optimizations.md")

# PV-mode knob for the FA4-FP4 path (the "fa4_pv_mode" extra_impl_args key,
# consumed here and by FlashAttentionImpl). "bf16" keeps V in BF16 (default);
# "fp8" casts V to e4m3 before the kernel -- the fork's plain-fp8 PV contract:
# unscaled cast, no mSFV scale factors and no v_descale, BF16 output.
_FA4_PV_MODES = ("bf16", "fp8")


def _default_fa4_pv_mode() -> str:
    """User-reachable fallback: model code constructs attention with fixed literals, so kwargs alone have no user path."""
    return envs.FASTVIDEO_FA4_PV_MODE.get()


# Process-wide pv mode recorded at impl construction, for the receipt. None until
# an impl is constructed; the receipt then reads the env bridge (inside functions
# only, per docs/contributing/env_vars.md), so it stays correct for env-driven runs.
_configured_fa4_pv_mode: str | None = None


def _current_fa4_pv_mode() -> str:
    return _default_fa4_pv_mode() if _configured_fa4_pv_mode is None else _configured_fa4_pv_mode


def validate_fa4_pv_mode(mode: str) -> str:
    if mode not in _FA4_PV_MODES:
        raise ValueError(f"fa4_pv_mode must be one of {_FA4_PV_MODES}, got {mode!r}")
    return mode


def _resolve_fa4_pv_mode(extra_impl_args: dict) -> str:
    """Resolve, validate (at construction, so a typo never survives to the first forward) and record the fa4_pv_mode
    knob; shared by both FA4-FP4 consumers so their resolution cannot drift. Only an *unset* kwarg falls back to the
    env bridge, so an explicit falsy value is validated instead of being silently ignored."""
    global _configured_fa4_pv_mode
    mode = extra_impl_args.get("fa4_pv_mode")
    _configured_fa4_pv_mode = validate_fa4_pv_mode(_default_fa4_pv_mode() if mode is None else mode)
    return _configured_fa4_pv_mode


_fa4_fp4_import_ok: bool | None = None


def _fa4_fp4_available() -> bool:
    """FP4 FA4 kernel probe, cached. Reuses the guarded import chain in fastvideo.attention.utils.flash_attn_cute and
    requires the installed kernel to accept the NVFP4 scale-factor kwargs: upstream flash-attn-4 imports but rejects
    mSFQ/mSFK, so only the flash-attention-fp4 fork can serve this route."""
    global _fa4_fp4_import_ok
    if _fa4_fp4_import_ok is None:
        try:
            from fastvideo.attention.utils.flash_attn_cute import fp4_forward_available
            _fa4_fp4_import_ok = fp4_forward_available()
        except ImportError:
            _fa4_fp4_import_ok = False
    return _fa4_fp4_import_ok


def _active_capability() -> tuple[int, int] | None:
    if not torch.cuda.is_available():
        return None
    try:
        return tuple(torch.cuda.get_device_capability())
    except Exception:  # pragma: no cover - defensive: never break backend selection
        return None


def _resolved_kernel() -> str | None:
    """Which ATTN_QAT_INFER kernel serves the active device, or None.

    Single source of truth: extend the capability sets above, do not add equality checks elsewhere.
    """
    cap = _active_capability()
    if cap in _SUPPORTED_DEVICE_CAPABILITIES and _get_attn_qat_infer() is not None:
        return "cutlass_sm12x"
    if cap in _FA4_FP4_CAPABILITIES and _fa4_fp4_available():
        return "fa4_fp4"
    return None


def attn_qat_infer_receipt() -> str:
    """One-line receipt of the resolution decision (arch + kernel + quant knobs). pv_mode is the *last configured*
    fa4_pv_mode, process-wide rather than per layer; the dtype actually fed to the kernel is logged once on the first
    FA4 forward."""
    cap = _active_capability()
    arch = f"sm_{cap[0]}{cap[1]}" if cap is not None else "no-cuda"
    kernel = _resolved_kernel()
    if kernel == "cutlass_sm12x":
        return f"arch={arch} kernel=fastvideo-kernel-cutlass scheme=sage3-fp4-sm120"
    if kernel == "fa4_fp4":
        return (f"arch={arch} kernel=flash-attention-fp4 qk_mode=nvfp4(per-16-e4m3-sf) "
                f"pv_mode={_current_fa4_pv_mode()} train_sim_mismatch=measured")
    if cap in _FA4_FP4_CAPABILITIES:
        return f"arch={arch} kernel=none (no NVFP4 flash_attn.cute forward -- {_FA4_INSTALL_HINT})"
    return (f"arch={arch} kernel=none (supported: sm_120a/sm_121a via fastvideo-kernel build.sh; "
            "sm_100a/sm_103a via flash-attention-fp4)")


_FA4_ROUTE_OPS: tuple | None = None


def _import_fa4_route_ops() -> tuple:
    """Slow path (own function so tests pin it runs once per process)."""
    from fastvideo.attention.backends.flash_attn import _nvfp4_quantize_for_fa4
    from fastvideo.attention.utils.flash_attn_cute import flash_attn_fp4_func
    return (_nvfp4_quantize_for_fa4, flash_attn_fp4_func)


def _resolve_fa4_route_ops() -> tuple:
    # Lazy but memoized: per-forward resolution graph-breaks dynamo every
    # step and blocks fullgraph compilation of the NVFP4 path.
    global _FA4_ROUTE_OPS
    if _FA4_ROUTE_OPS is None:
        _FA4_ROUTE_OPS = _import_fa4_route_ops()
    return _FA4_ROUTE_OPS


_receipt_logged = False


def _log_receipt_once() -> None:
    # One line per process, not per layer.
    global _receipt_logged
    if not _receipt_logged:
        _receipt_logged = True
        logger.info("ATTN_QAT_INFER resolved: %s", attn_qat_infer_receipt())


_pv_dtype_logged = False


def _log_pv_dtype_once(dtype: torch.dtype) -> None:
    global _pv_dtype_logged
    if not _pv_dtype_logged:
        _pv_dtype_logged = True
        logger.info("ATTN_QAT_INFER FA4 first forward: observed V dtype=%s (configured pv_mode=%s)", dtype,
                    _current_fa4_pv_mode())


# Dynamo cannot trace `logging.Logger` methods (Unsupported -> graph break,
# which fullgraph=True rejects), and an is_compiling() guard would skip this
# line entirely on the compiled path -- the expected mode for this route.
# As a reorderable logging function the helper becomes a graph node instead.
torch._dynamo.config.reorderable_logging_functions.add(_log_pv_dtype_once)


def is_attn_qat_infer_available() -> bool:
    """True only when the active device has a built ATTN_QAT_INFER kernel.

    The import check alone is not sufficient: CUDA 13 wheel builds can carry the sm_12x extension on any host (e.g.
    H100, GB200), where the import succeeds and the first kernel call then fails instead of ever reaching the
    documented FlashAttention fallback in fastvideo.platforms.cuda.
    """
    return _resolved_kernel() is not None


class AttnQatInferBackend(AttentionBackend):

    accept_output_buffer: bool = True

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [64, 128]

    @staticmethod
    def get_name() -> str:
        return "ATTN_QAT_INFER"

    @staticmethod
    def get_impl_cls() -> type["AttnQatInferImpl"]:
        return AttnQatInferImpl

    @staticmethod
    def get_metadata_cls() -> type["AttentionMetadata"]:
        raise NotImplementedError

    @staticmethod
    def get_builder_cls() -> type["AttentionMetadataBuilder[AttentionMetadata]"]:
        raise NotImplementedError


class AttnQatInferImpl(AttentionImpl[AttentionMetadata]):

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        causal: bool,
        softmax_scale: float,
        num_kv_heads: int | None = None,
        prefix: str = "",
        **extra_impl_args,
    ) -> None:
        self.causal = causal
        self.softmax_scale = softmax_scale
        dropout_p = extra_impl_args.get("dropout_p", 0.0)
        if dropout_p > 0:
            raise NotImplementedError(f"attn_qat_infer does not support dropout (got dropout_p={dropout_p}). "
                                      "The QAT inference kernel applies no stochastic dropout.")
        self.fa4_pv_mode = _resolve_fa4_pv_mode(extra_impl_args)
        # Kernel resolution is per-forward: constructing an impl on a host
        # without the kernel must stay legal (the validation-swap test pins it).
        _log_receipt_once()

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        # Importability of the sm_12x extension is not enough: see is_attn_qat_infer_available.
        kernel = _resolved_kernel()
        if kernel == "fa4_fp4":
            return self._forward_fa4_fp4(query, key, value)
        if kernel is None:
            raise ImportError(f"attn_qat_infer is not available ({attn_qat_infer_receipt()}). "
                              "Please ensure an ATTN_QAT_INFER kernel is installed for this device.")

        attn_qat_infer = _get_attn_qat_infer()
        assert attn_qat_infer is not None  # kernel == "cutlass_sm12x" implies the import succeeded
        output = attn_qat_infer(
            query.transpose(1, 2).contiguous(),
            key.transpose(1, 2).contiguous(),
            value.transpose(1, 2).contiguous(),
            attn_mask=None,
            is_causal=self.causal,
            sm_scale=self.softmax_scale,
        )
        return output.transpose(1, 2).contiguous()

    def _forward_fa4_fp4(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """sm_100a/sm_103a path, mirroring FlashAttentionImpl._forward_nvfp4 (#1221). Inputs/outputs are
        (batch, seqlen, nheads, headdim); no transpose."""
        _nvfp4_quantize_for_fa4, flash_attn_fp4_func = _resolve_fa4_route_ops()
        q_fp4, q_sf = _nvfp4_quantize_for_fa4(query)
        k_fp4, k_sf = _nvfp4_quantize_for_fa4(key)

        # fp8 PV: unscaled e4m3 cast (no mSFV/v_descale); output stays BF16.
        if self.fa4_pv_mode == "fp8":
            value = value.to(torch.float8_e4m3fn)
        _log_pv_dtype_once(value.dtype)

        # FP4/SF buffers are padded to a 128 multiple; FA4 masks to the
        # original lengths so padding never biases the softmax.
        output = flash_attn_fp4_func(
            q_fp4[:, :query.shape[1]],
            k_fp4[:, :key.shape[1]],
            value,
            q_sf,
            k_sf,
            softmax_scale=self.softmax_scale,
            causal=self.causal,
        )
        return output[0] if isinstance(output, tuple) else output
