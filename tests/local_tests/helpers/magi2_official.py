# SPDX-License-Identifier: Apache-2.0
"""Import the official MAGI-2 Preview code in-process for parity tests.

The official checkout (SandAI-org/MAGI-2-preview @ 073c84f2) hard-imports
packages that cannot run here:

* ``flash_attn_interface`` (FA3) and ``magi_attn_extensions`` are Hopper
  (sm90) builds; this machine is Blackwell.
* ``magi_compiler`` only compiles and registers custom ops.
* ``pydantic_settings`` / ``unfoldNd`` are absent from the FastVideo env.

``install_stubs`` replaces them before the import. The FA3 stub computes
attention with an explicit fp32 softmax (``attention_mode="math"``) so tiny
parity tests compare against arithmetic that shares no kernel with the
FastVideo port. Full-size runs cannot afford the ``L x L`` score matrix and
switch to ``attention_mode="sdpa"``, which reuses the fused SDPA kernels the
port uses; attention is then not an independent boundary in those runs.

The MoE Triton kernel, routing, mHC and everything else stay the official
code. Set ``MAGI2_MHC_BACKEND=torch`` to use the official torch mHC path
instead of its Triton kernels.

Use::

    from tests.local_tests.helpers.magi2_official import import_official
    official = import_official()      # module inference.model.magi2_preview
"""

from __future__ import annotations

import importlib
import os
import sys
import types
from pathlib import Path

import torch

DEFAULT_OFFICIAL_DIR = Path(__file__).resolve().parents[4] / "magi2-official"
OFFICIAL_REVISION = "073c84f2102ec3c9287623113a103c14402770ad"

_ATTENTION_MODE = {"mode": "math"}


def official_dir() -> Path:
    return Path(os.environ.get("MAGI2_OFFICIAL_REF_DIR", str(DEFAULT_OFFICIAL_DIR)))


def set_attention_mode(mode: str) -> None:
    if mode not in ("math", "sdpa"):
        raise ValueError(mode)
    _ATTENTION_MODE["mode"] = mode


def _segment_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                       scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``[L, H, D]`` -> ``(out [L, H, D] bf16, lse [H, L] fp32)``."""
    if _ATTENTION_MODE["mode"] == "sdpa":
        from fastvideo.models.dits.magi2.attention import _attention_with_lse
        out, lse = _attention_with_lse(q.transpose(0, 1).contiguous(),
                                       k.transpose(0, 1).contiguous(),
                                       v.transpose(0, 1).contiguous(), scale)
        return out, lse.transpose(0, 1)
    scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * scale
    lse = torch.logsumexp(scores, dim=-1)
    out = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v.float())
    return out.to(q.dtype), lse


def _fa3_fwd(q, k, v, k_new, v_new, qv, out, cu_seqlens_q, cu_seqlens_k, *args):
    """Stand-in for ``flash_attn_3_cuda.fwd`` (varlen, non-causal, no softcap)."""
    del k_new, v_new, qv, out
    # Positional layout after cu_seqlens_k: ..., softmax_scale at 14, causal at 15.
    softmax_scale = args[14]
    causal = args[15]
    assert not causal
    bounds = cu_seqlens_q.tolist()
    outs, lses = [], []
    for start, end in zip(bounds[:-1], bounds[1:]):
        if end == start:
            continue
        o, lse = _segment_attention(q[start:end], k[start:end], v[start:end], softmax_scale)
        outs.append(o)
        lses.append(lse)
    return torch.cat(outs, dim=0), torch.cat(lses, dim=1)


def _correct_out_lse_with_sink(out: torch.Tensor, lse: torch.Tensor, sink: torch.Tensor | None,
                               sink_layout: str) -> tuple[torch.Tensor, torch.Tensor]:
    """MagiAttention@2c641357 ``correct_attn_out_lse_with_sink`` for ``sh``."""
    if sink is None:
        return out, lse
    assert sink_layout == "sh"
    lse_sh = lse.transpose(0, 1)  # [s, h]
    lse_sink = torch.logsumexp(sink.float(), dim=0, keepdim=True).repeat(lse_sh.size(0), 1)
    corr = torch.logaddexp(lse_sh, lse_sink)
    w = torch.exp(lse_sh - corr).unsqueeze(-1)
    out = out.mul_(w)
    return out, corr.transpose(0, 1).contiguous()


def install_stubs() -> None:
    if "magi_compiler" not in sys.modules:
        compiler = types.ModuleType("magi_compiler")

        def magi_compile(*args, **kwargs):
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return args[0]
            return lambda obj: obj

        def magi_register_custom_op(*args, **kwargs):
            return lambda fn: fn

        compiler.magi_compile = magi_compile
        compiler.magi_register_custom_op = magi_register_custom_op
        sys.modules["magi_compiler"] = compiler

    if "flash_attn_interface" not in sys.modules:
        fa = types.ModuleType("flash_attn_interface")
        fa.flash_attn_3_cuda = types.SimpleNamespace(fwd=_fa3_fwd)
        sys.modules["flash_attn_interface"] = fa

    if "magi_attn_extensions" not in sys.modules:
        ext = types.ModuleType("magi_attn_extensions")
        sink_mod = types.ModuleType("magi_attn_extensions.fa3_interface_with_sink")

        class FA3VarlenFuncWithSink:
            correct_out_lse_with_sink = staticmethod(_correct_out_lse_with_sink)

        def _unsupported(*args, **kwargs):
            raise NotImplementedError("only the varlen inference path is stubbed")

        sink_mod.FA3VarlenFuncWithSink = FA3VarlenFuncWithSink
        sink_mod.fa3_func_with_sink = _unsupported
        sink_mod.fa3_varlen_func_with_sink = _unsupported
        ext.fa3_interface_with_sink = sink_mod
        sys.modules["magi_attn_extensions"] = ext
        sys.modules["magi_attn_extensions.fa3_interface_with_sink"] = sink_mod

    if "pydantic_settings" not in sys.modules:
        import pydantic
        settings = types.ModuleType("pydantic_settings")
        settings.BaseSettings = pydantic.BaseModel
        settings.SettingsConfigDict = dict
        sys.modules["pydantic_settings"] = settings

    if "unfoldNd" not in sys.modules:
        unfold = types.ModuleType("unfoldNd")

        class UnfoldNd(torch.nn.Module):

            def __init__(self, kernel_size, stride) -> None:
                super().__init__()
                if tuple(kernel_size) != (1, 1, 1) or tuple(stride) != (1, 1, 1):
                    raise NotImplementedError("stub UnfoldNd supports patch size 1 only")

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.flatten(2)

        unfold.UnfoldNd = UnfoldNd
        sys.modules["unfoldNd"] = unfold


_STUB_NAMES = ("magi_compiler", "flash_attn_interface", "magi_attn_extensions",
               "magi_attn_extensions.fa3_interface_with_sink", "pydantic_settings", "unfoldNd")
_DEFAULT_MODULES = ("inference.model.magi2_preview", "inference.common.magi2_config",
                    "inference.pipeline.preview_data_proxy", "inference.pipeline.sampler",
                    "inference.model.qwen35", "inference.model.sa_audio_vae")


def import_official(module: str = "inference.model.magi2_preview"):
    """Import official modules with the stubs present only during the import.

    The stubs are removed afterwards because other libraries probe for
    ``flash_attn_interface`` with ``importlib.util.find_spec`` and must not
    see a fake FA3. Every official module a test needs is imported in the
    same window (see ``_DEFAULT_MODULES``).
    """
    root = official_dir()
    if not (root / "inference").is_dir():
        raise FileNotFoundError(f"MAGI-2 official checkout not found at {root}; set MAGI2_OFFICIAL_REF_DIR "
                                f"(revision {OFFICIAL_REVISION}).")
    if module in sys.modules:
        return sys.modules[module]
    # Import FastVideo (and through it transformers) before any stub exists.
    import fastvideo.models.dits.magi2  # noqa: F401
    preexisting = {name for name in _STUB_NAMES if name in sys.modules}
    install_stubs()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        for name in dict.fromkeys((*_DEFAULT_MODULES, module)):
            importlib.import_module(name)
    finally:
        for name in _STUB_NAMES:
            if name not in preexisting:
                sys.modules.pop(name, None)
    return sys.modules[module]


def official_model_config(**overrides):
    """Official ``ModelConfig`` with ``num_heads_q/kv`` filled the way
    ``Magi2Config.post_override_config`` does."""
    cfg_mod = import_official("inference.common.magi2_config")
    moe_overrides = overrides.pop("moe_config", {})
    cfg = cfg_mod.ModelConfig(moe_config=cfg_mod.MoEConfig(**moe_overrides), **overrides)
    cfg.num_heads_q = cfg.hidden_size // cfg.head_dim
    cfg.num_heads_kv = cfg.num_query_groups
    return cfg
