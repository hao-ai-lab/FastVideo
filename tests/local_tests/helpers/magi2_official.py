# SPDX-License-Identifier: Apache-2.0
"""Import the official MAGI-2 Preview code in-process for parity tests.

The official checkout (SandAI-org/MAGI-2-preview @ 073c84f2) hard-imports
packages that cannot run here:

* ``flash_attn_interface`` (FA3) and ``magi_attn_extensions`` are Hopper
  (sm90) builds; this machine is Blackwell.
* ``magi_compiler`` only compiles and registers custom ops.
* ``flash_attn`` (FA2: the refiner's rotary embedding and its non-Hopper
  window-attention fallback) is not installed.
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

The refiner (``inference.model.magi2_refiner``) needs three more stand-ins:

* ``magi_register_custom_op`` registers the decorated function as
  ``torch.ops.<ns>.<op>`` (the refiner calls its attention through
  ``torch.ops.magi2``), resolved at call time so tests can replace it.
* ``flash_attn.layers.rotary.apply_rotary_emb`` is the refiner's own
  ``apply_rotary_emb_torch`` (the release uses flash-attn's Triton kernel on
  the same fp32 inputs).
* ``flash_attn.flash_attn_interface.flash_attn_func`` is an fp32 softmax with
  GQA that returns the LSE, which is what the release's non-Hopper
  ``_custom_flex_flash_attn_func`` (FA2 per range plus LSE merge) needs.
  ``use_flex_window_attention`` swaps the official ``flex_flash_attn_func``
  for a FlexAttention call on the mask spelled out by the official
  ``(q_range, k_range)`` pairs, for bitwise runs that share the port's
  kernel.

Use::

    from tests.local_tests.helpers.magi2_official import import_official
    official = import_official()      # module inference.model.magi2_preview
"""

from __future__ import annotations

import importlib
import importlib.machinery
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


def _stub_module(name: str) -> types.ModuleType:
    # A spec lets ``importlib.util.find_spec`` probes see the stub instead of
    # raising on ``__spec__ is None``.
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, None)
    return module


def _register_op(name, fn):
    """``torch.ops.<ns>.<op>`` that calls the module-level ``fn`` by name at call time."""
    namespace, op = name.split("::")
    module_name, fn_name = fn.__module__, fn.__name__

    def call(*args, **kwargs):
        return getattr(sys.modules[module_name], fn_name)(*args, **kwargs)

    setattr(getattr(torch.ops, namespace), op, call)


def _fa2_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, return_attn_probs=False, **kwargs):
    """Stand-in for flash-attn 2 ``flash_attn_func``: ``[B, L, H, D]``, GQA, fp32 softmax.

    Returns ``(out, lse [B, H, Lq], None)`` with ``return_attn_probs``.
    """
    assert dropout_p == 0.0 and not causal
    scale = q.shape[-1]**-0.5 if softmax_scale is None else softmax_scale
    groups = q.shape[2] // k.shape[2]
    kf = k.float().repeat_interleave(groups, dim=2)
    vf = v.float().repeat_interleave(groups, dim=2)
    scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), kf) * scale
    lse = torch.logsumexp(scores, dim=-1)
    out = torch.einsum("bhqk,bkhd->bqhd", torch.softmax(scores, dim=-1), vf).to(q.dtype)
    return (out, lse, None) if return_attn_probs else out


def _apply_rotary_emb(x, cos, sin, interleaved=False, inplace=False, **kwargs):
    assert not kwargs.get("cu_seqlens")
    refiner = sys.modules["inference.model.magi2_refiner"]
    return refiner.apply_rotary_emb_torch(x, cos, sin, interleaved)


def install_stubs() -> None:
    if "magi_compiler" not in sys.modules:
        compiler = _stub_module("magi_compiler")
        api = _stub_module("magi_compiler.api")
        config = _stub_module("magi_compiler.config")

        def magi_compile(*args, **kwargs):
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return args[0]
            return lambda obj: obj

        def magi_register_custom_op(*args, **kwargs):
            name = args[0] if args and isinstance(args[0], str) else kwargs.get("name")

            def register(fn):
                if name:
                    _register_op(name, fn)
                return fn

            return register

        class CompileConfig:
            pass

        compiler.magi_compile = api.magi_compile = magi_compile
        compiler.magi_register_custom_op = api.magi_register_custom_op = magi_register_custom_op
        config.CompileConfig = CompileConfig
        compiler.api, compiler.config = api, config
        sys.modules["magi_compiler"] = compiler
        sys.modules["magi_compiler.api"] = api
        sys.modules["magi_compiler.config"] = config

    if "flash_attn_interface" not in sys.modules:
        fa = _stub_module("flash_attn_interface")
        fa.flash_attn_3_cuda = types.SimpleNamespace(fwd=_fa3_fwd)
        sys.modules["flash_attn_interface"] = fa

    if "flash_attn" not in sys.modules:
        fa2 = _stub_module("flash_attn")
        layers = _stub_module("flash_attn.layers")
        rotary = _stub_module("flash_attn.layers.rotary")
        interface = _stub_module("flash_attn.flash_attn_interface")
        rotary.apply_rotary_emb = _apply_rotary_emb
        interface.flash_attn_func = _fa2_func
        fa2.layers, layers.rotary, fa2.flash_attn_interface = layers, rotary, interface
        sys.modules.update({
            "flash_attn": fa2,
            "flash_attn.layers": layers,
            "flash_attn.layers.rotary": rotary,
            "flash_attn.flash_attn_interface": interface,
        })

    if "magi_attn_extensions" not in sys.modules:
        ext = _stub_module("magi_attn_extensions")
        sink_mod = _stub_module("magi_attn_extensions.fa3_interface_with_sink")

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
        settings = _stub_module("pydantic_settings")
        settings.BaseSettings = pydantic.BaseModel
        settings.SettingsConfigDict = dict
        sys.modules["pydantic_settings"] = settings

    if "unfoldNd" not in sys.modules:
        unfold = _stub_module("unfoldNd")

        class UnfoldNd(torch.nn.Module):

            def __init__(self, kernel_size, stride) -> None:
                super().__init__()
                if tuple(kernel_size) != (1, 1, 1) or tuple(stride) != (1, 1, 1):
                    raise NotImplementedError("stub UnfoldNd supports patch size 1 only")

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.flatten(2)

        unfold.UnfoldNd = UnfoldNd
        sys.modules["unfoldNd"] = unfold


_STUB_NAMES = ("magi_compiler", "magi_compiler.api", "magi_compiler.config", "flash_attn_interface", "flash_attn",
               "flash_attn.layers", "flash_attn.layers.rotary", "flash_attn.flash_attn_interface",
               "magi_attn_extensions", "magi_attn_extensions.fa3_interface_with_sink", "pydantic_settings",
               "unfoldNd")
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
        refiner = sys.modules.get("inference.model.magi2_refiner")
        if refiner is not None:
            # Import-time probes saw the stubs. There is no FA3 or MagiAttention
            # at call time: dense layers take the FA2 path and window layers
            # the release's non-Hopper fallback, unless a test swaps in
            # ``use_flex_window_attention``.
            refiner.HAS_FA3 = False
            refiner.HAS_MAGI_ATTENTION = False
    finally:
        for name in _STUB_NAMES:
            if name not in preexisting:
                sys.modules.pop(name, None)
    return sys.modules[module]


_REFINER_MODULES = ("inference.model.magi2_refiner", "inference.pipeline.refiner_data_proxy",
                    "inference.model.turbo_vaed")


def import_official_refiner(module: str = "inference.model.magi2_refiner"):
    """``import_official`` for the refiner, its data proxy and the Turbo VAE."""
    for name in _REFINER_MODULES:
        import_official(name)
    return import_official(module)


def flex_attention_from_ranges(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, q_ranges: torch.Tensor,
                               k_ranges: torch.Tensor, *args, **kwargs) -> tuple[torch.Tensor, None]:
    """Stand-in for the official ``flex_flash_attn_func`` (``[L, H, D]``).

    Spells out the boolean mask of the official ``(q_range, k_range)`` pairs,
    pads the sequence to a multiple of 128 (padding queries see only padding
    keys) and runs PyTorch FlexAttention on it, the kernel the port uses.
    """
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    length = query.shape[0]
    padded = -(-length // 128) * 128
    mask = torch.zeros(padded, padded, dtype=torch.bool, device=query.device)
    for (q0, q1), (k0, k1) in zip(q_ranges.tolist(), k_ranges.tolist()):
        mask[q0:q1, k0:k1] = True
    mask[length:, length:] = True

    def mask_mod(b, h, q_idx, kv_idx):
        return mask[q_idx, kv_idx]

    block_mask = create_block_mask(mask_mod, None, None, padded, padded, device=query.device)

    def prep(x):
        return torch.nn.functional.pad(x, (0, 0, 0, 0, 0, padded - length)).transpose(0, 1).unsqueeze(0)

    out = flex_attention(prep(query),
                         prep(key),
                         prep(value),
                         block_mask=block_mask,
                         enable_gqa=query.shape[1] != key.shape[1])
    return out[0].transpose(0, 1)[:length], None


def use_flex_window_attention(monkeypatch) -> None:
    """Route the official refiner's window attention through ``flex_attention_from_ranges``."""
    refiner = import_official_refiner()
    monkeypatch.setattr(refiner, "flex_flash_attn_func", flex_attention_from_ranges)


def use_release_fallback_attention(monkeypatch) -> None:
    """Keep the official refiner's own non-Hopper window attention
    (``_custom_flex_flash_attn_func``: FA2 per range plus LSE merge) and give it
    the fp32 FA2 stand-in, which it imports at call time."""
    import_official_refiner()
    fa2 = _stub_module("flash_attn")
    interface = _stub_module("flash_attn.flash_attn_interface")
    interface.flash_attn_func = _fa2_func
    fa2.flash_attn_interface = interface
    monkeypatch.setitem(sys.modules, "flash_attn", fa2)
    monkeypatch.setitem(sys.modules, "flash_attn.flash_attn_interface", interface)


def official_refiner_config(**overrides):
    """Official ``Magi2RefinerModelConfig`` with ``num_heads_q/kv`` filled."""
    cfg_mod = import_official("inference.common.magi2_config")
    cfg = cfg_mod.Magi2RefinerModelConfig(**overrides)
    cfg.num_heads_q = cfg.hidden_size // cfg.head_dim
    cfg.num_heads_kv = cfg.num_query_groups
    return cfg


def official_model_config(**overrides):
    """Official ``ModelConfig`` with ``num_heads_q/kv`` filled the way
    ``Magi2Config.post_override_config`` does."""
    cfg_mod = import_official("inference.common.magi2_config")
    moe_overrides = overrides.pop("moe_config", {})
    cfg = cfg_mod.ModelConfig(moe_config=cfg_mod.MoEConfig(**moe_overrides), **overrides)
    cfg.num_heads_q = cfg.hidden_size // cfg.head_dim
    cfg.num_heads_kv = cfg.num_query_groups
    return cfg
