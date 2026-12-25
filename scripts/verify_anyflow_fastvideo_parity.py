#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
from pathlib import Path
import re
import sys
import time

from safetensors.torch import load_file
import torch

ANYFLOW_LOCAL = Path(os.environ.get("ANYFLOW_LOCAL", "./anyflow-1.3b")).expanduser()
ANYFLOW_REF = Path(os.environ.get("ANYFLOW_REF", "./anyflow-ref")).expanduser()
sys.path.insert(0, str(ANYFLOW_REF))

SEED, DEVICE, DTYPE = 1234, torch.device("cuda"), torch.bfloat16
STEPS, EPS = 1000, 5.0


def _title(s: str) -> None:
    print(f"\n{'=' * 80}\n{s}\n{'=' * 80}")


def _synth_pair() -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=DEVICE).manual_seed(SEED)
    return (
        torch.randn(1, 16, 21, 60, 104, device=DEVICE, dtype=DTYPE, generator=g),
        torch.randn(1, 32, 4096, device=DEVICE, dtype=DTYPE, generator=g),
    )


def _remap_keys(raw: dict[str, torch.Tensor], mapping: dict[str, str]) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in raw.items():
        for pat, rep in mapping.items():
            k = re.sub(pat, rep, k)
        out[k] = v
    return out


def _fv_fwd(model, x: torch.Tensor, enc: torch.Tensor, t: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    from fastvideo.forward_context import set_forward_context

    with set_forward_context(current_timestep=t, attn_metadata=None):
        return model(hidden_states=x, encoder_hidden_states=enc, timestep=t, r_timestep=r)


def _af_fwd(net, x: torch.Tensor, enc: torch.Tensor, t: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    return net(x, timestep=t, r_timestep=r, encoder_hidden_states=enc, return_dict=False, is_causal=False)[0]


def _central_diff_loss(fn, real: torch.Tensor, noise: torch.Tensor, t: torch.Tensor, r: torch.Tensor, vshape: tuple[int, ...]):
    tn = (t / STEPS).view(*vshape).to(DTYPE)
    noisy, vel, dt = tn * noise + (1 - tn) * real, noise - real, EPS / STEPS
    df = (fn(noisy + vel * dt, t + EPS, r) - fn(noisy - vel * dt, t - EPS, r)) / (2 * EPS)
    tgt = vel - (t - r).view(*vshape) * df
    pred = fn(noisy, t, r)
    return pred, tgt, (pred.float() - tgt.float()).pow(2).reshape(real.shape[0], -1).mean(-1)


def main() -> None:
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    for k, v in (("MASTER_ADDR", "127.0.0.1"), ("MASTER_PORT", "29551"), ("WORLD_SIZE", "1"), ("RANK", "0"), ("LOCAL_RANK", "0")):
        os.environ.setdefault(k, v)
    from fastvideo.configs.models.dits import WanVideoConfig
    from fastvideo.distributed import init_distributed_environment, initialize_model_parallel
    from fastvideo.models.schedulers.scheduling_flow_map_euler_discrete import FlowMapEulerDiscreteScheduler
    from fastvideo.models.wan.transformer import WanTransformer3DModel

    init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="nccl")
    initialize_model_parallel(tensor_model_parallel_size=1, sequence_model_parallel_size=1, data_parallel_size=1)

    _title("(1) Build FastVideo WanTransformer3DModel + load AnyFlow weights")
    cfg = WanVideoConfig()
    arch = cfg.arch_config
    for k, v in (("num_attention_heads", 12), ("attention_head_dim", 128), ("num_layers", 30), ("ffn_dim", 8960),
                 ("r_embedder", True), ("r_embedder_fusion", "gated"), ("r_embedder_gate_value", 0.25), ("r_embedder_deltatime_type", "r")):
        setattr(arch, k, v)
    arch.__post_init__()
    t0 = time.time()
    fv = WanTransformer3DModel(config=cfg, hf_config={}).to(DEVICE, dtype=DTYPE).eval()
    raw = load_file(str(ANYFLOW_LOCAL / "transformer" / "diffusion_pytorch_model.safetensors"), device="cpu")
    info = fv.load_state_dict(_remap_keys(raw, arch.param_names_mapping), strict=False)
    print(f"  built in {time.time() - t0:.1f}s ({sum(p.numel() for p in fv.parameters()) / 1e9:.2f}B), "
          f"missing={len(info.missing_keys)} unexpected={len(info.unexpected_keys)}")

    _title("(2) Build AnyFlow reference loader")
    from far.models import build_model

    af = build_model("FAR_Wan_Transformer3DModel").from_pretrained(
        str(ANYFLOW_LOCAL), subfolder="transformer", chunk_partition=None, full_chunk_limit=0, compressed_patch_size=[1, 4, 4],
    ).to(DEVICE, dtype=DTYPE).eval()
    print(f"  AnyFlow {type(af).__name__} ready")

    _title("(3) Forward output comparison")
    x, enc = _synth_pair()
    b, c, f = x.shape[:3]
    t_pf, r_pf = torch.full((b, f), 500.0, device=DEVICE, dtype=DTYPE), torch.full((b, f), 200.0, device=DEVICE, dtype=DTYPE)
    t_ps, r_ps = torch.full((b,), 500.0, device=DEVICE, dtype=DTYPE), torch.full((b,), 200.0, device=DEVICE, dtype=DTYPE)
    with torch.no_grad():
        af_o = _af_fwd(af, x.permute(0, 2, 1, 3, 4).contiguous(), enc, t_pf, r_pf)
        if af_o.shape[1] != c and af_o.shape[2] == c:
            af_o = af_o.permute(0, 2, 1, 3, 4).contiguous()
        fv_o = _fv_fwd(fv, x, enc, t_ps, r_ps)
    fwd_ok = af_o.shape == fv_o.shape
    if fwd_ok:
        d = (af_o.float() - fv_o.float()).abs()
        rel = d.mean().item() / (af_o.float().abs().mean().item() + 1e-12)
        fwd_ok = rel < 0.10
        print(f"  max={d.max().item():.3e} mean={d.mean().item():.3e} rel={rel:.3e} -> {'PASS' if fwd_ok else 'FAIL'}")

    _title("(4) Any-step 4-step Euler-flow sampling")
    sched = FlowMapEulerDiscreteScheduler(num_train_timesteps=STEPS, shift=5.0)
    sched.set_timesteps(num_inference_steps=4, device=DEVICE)
    ts = sched.timesteps.to(DTYPE)
    sx, senc = _synth_pair()
    t0 = time.time()
    with torch.no_grad():
        for tc, tn in zip(ts[:-1], ts[1:]):
            v = _fv_fwd(fv, sx, senc, tc.expand(b).to(DTYPE), tn.expand(b).to(DTYPE))
            sx = sched.step(v, sample=sx, timestep=tc.repeat(b), r_timestep=tn.repeat(b))
    sxf = sx.float()
    smp_ok = bool(torch.isfinite(sxf).all().item()) and 0.01 < sxf.std().item() < 30
    print(f"  elapsed={time.time() - t0:.1f}s mean={sxf.mean().item():+.3f} std={sxf.std().item():.3f} -> {'PASS' if smp_ok else 'FAIL'}")

    _title("(5) Training-step loss comparison (central-difference target)")
    real, tenc = _synth_pair()
    noise = torch.randn_like(real)
    with torch.no_grad():
        ap, at, al = _central_diff_loss(
            lambda xi, ti, ri: _af_fwd(af, xi, tenc, ti, ri),
            real.permute(0, 2, 1, 3, 4).contiguous(), noise.permute(0, 2, 1, 3, 4).contiguous(), t_pf, r_pf, (b, f, 1, 1, 1),
        )
        fp, ft, fl = _central_diff_loss(
            lambda xi, ti, ri: _fv_fwd(fv, xi, tenc, ti, ri), real, noise, t_ps, r_ps, (b, 1, 1, 1, 1),
        )
    av, fv_l = al.mean().item(), fl.mean().item()
    rel_l = abs(av - fv_l) / abs(av + 1e-12)
    trn_ok = rel_l < 0.20
    print(f"  af_loss={av:.6f} fv_loss={fv_l:.6f} rel={rel_l:.3e} "
          f"pred_max={(fp.float() - ap.permute(0, 2, 1, 3, 4).float()).abs().max().item():.3e} "
          f"tgt_max={(ft.float() - at.permute(0, 2, 1, 3, 4).float()).abs().max().item():.3e} -> {'PASS' if trn_ok else 'FAIL'}")

    _title(f"SUMMARY: missing_keys={len(info.missing_keys)} unexpected_keys={len(info.unexpected_keys)} "
           f"forward_parity={fwd_ok} sample_smoke={smp_ok} training_parity={trn_ok}")
    sys.exit(0 if (fwd_ok and smp_ok and trn_ok) else 1)


if __name__ == "__main__":
    main()
