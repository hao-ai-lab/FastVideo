#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import gc
import os
from pathlib import Path
import re
import time

from safetensors.torch import load_file
import torch

ANYFLOW_LOCAL = Path(os.environ.get("ANYFLOW_LOCAL", "./anyflow-14b")).expanduser()
OUT_DIR = Path(os.environ.get("ANYFLOW_DEMO_OUT", "./demo_videos")).expanduser()
SEED, DEVICE, DTYPE, NUM_FRAMES, HEIGHT, WIDTH, GUIDANCE = 0, torch.device("cuda"), torch.bfloat16, 81, 480, 832, 1.0
PROMPT = (
    "CG game concept digital art, a majestic elephant with a vibrant tusk and sleek fur "
    "running swiftly towards a herd of its kind. The elephant has a calm yet determined "
    "expression, with its ears flapping slightly as it moves at high speed. The herd consists "
    "of several other elephants of various ages and sizes, all moving in unison. The landscape "
    "is vast savanna with rolling hills, tall grasses, and scattered acacia trees. The sun "
    "sets behind the horizon, casting a warm golden glow over the scene. Low-angle view, focus "
    "on the elephant as it accelerates towards the herd."
)
NEG_PROMPT = "blurry, low quality, distorted"


def _sec(msg: str) -> None:
    print(f"\n{'=' * 80}\n{msg}\n{'=' * 80}")


def _free() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    print(f"  [mem] allocated {torch.cuda.memory_allocated() / 1e9:.1f} GB after free")


def _init_dist() -> None:
    for k, v in (("MASTER_ADDR", "127.0.0.1"), ("MASTER_PORT", "29571"), ("WORLD_SIZE", "1"), ("RANK", "0"), ("LOCAL_RANK", "0")):
        os.environ.setdefault(k, v)
    from fastvideo.distributed import init_distributed_environment, initialize_model_parallel
    init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="nccl")
    initialize_model_parallel(tensor_model_parallel_size=1, sequence_model_parallel_size=1, data_parallel_size=1)


def _encode_prompts():
    _sec("(1) Encode prompts via UMT5")
    from transformers import AutoTokenizer, UMT5EncoderModel
    tok = AutoTokenizer.from_pretrained(str(ANYFLOW_LOCAL), subfolder="tokenizer", use_fast=False)
    enc = UMT5EncoderModel.from_pretrained(str(ANYFLOW_LOCAL), subfolder="text_encoder", torch_dtype=DTYPE).to(DEVICE).eval()
    with torch.no_grad():
        outs = []
        for text in (PROMPT, NEG_PROMPT):
            t = tok([text], padding="max_length", max_length=512, truncation=True, return_attention_mask=True, return_tensors="pt")
            mask = t.attention_mask.to(DEVICE)
            h = enc(t.input_ids.to(DEVICE), mask).last_hidden_state
            buf = torch.zeros_like(h)
            for i, ln in enumerate(mask.gt(0).sum(dim=1).tolist()):
                buf[i, :ln] = h[i, :ln]
            outs.append(buf)
    print(f"  prompts encoded: text={tuple(outs[0].shape)} neg={tuple(outs[1].shape)}")
    del enc, tok
    _free()
    return outs[0], outs[1]


def _load_dit():
    _sec("(2) Build FastVideo Wan-14B + load AnyFlow weights")
    from fastvideo.configs.models.dits import WanVideoConfig
    from fastvideo.models.wan.transformer import WanTransformer3DModel
    cfg = WanVideoConfig()
    arch = cfg.arch_config
    for k, v in (("num_attention_heads", 40), ("attention_head_dim", 128), ("num_layers", 40), ("ffn_dim", 13824),
                 ("r_embedder", True), ("r_embedder_fusion", "gated"), ("r_embedder_gate_value", 0.25), ("r_embedder_deltatime_type", "r")):
        setattr(arch, k, v)
    arch.__post_init__()
    t0 = time.time()
    dit = WanTransformer3DModel(config=cfg, hf_config={}).to(DEVICE, dtype=DTYPE).eval()
    print(f"  transformer built in {time.time() - t0:.1f}s; params: {sum(p.numel() for p in dit.parameters()) / 1e9:.2f}B")
    raw = {}
    for s in sorted((ANYFLOW_LOCAL / "transformer").glob("diffusion_pytorch_model-*.safetensors")):
        raw.update(load_file(str(s), device="cpu"))
    print(f"  AnyFlow state dict: {len(raw)} tensors loaded")
    rules = list(arch.param_names_mapping.items())
    sd = {}
    for k, v in raw.items():
        nk = k
        for pat, rep in rules:
            nk = re.sub(pat, rep, nk)
        sd[nk] = v
    res = dit.load_state_dict(sd, strict=False)
    print(f"  load: missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")
    del raw, sd
    _free()
    return dit


@torch.no_grad()
def _sample(dit, te, ne, nfe: int) -> torch.Tensor:
    _sec(f"(3) Sample 14B NFE={nfe}")
    from fastvideo.forward_context import set_forward_context
    from fastvideo.models.schedulers.scheduling_flow_map_euler_discrete import FlowMapEulerDiscreteScheduler
    sched = FlowMapEulerDiscreteScheduler(num_train_timesteps=1000, shift=5.0)
    sched.set_timesteps(num_inference_steps=nfe, device=DEVICE)
    ts = sched.timesteps.to(DEVICE, dtype=DTYPE)
    g = torch.Generator(device=DEVICE).manual_seed(SEED)
    x = torch.randn(1, 16, (NUM_FRAMES - 1) // 4 + 1, HEIGHT // 8, WIDTH // 8, device=DEVICE, dtype=DTYPE, generator=g)
    t0 = time.time()
    for tc, tn in zip(ts[:-1], ts[1:]):
        ti, ri = tc.expand(1).to(DTYPE), tn.expand(1).to(DTYPE)
        with set_forward_context(current_timestep=ti, attn_metadata=None):
            flow = dit(hidden_states=x, encoder_hidden_states=te, timestep=ti, r_timestep=ri)
            if GUIDANCE != 1.0:
                u = dit(hidden_states=x, encoder_hidden_states=ne, timestep=ti, r_timestep=ri)
                flow = u + GUIDANCE * (flow - u)
        x = sched.step(flow, sample=x, timestep=tc.repeat(1), r_timestep=tn.repeat(1))
    dt, xf = time.time() - t0, x.float()
    print(f"  NFE={nfe} sample time: {dt:.1f}s ({dt / nfe:.1f}s/step)")
    print(f"  latents mean={xf.mean().item():+.3f} std={xf.std().item():.3f} range=[{xf.min().item():+.2f}, {xf.max().item():+.2f}] finite={torch.isfinite(xf).all().item()}")
    return x.detach()


@torch.no_grad()
def _decode(lat: torch.Tensor, dst: Path):
    from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan
    import imageio.v3 as iio
    vae = AutoencoderKLWan.from_pretrained(str(ANYFLOW_LOCAL), subfolder="vae", torch_dtype=DTYPE).to(DEVICE).eval()
    try:
        vae.enable_tiling()
        print("  VAE tiling enabled")
    except Exception:
        pass
    mean = torch.tensor(vae.config.latents_mean, device=DEVICE, dtype=DTYPE).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=DEVICE, dtype=DTYPE).view(1, -1, 1, 1, 1)
    t0 = time.time()
    vid = vae.decode(lat * std + mean, return_dict=False)[0]
    print(f"  VAE decode time: {time.time() - t0:.1f}s")
    rgb = (((vid.clamp(-1, 1) + 1) / 2)[0].permute(1, 2, 3, 0).float().cpu().numpy() * 255).astype("uint8")
    iio.imwrite(str(dst), rgb, fps=16, codec="libx264", quality=8)
    del vae
    _free()
    return dst, rgb.shape


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    _init_dist()
    te, ne = _encode_prompts()
    dit = _load_dit()
    lats = [(nfe, _sample(dit, te, ne, nfe)) for nfe in (4, 50)]
    del dit, te, ne
    _free()
    for nfe, lat in lats:
        _sec(f"(4) Decode 14B NFE={nfe}")
        p, sh = _decode(lat, OUT_DIR / f"fastvideo_anyflow_14b_nfe{nfe}_seed{SEED}.mp4")
        print(f"  decoded {sh}\n  saved: {p}  ({p.stat().st_size / 1e6:.2f} MB)")
    _sec("DONE")


if __name__ == "__main__":
    main()
