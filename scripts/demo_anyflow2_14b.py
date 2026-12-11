#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""FastVideo-native AnyFlow 2.0 14B T2V inference demo (NFE=4).

Loads base ``Wan2.1-T2V-14B-Diffusers`` + official ``AnyFlow2-Wan2.1-T2V-14B-4step.pt``
EMA LoRA directly into FastVideo's native ``WanTransformer3DModel`` configured with
``num_horizon_basis=128`` and ``horizon_basis_shift=10.0`` (NO diffusers transformer fallback),
and runs ``FlowMapEulerDiscreteScheduler`` with ``shift=10.0, final_step_scale=0.3``.

Configure paths via environment variables:
  WAN14B_LOCAL   — path to Wan2.1-T2V-14B-Diffusers
  ANYFLOW2_LORA  — path to AnyFlow2-Wan2.1-T2V-14B-4step.pt
  OUT_DIR        — output directory for MP4
"""

from __future__ import annotations

import gc
import os
import re
import time
from pathlib import Path

import torch
from diffusers import AutoencoderKLWan
from diffusers.utils import export_to_video
from safetensors.torch import load_file
from transformers import AutoTokenizer, UMT5EncoderModel


def translate_keys(raw: dict, *, mapping: dict[str, str]) -> dict:
    out: dict = {}
    for k, v in raw.items():
        new_k = k
        for pat, repl in mapping.items():
            new_k = re.sub(pat, repl, new_k)
        out[new_k] = v
    return out

WAN14B_LOCAL = Path(os.environ.get("WAN14B_LOCAL", "./Wan2.1-T2V-14B-Diffusers")).expanduser()
ANYFLOW2_LORA = Path(os.environ.get("ANYFLOW2_LORA", "./AnyFlow2-Wan2.1-T2V-14B-4step.pt")).expanduser()
OUT_DIR = Path(os.environ.get("OUT_DIR", "./demo_videos")).expanduser()
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0")
DTYPE = torch.bfloat16
SEED = 42
NUM_FRAMES = 33
HEIGHT, WIDTH = 480, 832
NFE = 4
PROMPT = (
    "A white sailboat gliding smoothly across deep blue ocean water under clear sunny skies, "
    "cinematic wide shot, photorealistic lighting"
)


def init_single_rank() -> None:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29579")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    from fastvideo.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    init_distributed_environment(world_size=1, rank=0, local_rank=0)
    initialize_model_parallel(tensor_model_parallel_size=1, sequence_model_parallel_size=1)


def merge_anyflow2_lora_into_fastvideo_sd(base_sd: dict[str, torch.Tensor], lora_sd: dict[str, torch.Tensor], scale: float = 1.0) -> dict[str, torch.Tensor]:
    """Merge official PEFT AnyFlow 2.0 LoRA weights (rank=256, alpha=256) into diffusers-keyed Wan state_dict."""
    # Expand base proj_out.{weight,bias} -> proj_out.basis_proj.{weight,bias} (128x)
    if "proj_out.weight" in base_sd:
        base_sd["proj_out.basis_proj.weight"] = base_sd.pop("proj_out.weight").repeat(128, 1)
    if "proj_out.bias" in base_sd:
        base_sd["proj_out.basis_proj.bias"] = base_sd.pop("proj_out.bias").repeat(128)

    # Group LoRA A/B pairs by base diffusers module path
    lora_pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in lora_sd.items():
        # Format: base_model.model.<path>.lora_A.real.weight
        clean = k.replace("base_model.model.", "")
        if ".lora_A." in clean:
            mod = clean.split(".lora_A.")[0]
            lora_pairs.setdefault(mod, {})["A"] = v
        elif ".lora_B." in clean:
            mod = clean.split(".lora_B.")[0]
            lora_pairs.setdefault(mod, {})["B"] = v

    merged = 0
    for mod, ab in lora_pairs.items():
        w_key = f"{mod}.weight"
        assert w_key in base_sd, f"Missing base weight for LoRA module: {w_key}"
        A = ab["A"].to(DEVICE, dtype=torch.float32)
        B = ab["B"].to(DEVICE, dtype=torch.float32)
        W = base_sd[w_key].to(DEVICE, dtype=torch.float32)
        W = W + scale * (B @ A)
        base_sd[w_key] = W.to("cpu", dtype=DTYPE)
        merged += 1
    print(f"  [OK] Merged {merged} AnyFlow 2.0 LoRA layers into Wan2.1-14B weights", flush=True)
    return base_sd


@torch.inference_mode()
def main() -> None:
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    init_single_rank()

    # 1. Encode prompt with UMT5-XXL
    print("[1/4] Encoding prompt with UMT5-XXL...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(WAN14B_LOCAL), subfolder="tokenizer")
    te = UMT5EncoderModel.from_pretrained(str(WAN14B_LOCAL), subfolder="text_encoder", torch_dtype=DTYPE).to(DEVICE).eval()
    inp = tok([PROMPT], padding="max_length", max_length=512, truncation=True, add_special_tokens=True, return_tensors="pt")
    ids, mask = inp.input_ids.to(DEVICE), inp.attention_mask.to(DEVICE)
    seq_lens = mask.gt(0).sum(dim=1).long()
    emb = te(ids, mask).last_hidden_state
    text_e = torch.stack([torch.cat([u[:v], u.new_zeros(512 - v, u.size(1))]) for u, v in zip(emb, seq_lens)], dim=0)
    del te, tok
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Build FastVideo native WanTransformer3DModel with AnyFlow2CurvatureHead
    print("[2/4] Building FastVideo native WanTransformer3DModel (num_horizon_basis=128)...", flush=True)
    from fastvideo.models.wan.config import WanVideoConfig
    from fastvideo.models.wan.transformer import WanTransformer3DModel

    cfg = WanVideoConfig()
    arch = cfg.arch_config
    arch.num_attention_heads = 40
    arch.attention_head_dim = 128
    arch.num_layers = 40
    arch.ffn_dim = 13824
    arch.num_horizon_basis = 128
    arch.horizon_basis_shift = 10.0
    arch.horizon_num_train_timesteps = 1000
    arch.__post_init__()

    # Load & merge base + AnyFlow 2.0 LoRA
    base_sd: dict[str, torch.Tensor] = {}
    for shard in sorted((WAN14B_LOCAL / "transformer").glob("diffusion_pytorch_model-*.safetensors")):
        base_sd.update(load_file(str(shard), device="cpu"))
    lora_sd = torch.load(str(ANYFLOW2_LORA), map_location="cpu", weights_only=True)["ema"]
    merged_sd = merge_anyflow2_lora_into_fastvideo_sd(base_sd, lora_sd, scale=1.0)
    del lora_sd
    gc.collect()

    fv_sd = translate_keys(merged_sd, mapping=arch.param_names_mapping)
    del merged_sd
    gc.collect()

    # Instantiate directly in BF16 on meta/CPU with assign=True to avoid 56GB FP32 RAM peak
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(DTYPE)
    try:
        model = WanTransformer3DModel(config=cfg, hf_config={})
    finally:
        torch.set_default_dtype(prev_dtype)
    info = model.load_state_dict(fv_sd, strict=False, assign=True)
    print(f"  [OK] FastVideo load_state_dict: missing={len(info.missing_keys)}, unexpected={len(info.unexpected_keys)}", flush=True)
    if info.missing_keys:
        print("  missing sample:", info.missing_keys[:5])
    if info.unexpected_keys:
        print("  unexpected sample:", info.unexpected_keys[:5])
    del fv_sd
    gc.collect()
    model = model.to(DEVICE, dtype=DTYPE).eval()

    # 3. Sample 4-step with FastVideo FlowMapEulerDiscreteScheduler (shift=10.0, final_step_scale=0.3)
    print(f"[3/4] Sampling 14B NFE={NFE} natively inside FastVideo...", flush=True)
    from fastvideo.forward_context import set_forward_context
    from fastvideo.models.schedulers.scheduling_flow_map_euler_discrete import FlowMapEulerDiscreteScheduler

    scheduler = FlowMapEulerDiscreteScheduler(num_train_timesteps=1000, shift=10.0)
    scheduler.set_timesteps(num_inference_steps=NFE, device=DEVICE, final_step_scale=0.3)
    timesteps = scheduler.timesteps.to(DEVICE)

    B, C = 1, 16
    F_lat = (NUM_FRAMES - 1) // 4 + 1
    g = torch.Generator(device=DEVICE).manual_seed(SEED)
    x = torch.randn(B, C, F_lat, HEIGHT // 8, WIDTH // 8, device=DEVICE, dtype=DTYPE, generator=g)

    t0 = time.time()
    for t_cur, t_next in zip(timesteps[:-1], timesteps[1:]):
        t_in = t_cur.expand(B)
        r_in = t_next.expand(B)
        with set_forward_context(current_timestep=t_in, attn_metadata=None):
            flow = model(hidden_states=x, encoder_hidden_states=text_e, timestep=t_in, r_timestep=r_in)
        x = scheduler.step(flow, sample=x, timestep=t_in, r_timestep=r_in)
    torch.cuda.synchronize()
    print(f"  [OK] FastVideo native 14B NFE={NFE} done in {time.time() - t0:.2f}s | latent std={x.float().std().item():.3f}", flush=True)

    del model, text_e
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Decode with Wan VAE
    print("[4/4] Decoding with Wan VAE...", flush=True)
    vae = AutoencoderKLWan.from_pretrained(str(WAN14B_LOCAL), subfolder="vae", torch_dtype=DTYPE).to(DEVICE).eval()
    mean = torch.tensor(vae.config.latents_mean, device=DEVICE, dtype=DTYPE).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=DEVICE, dtype=DTYPE).view(1, -1, 1, 1, 1)
    frames = vae.decode(x * std + mean, return_dict=False)[0]
    frames = (frames.clamp(-1, 1) + 1.0) / 2.0
    arr = frames[0].permute(1, 2, 3, 0).float().cpu().numpy()
    mp4_path = OUT_DIR / f"fastvideo_anyflow2_14b_nfe{NFE}.mp4"
    export_to_video([f for f in arr], str(mp4_path), fps=16)
    print(f"[DONE] Saved {mp4_path}", flush=True)


if __name__ == "__main__":
    main()
