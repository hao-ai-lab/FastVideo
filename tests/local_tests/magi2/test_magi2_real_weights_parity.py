# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 parity with the released weights, one component at a time.

* Audio VAE: the converter's ``audio_vae/`` (renamed to FastVideo
  ``OobleckVAE`` keys) decodes exactly like the official Stable Audio
  autoencoder built from the release's ``stable-audio-open-1.0``.
* DiT layers: one multi-modality dense layer (0) and one MoE layer (2) are
  loaded from the converted ``transformer/`` shards into both
  implementations and run on the same packed inputs (official packer and
  official pre-adapter), in the bitwise setup of the tiny test.

Environment:
    MAGI2_RELEASE_DIR    local snapshot of sand-ai/MAGI-2-preview
    MAGI2_FASTVIDEO_DIR  output of convert_magi2_to_fastvideo.py
    MAGI2_OFFICIAL_REF_DIR  official code checkout (see helpers)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from tests.local_tests.magi2._common import deterministic_algorithms, diff_stats, dist_single_rank, require_cuda

__all__ = ["deterministic_algorithms", "dist_single_rank"]

_ROOT = Path(__file__).resolve().parents[4]
RELEASE_DIR = Path(os.environ.get("MAGI2_RELEASE_DIR", _ROOT / "magi2-weights" / "MAGI-2-preview"))
FASTVIDEO_DIR = Path(os.environ.get("MAGI2_FASTVIDEO_DIR", _ROOT / "magi2-weights" / "MAGI-2-preview-FastVideo"))


def _require(path: Path) -> None:
    if not path.exists():
        pytest.skip(f"{path} not found")


@torch.no_grad()
def test_converted_audio_vae_decodes_like_official():
    require_cuda()
    _require(RELEASE_DIR / "stable-audio-open-1.0")
    _require(FASTVIDEO_DIR / "audio_vae")
    from tests.local_tests.helpers.magi2_official import import_official
    sa = import_official("inference.model.sa_audio_vae")
    from fastvideo.models.vaes.oobleck import OobleckVAE

    sa_dir = RELEASE_DIR / "stable-audio-open-1.0"
    with open(sa_dir / "model_config.json") as f:
        full = json.load(f)
    official = sa.create_model_from_config({
        "model_type": "autoencoder",
        "sample_rate": full["sample_rate"],
        "model": full["model"]["pretransform"]["config"],
    })
    prefix = "pretransform.model."
    with safe_open(str(sa_dir / "model.safetensors"), framework="pt") as f:
        state = {k[len(prefix):]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
    official.load_state_dict(state)
    official = official.cuda().eval()

    ours = OobleckVAE.from_pretrained(str(FASTVIDEO_DIR / "audio_vae"), torch_dtype=torch.float32).cuda().eval()

    latents = torch.randn(1, 64, 50, generator=torch.Generator().manual_seed(0)).cuda()
    ref = official.decode(latents)
    out = ours.decode(latents).sample
    stats = diff_stats(out, ref)
    print(f"[audio vae] {stats}")
    assert out.shape == ref.shape
    assert stats["max_abs"] < 1e-4, stats


def _load_prefix(prefix: str) -> dict[str, torch.Tensor]:
    shard_dir = FASTVIDEO_DIR / "transformer"
    with open(shard_dir / "model.safetensors.index.json") as f:
        weight_map = json.load(f)["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for key, shard in weight_map.items():
        if key.startswith(prefix):
            by_shard.setdefault(shard, []).append(key)
    out = {}
    for shard, keys in by_shard.items():
        with safe_open(str(shard_dir / shard), framework="pt") as f:
            for key in keys:
                out[key[len(prefix):]] = f.get_tensor(key)
    return out


@pytest.mark.parametrize("layer_idx", [0, 2])
@torch.no_grad()
def test_real_weight_layer_bitwise(dist_single_rank, deterministic_algorithms, layer_idx, monkeypatch):
    require_cuda()
    _require(FASTVIDEO_DIR / "transformer")
    import torch._dynamo

    from tests.local_tests.helpers.magi2_official import import_official, official_model_config, set_attention_mode
    monkeypatch.setenv("MAGI2_MHC_BACKEND", "torch")
    monkeypatch.setattr(torch._dynamo.config, "disable", True)
    set_attention_mode("sdpa")
    try:
        off_model = import_official("inference.model.magi2_preview")
        proxy_mod = import_official("inference.pipeline.preview_data_proxy")
        cfg_mod = import_official("inference.common.magi2_config")
        sampler_mod = import_official("inference.pipeline.sampler")
        from fastvideo.configs.models.dits.magi2 import Magi2PreviewArchConfig
        from fastvideo.models.dits.magi2.layers import ModalityDispatcher, Modality
        from fastvideo.models.dits.magi2.model import Magi2TransformerLayer

        # The official Triton tiles do not fit B200 tensor memory at
        # d_head=256; give the official kernel the tiles the port uses.
        from fastvideo.models.dits.magi2 import mh_moe_triton
        official_kernel = import_official("inference.flash_mh_moe.triton.mh_moe_fwd")
        monkeypatch.setattr(official_kernel, "_select_block_config", mh_moe_triton._select_block_config)
        cfg = official_model_config()
        device = torch.device("cuda")

        # Packed inputs at real channel sizes, embedded by the official pre-adapter.
        gen = torch.Generator(device="cuda").manual_seed(3)
        sampler = sampler_mod.Magi2PreviewSampler(model=None, data_proxy=None, device="cuda", dtype=torch.bfloat16)
        model_input = sampler.prepare_model_input(
            latent=torch.randn(1, 48, 4, 8, 14, device="cuda", generator=gen),
            audio_latent=torch.randn(1, 25, 64, device="cuda", generator=gen),
            txt_feat=torch.randn(1, 40, 5120, device="cuda", generator=gen).bfloat16(),
            null_txt_feat=torch.randn(1, 31, 5120, device="cuda", generator=gen).bfloat16(),
            ref_audio_feat=torch.zeros(1, 0, 64, device="cuda"),
            t=torch.tensor(512.0, device="cuda"),
            cfg_config=proxy_mod.CFGConfig())
        x, coords, modality, varlen, time_tokens = proxy_mod.Magi2DataProxy(
            cfg_mod.DataProxyConfig()).process_input(model_input)
        adapter_cfg = off_model.AdapterConfig(hidden_size=cfg.hidden_size,
                                              num_attention_heads=cfg.num_heads_q,
                                              text_in_channels=cfg.text_in_channels,
                                              video_in_channels=cfg.video_in_channels,
                                              audio_in_channels=cfg.audio_in_channels,
                                              virtual_width_factor=cfg.mhc_config.num_stream)
        pre = off_model.PreAdapter(adapter_cfg)
        pre.load_state_dict(_load_prefix("pre_adapter."))
        pre = pre.to(device)
        modality = modality.clone()
        modality[modality == Modality.TIME] = Modality.TEXT
        idx = [(modality == m).nonzero().flatten() for m in (0, 1, 2)]
        hidden, rope = pre(x, coords, idx[0], idx[1], idx[2], torch.empty(0, dtype=torch.long, device=device))
        hidden[:, :time_tokens.shape[-1]] = time_tokens.to(hidden.dtype)

        weights = _load_prefix(f"block.layers.{layer_idx}.")
        ref = off_model.TransformerLayer(cfg, layer_idx)
        ref.load_state_dict(weights)
        if layer_idx in cfg.moe_config.moe_layers:
            ref.mlp.moe_mlp.router.expert_bias.copy_(ref.mlp.moe_mlp.router.expert_bias_ema)
        for module in ref.modules():
            if type(module).__name__ == "MultiModalityRMSNorm":
                module.backend = "torch"
        ref = ref.to(device).eval()
        ours = Magi2TransformerLayer(Magi2PreviewArchConfig(), layer_idx)
        ours.load_state_dict(weights)
        ours = ours.to(device).eval()
        for module in ours.modules():
            if hasattr(module, "W_gate"):
                module.backend, module.deterministic = "triton", True

        off_disp = off_model.ModalityDispatcher(modality, 3)
        our_disp = ModalityDispatcher(modality)
        h = off_disp._permute(hidden.to(torch.bfloat16))
        ref_out = ref(h, rope, varlen, off_disp, torch.tensor([h.shape[0]], device=device))
        our_out = ours(h, rope, varlen.cu_seqlens_q.diff().tolist(), our_disp)
        print(f"[real layer {layer_idx}] {diff_stats(our_out, ref_out)}")
        assert torch.equal(our_out, ref_out)
    finally:
        set_attention_mode("math")
