# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 refiner packing, window mask and a CPU forward of a reduced refiner."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from fastvideo.models.dits.magi2.layers import Modality
from fastvideo.models.dits.magi2.window_attention import (TILE, Magi2WindowLayout, build_window_block_mask,
                                                          dense_window_mask, padded_length, video_block_order)
from fastvideo.pipelines.basic.magi2.refiner import (pack_refiner, refiner_initial_latent, unpack_refiner,
                                                     zero_snr_sigmas)


def test_video_block_order_is_blockwise_permutation():
    shape, block = (5, 3, 6), (2, 2, 4)
    order = video_block_order(shape, block)
    assert torch.equal(order.sort().values, torch.arange(math.prod(shape)))
    t, h, w = order // (3 * 6), (order // 6) % 3, order % 6
    blocks = torch.stack([t // 2, h // 2, w // 4], dim=1)
    # Blocks appear in raster order, each one contiguous.
    keys = (blocks[:, 0] * 2 + blocks[:, 1]) * 2 + blocks[:, 2]
    assert (keys.diff() >= 0).all()
    # The first block is the full 2x2x4 corner in raster order.
    corner = torch.tensor([(ti * 3 + hi) * 6 + wi for ti in range(2) for hi in range(2) for wi in range(4)])
    assert torch.equal(order[:16], corner)


def test_pack_refiner_layout_and_roundtrip():
    gen = torch.Generator().manual_seed(0)
    video = torch.randn(48, 5, 3, 6, generator=gen)
    text = torch.randn(7, 80, generator=gen)
    packed = pack_refiner(video, text, (2, 2, 4))
    n_video = 5 * 3 * 6
    assert packed.tokens.shape == (n_video + 7, 80)
    # Video first (block order), then text at negative time positions.
    assert (packed.modality[:n_video] == Modality.VIDEO).all()
    assert (packed.modality[n_video:] == Modality.TEXT).all()
    assert torch.equal(packed.coords[n_video:, 0], torch.arange(-7, 0, dtype=packed.coords.dtype))
    assert torch.equal(packed.tokens[n_video:], text)
    assert (packed.tokens[:n_video, 48:] == 0).all()
    out = F.pad(packed.tokens, (0, 0))
    assert torch.equal(unpack_refiner(packed, out), video)


def _rule_mask(layout: Magi2WindowLayout, padded: int) -> torch.Tensor:
    """The window rule written per token pair, without the block-mask machinery."""
    T, H, W = layout.video_shape
    order = video_block_order(layout.video_shape, layout.block_size)
    n_video = layout.num_video_tokens
    t, h, w = order // (H * W), (order // W) % H, order % W
    block = torch.stack([t // layout.block_size[0], h // layout.block_size[1], w // layout.block_size[2]], dim=1)
    near = ((block[:, None] - block[None]).abs() <= torch.tensor(layout.radius)).all(-1)
    mask = torch.zeros(padded, padded, dtype=torch.bool)
    mask[:layout.num_tokens, :layout.num_tokens] = True
    mask[:n_video, :n_video] = near
    mask[layout.num_tokens:, layout.num_tokens:] = True
    return mask


@pytest.mark.parametrize("video_shape,block,radius,text", [((5, 6, 7), (2, 2, 2), (1, 1, 1), 9),
                                                         ((9, 8, 12), (8, 4, 4), (0, 0, 1), 130)])
def test_window_block_mask_matches_rule(video_shape, block, radius, text):
    layout = Magi2WindowLayout(video_shape, block, radius, math.prod(video_shape) + text)
    padded = padded_length(layout.num_tokens)
    expected = _rule_mask(layout, padded)
    assert torch.equal(dense_window_mask(layout, padded, torch.device("cpu")), expected)
    mask = build_window_block_mask(layout, padded, torch.device("cpu"))
    # Tile classification: full tiles are all-true, partial tiles mixed, absent tiles all-false.
    tiles = expected.view(padded // TILE, TILE, padded // TILE, TILE).permute(0, 2, 1, 3).flatten(2)
    kv_num, full_num = mask.kv_num_blocks[0, 0], mask.full_kv_num_blocks[0, 0]
    assert torch.equal(full_num, tiles.all(-1).sum(-1).to(full_num.dtype))
    assert torch.equal(kv_num, (tiles.any(-1) & ~tiles.all(-1)).sum(-1).to(kv_num.dtype))


def test_flex_window_attention_matches_masked_sdpa():
    from fastvideo.models.dits.magi2.window_attention import flex_window_attention
    layout = Magi2WindowLayout((5, 6, 7), (2, 2, 2), (1, 1, 1), 5 * 6 * 7 + 9)
    padded = padded_length(layout.num_tokens)
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(1, 4, padded, 64, generator=gen)
    k = torch.randn(1, 2, padded, 64, generator=gen)
    v = torch.randn(1, 2, padded, 64, generator=gen)
    out = flex_window_attention(q, k, v, build_window_block_mask(layout, padded, torch.device("cpu")))
    mask = dense_window_mask(layout, padded, torch.device("cpu"))
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def test_zero_snr_sigmas_endpoints():
    sigmas = zero_snr_sigmas()
    assert sigmas.shape == (1000, )
    # sqrt(alpha_bar) of the first DDPM step, rescaled to end at exactly 0.
    assert torch.isclose(sigmas[0], torch.tensor((1 - 0.00085)**0.5)) and sigmas[-1] == 0.0
    assert (sigmas.diff() < 0).all()


def test_refiner_initial_latent_shape_and_noise_level():
    latent = torch.zeros(1, 48, 4, 2, 3)
    noise = torch.ones(1, 48, 7, 4, 6)
    out = refiner_initial_latent(latent, 64, 96, 220, noise)
    sigma = zero_snr_sigmas()[220]
    assert out.shape == (1, 48, 7, 4, 6)
    assert torch.allclose(out, torch.full_like(out, float((1 - sigma**2)**0.5)))
    assert torch.equal(refiner_initial_latent(latent, 64, 96, 0, None), torch.zeros(1, 48, 7, 4, 6))


def test_tiny_refiner_forward_on_cpu(distributed_setup):
    from fastvideo.configs.models.dits.magi2_refiner import Magi2RefinerArchConfig, Magi2RefinerConfig
    from fastvideo.forward_context import set_forward_context
    from fastvideo.models.dits.magi2 import Magi2RefinerTransformer

    arch = dict(num_layers=2,
                hidden_size=256,
                head_dim=128,
                num_query_groups=1,
                text_in_channels=32,
                mm_layers=(0, ),
                window_block_size=(2, 2, 2),
                window_block_radius=(1, 1, 1))
    local = Magi2RefinerTransformer(
        Magi2RefinerConfig(arch_config=Magi2RefinerArchConfig(**arch, local_attn_layers=(0, 1))))
    torch.manual_seed(0)
    with torch.no_grad():
        for _, param in local.named_parameters():
            param.normal_(0, 0.05 if param.dim() > 1 else 0.1)
    dense = Magi2RefinerTransformer(Magi2RefinerConfig(arch_config=Magi2RefinerArchConfig(**arch,
                                                                                          local_attn_layers=())))
    dense.load_state_dict(local.state_dict())

    gen = torch.Generator().manual_seed(1)
    video = torch.randn(48, 6, 4, 6, generator=gen)
    packed = pack_refiner(video, torch.randn(5, 32, generator=gen), (2, 2, 2))
    kwargs = dict(coords_mapping=packed.coords, modality_mapping=packed.modality, video_shape=packed.video_shape)
    with torch.no_grad(), set_forward_context(current_timestep=0, attn_metadata=None):
        out = local(packed.tokens, **kwargs)
        full = dense(packed.tokens, **kwargs)
    assert out.shape == (packed.tokens.shape[0], 64)
    assert torch.isfinite(out).all()
    # The window changes the output (the grid has blocks outside each other's window).
    assert not torch.allclose(out, full, atol=1e-3)
    # Text rows produce no output.
    assert (out[packed.modality == Modality.TEXT] == 0).all()


class _NoopScheduler:

    def set_timesteps(self, *args, **kwargs) -> None:
        pass


@pytest.mark.skipif(not torch.cuda.is_available(), reason="moves weights between the GPU and host memory")
def test_preview_stays_on_host_through_decode_until_reload(monkeypatch):
    """After refining, only the refiner returns to host memory: the preview DiT stays there (so the
    Turbo VAE decode has the GPU) until Magi2PreviewReloadStage runs before the next denoising."""
    from types import SimpleNamespace

    from fastvideo.pipelines.basic.magi2 import refiner as refiner_module
    from fastvideo.pipelines.basic.magi2.refiner import Magi2PreviewReloadStage, Magi2RefinerStage

    device = torch.device("cuda", torch.cuda.current_device())
    monkeypatch.setattr(refiner_module, "get_local_torch_device", lambda: device)
    preview = torch.nn.Linear(8, 8).to(device)
    refiner = torch.nn.Linear(8, 8).to(device)
    refiner.arch = SimpleNamespace(window_block_size=(2, 2, 2))
    stage = Magi2RefinerStage(refiner, _NoopScheduler(), preview_transformer=preview, pin_memory=False)
    assert refiner.weight.device.type == "cpu"  # waits on the host until the first refinement

    def sample(latent, *args, **kwargs):
        assert preview.weight.device.type == "cpu" and refiner.weight.device.type == "cuda"
        return latent

    monkeypatch.setattr(stage, "_sample", sample)
    args = SimpleNamespace(pipeline_config=SimpleNamespace(refiner_height=64,
                                                           refiner_width=96,
                                                           refiner_num_inference_steps=1,
                                                           refiner_guidance_scale=2.0,
                                                           refiner_noise_level=0,
                                                           refiner_flow_shift=5.0),
                           refine_num_inference_steps=None,
                           refine_guidance_scale=None,
                           refine_noise_path=None)
    batch = SimpleNamespace(latents=torch.zeros(1, 4, 2, 2, 3),
                            prompt_embeds=[torch.zeros(1, 3, 8)],
                            negative_prompt_embeds=[torch.zeros(1, 2, 8)],
                            generator=None,
                            fps=12.5,
                            extra={})
    batch = stage.forward(batch, args)
    assert batch.latents.shape == (1, 4, 3, 4, 6)
    assert preview.weight.device.type == "cpu" and refiner.weight.device.type == "cpu"

    reload_stage = Magi2PreviewReloadStage(stage)
    assert reload_stage.forward(batch, args) is batch
    assert preview.weight.device.type == "cuda" and preview.bias.device.type == "cuda"
    assert refiner.weight.device.type == "cpu"
    reload_stage.forward(batch, args)  # already on the GPU: no-op
    assert preview.weight.device.type == "cuda"


class _TinyTurboVAE(torch.nn.Module):
    dtype = torch.float32

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        b, _, t, h, w = latents.shape
        return torch.linspace(-1.2, 1.2, b * 3 * t * h * w, device=latents.device).reshape(b, 3, t, h, w)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_decoding_hands_back_host_uint8_with_the_parent_quantization():
    # The main process must not quantize a CUDA output itself: its allocator would keep the
    # memory on GPU 0 (7.4 GB at 1080p) and the next request runs out of memory.
    from types import SimpleNamespace

    from fastvideo.pipelines.basic.magi2.refiner import Magi2DecodingStage
    from fastvideo.utils import pixels_to_uint8

    stage = Magi2DecodingStage(vae=None, turbo_vae=_TinyTurboVAE())
    args = SimpleNamespace(model_loaded={"vae": True}, output_type="pil", vae_cpu_offload=False)
    batch = SimpleNamespace(latents=torch.zeros(1, 4, 3, 2, 5, device="cuda"), return_trajectory_decoded=False)
    expected = pixels_to_uint8(stage.decode(batch.latents, args).float()).cpu()

    out = stage.forward(batch, args).output

    assert out.device.type == "cpu" and out.dtype == torch.uint8
    assert torch.equal(out, expected)


@pytest.mark.parametrize(("version", "capability", "slow"), [
    (91002, (9, 0), True),
    (92000, (9, 0), False),
    (92400, (9, 0), False),
    (91002, (10, 0), False),
    (None, (9, 0), False),
])
def test_slow_cudnn_for_turbo_vae_flags_old_cudnn_on_hopper(monkeypatch, version, capability, slow):
    # On H100 the 1080p Turbo VAE decode took 630 s with cuDNN 9.10.2 and 13 s with 9.20 or newer.
    from fastvideo.pipelines.basic.magi2.refiner import slow_cudnn_for_turbo_vae

    monkeypatch.setattr(torch.backends.cudnn, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: version)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)

    assert slow_cudnn_for_turbo_vae(torch.device("cuda", 0)) == (version if slow else None)
    assert slow_cudnn_for_turbo_vae(torch.device("cpu")) is None
