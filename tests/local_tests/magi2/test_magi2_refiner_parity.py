# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 1080p refiner parity against the official code (reduced size).

* Packing: ``pack_refiner`` / ``unpack_refiner`` against the official
  ``Magi2RefinerDataProxy`` (tokens, RoPE coordinates, modality, window-block
  token order and its inverse) on a ragged block grid.
* Window mask: the FlexAttention block mask against the official
  ``(q_range, k_range)`` pairs, densely on small layouts and row-sampled on
  the 1080p layout.
* Noise schedule: ``zero_snr_sigmas`` and the re-noised initial latent against
  the release's ``ZeroSNRDDPMDiscretization`` and its sampling code.
* Model: a reduced refiner with identical random weights, fed by each side's
  own packer, is bit-identical to the official one when both run the same
  attention kernel (the official window attention goes through FlexAttention
  on the mask spelled out from its own ranges).

Requires the official checkout (``MAGI2_OFFICIAL_REF_DIR``) and CUDA.
"""

from __future__ import annotations

import ast
import math
import types

import numpy as np
import pytest
import torch
import torch._dynamo
import torch.nn.functional as F

from tests.local_tests.magi2._common import diff_stats, dist_single_rank, require_cuda

__all__ = ["dist_single_rank"]

# Reduced refiner: same structure as the release (multi-modality layers at both
# ends, window attention in every layer, attention gating, GQA, head_dim 128
# for the same RoPE split), smaller widths, and a block grid small enough for
# the window to matter.
TINY_ARCH = dict(
    num_layers=4,
    hidden_size=512,
    head_dim=128,
    num_query_groups=2,
    text_in_channels=96,
    mm_layers=(0, 3),
    local_attn_layers=(0, 1, 2, 3),
    window_block_size=(2, 2, 2),
    window_block_radius=(1, 1, 1),
)
TINY_VIDEO = (9, 7, 10)
TINY_TEXT = 13

RELEASE_WINDOW = dict(block_t_size=8, block_size=4, radius=(2, 2, 2))


def _attn_config(block_size, radius) -> dict:
    """The data-proxy ``attn_config`` of ``configs/magi2_refiner.json``."""
    assert block_size[1] == block_size[2], "the release proxy uses one spatial block size"
    return {
        "mode": "window",
        "block_t_size": block_size[0],
        "block_size": block_size[1],
        "window": {
            "level": "block",
            "block_mode": "grid",
            "block_t_radius": radius[0],
            "block_h_radius": radius[1],
            "block_w_radius": radius[2],
            "win_size": 384,
            "frame_receptive_field": -1,
            "auto_range_merge": True,
            "sparse_load": False,
            "full_attn_layers": [],
        },
    }


@pytest.fixture(scope="module")
def official():
    from tests.local_tests.helpers.magi2_official import import_official, import_official_refiner
    return {
        "model": import_official_refiner("inference.model.magi2_refiner"),
        "proxy": import_official_refiner("inference.pipeline.refiner_data_proxy"),
        "config": import_official("inference.common.magi2_config"),
    }


def _official_proxy(official, block_size, radius):
    cfg = official["config"].Magi2RefinerDataProxyConfig(t_patch_size=1,
                                                         patch_size=1,
                                                         frame_receptive_field=11,
                                                         spatial_rope_interpolation="extra",
                                                         coords_style="v1",
                                                         text_offset=0,
                                                         attn_config=_attn_config(block_size, radius))
    return official["proxy"].Magi2RefinerDataProxy(cfg)


def _official_inputs(latent: torch.Tensor, text: torch.Tensor):
    """``_forward_magi2_refiner``'s ``EvalInput`` with no audio (``audio_noise_scale < 0``)."""
    device = latent.device
    empty_audio = torch.zeros(1, 0, 64, dtype=torch.float32, device=device)
    return types.SimpleNamespace(
        x_t=latent,
        audio_x_t=empty_audio,
        audio_feat_len=torch.tensor([0]),
        txt_feat=text.to(torch.float32),
        txt_feat_len=torch.tensor([text.shape[1]]),
        ref_audio_feat=empty_audio,
        ref_audio_feat_len=torch.tensor([0]),
        ref_video_feat=torch.empty_like(latent),
        ref_video_feat_len=torch.tensor([0]),
    )


def _inputs(video_shape, text_len, text_dim, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    latent = torch.randn(1, 48, *video_shape, device="cuda", generator=gen)
    text = torch.randn(1, text_len, text_dim, device="cuda", generator=gen).bfloat16()
    return latent, text


# --------------------------------------------------------------------------
# Packing
# --------------------------------------------------------------------------


@pytest.mark.parametrize("video_shape,block_size", [(TINY_VIDEO, (2, 2, 2)), ((17, 6, 9), (8, 4, 4))])
def test_magi2_refiner_packing_matches_official(official, video_shape, block_size):
    require_cuda()
    from fastvideo.pipelines.basic.magi2.refiner import pack_refiner, unpack_refiner
    latent, text = _inputs(video_shape, TINY_TEXT, 96)
    proxy = _official_proxy(official, block_size, (1, 1, 1))
    x, coords, modality, _, handler = proxy.process_input(_official_inputs(latent, text))

    packed = pack_refiner(latent[0], text[0].float(), block_size)
    assert torch.equal(packed.tokens, x)
    assert torch.equal(packed.coords, coords)
    assert torch.equal(packed.modality, modality.to(packed.modality.dtype))
    assert torch.equal(packed.restore_order, proxy.get_saved_data("token_restore_order"))

    out = torch.randn(x.shape[0], 64, device="cuda")
    ref_video, ref_audio = proxy.process_output(out)
    assert ref_audio.numel() == 0
    ours = unpack_refiner(packed, out)
    assert torch.equal(ours, ref_video[0, :48] if ref_video.dim() == 5 else ref_video[:48])


# --------------------------------------------------------------------------
# Window mask
# --------------------------------------------------------------------------


def _ranges_mask_rows(q_ranges, k_ranges, rows: torch.Tensor, length: int) -> torch.Tensor:
    """Rows of the boolean mask spelled out by ``(q_range, k_range)`` pairs (union of the pairs)."""
    q_ranges, k_ranges = q_ranges.to(rows.device).long(), k_ranges.to(rows.device).long()
    hit = (rows[:, None] >= q_ranges[None, :, 0]) & (rows[:, None] < q_ranges[None, :, 1])
    row_idx, range_idx = hit.nonzero(as_tuple=True)
    # Coverage count per key: +1 at k_start, -1 at k_end, prefix-summed.
    delta = torch.zeros(rows.numel(), length + 1, dtype=torch.int32, device=rows.device)
    ones = torch.ones_like(row_idx, dtype=torch.int32)
    delta.index_put_((row_idx, k_ranges[range_idx, 0]), ones, accumulate=True)
    delta.index_put_((row_idx, k_ranges[range_idx, 1]), -ones, accumulate=True)
    return delta.cumsum(dim=1)[:, :length] > 0


@pytest.mark.parametrize("video_shape,block_size,radius,text_len", [
    (TINY_VIDEO, (2, 2, 2), (1, 1, 1), TINY_TEXT),
    ((17, 13, 22), (8, 4, 4), (2, 2, 2), 37),
    ((5, 4, 4), (8, 4, 4), (2, 2, 2), 3),
])
def test_magi2_refiner_window_mask_matches_official_ranges(official, video_shape, block_size, radius, text_len):
    require_cuda()
    from fastvideo.models.dits.magi2.window_attention import (Magi2WindowLayout, build_window_block_mask,
                                                              dense_window_mask, padded_length)
    from torch.nn.attention.flex_attention import create_block_mask
    latent, text = _inputs(video_shape, text_len, 96)
    proxy = _official_proxy(official, block_size, radius)
    x, _, _, _, handler = proxy.process_input(_official_inputs(latent, text))
    length = x.shape[0]
    rows = torch.arange(length, device="cuda")
    ref = _ranges_mask_rows(handler.q_ranges, handler.k_ranges, rows, length)

    layout = Magi2WindowLayout(video_shape, block_size, radius, length)
    padded = padded_length(length)
    dense = dense_window_mask(layout, padded, torch.device("cuda"))
    assert torch.equal(dense[:length, :length], ref)
    # Padding keys are invisible to real queries.
    assert not dense[:length, length:].any()

    # The analytic block mask equals the one FlexAttention derives from the dense mask.
    ours = build_window_block_mask(layout, padded, torch.device("cuda"))
    theirs = create_block_mask(lambda b, h, q, k: dense[q, k], None, None, padded, padded, device="cuda")
    for name in ("kv_num_blocks", "full_kv_num_blocks"):
        assert torch.equal(getattr(ours, name), getattr(theirs, name)), name
    for num, idx in (("kv_num_blocks", "kv_indices"), ("full_kv_num_blocks", "full_kv_indices")):
        n = getattr(ours, num)[0, 0]
        a, b = getattr(ours, idx)[0, 0], getattr(theirs, idx)[0, 0]
        for row in range(n.numel()):
            assert torch.equal(a[row, :n[row]], b[row, :n[row]]), (idx, row)


def test_magi2_refiner_window_mask_1080p_rows(official):
    """The release's 1080p layout (63 x 68 x 120 latents, 640 text tokens), sampled rows."""
    require_cuda()
    from fastvideo.models.dits.magi2.window_attention import (Magi2WindowLayout, _allowed, _token_tables,
                                                              padded_length)
    video_shape, text_len = (63, 68, 120), 640
    block_size, radius = (8, 4, 4), (2, 2, 2)
    latent, text = _inputs(video_shape, text_len, 96)
    proxy = _official_proxy(official, block_size, radius)
    x, _, _, _, handler = proxy.process_input(_official_inputs(latent, text))
    length = x.shape[0]
    gen = torch.Generator(device="cuda").manual_seed(0)
    rows = torch.cat([
        torch.randint(0, length, (192, ), device="cuda", generator=gen),
        torch.arange(length - text_len - 2, length, device="cuda"),
    ])
    ref = _ranges_mask_rows(handler.q_ranges, handler.k_ranges, rows, length)
    layout = Magi2WindowLayout(video_shape, block_size, radius, length)
    key = torch.stack(_token_tables(layout, padded_length(length), torch.device("cuda")), dim=-1)
    ours = _allowed(key[rows][:, None], key[None, :length], radius)
    assert torch.equal(ours, ref)


# --------------------------------------------------------------------------
# Noise schedule and initial latent
# --------------------------------------------------------------------------


def _official_zero_snr():
    """``ZeroSNRDDPMDiscretization`` from the official ``inference_engine.py``, compiled on its own."""
    from tests.local_tests.helpers.magi2_official import official_dir
    path = official_dir() / "inference" / "pipeline" / "inference_engine.py"
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ZeroSNRDDPMDiscretization")
    scope = {"np": np, "torch": torch}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope["ZeroSNRDDPMDiscretization"]


def test_magi2_refiner_sigmas_match_official():
    from fastvideo.pipelines.basic.magi2.refiner import zero_snr_sigmas
    ref = _official_zero_snr()()(1000, do_append_zero=False, flip=True)
    assert torch.equal(zero_snr_sigmas(), ref)


def test_magi2_refiner_initial_latent_matches_official():
    """``evaluate_magi2_refiner_with_latent`` up to the first step, on the 1080p shape."""
    require_cuda()
    from fastvideo.pipelines.basic.magi2.refiner import refiner_initial_latent
    gen = torch.Generator(device="cuda").manual_seed(3)
    preview = torch.randn(1, 48, 32, 32, 56, device="cuda", generator=gen)
    noise = torch.randn(1, 48, 63, 68, 120, device="cuda", generator=gen)
    sigmas = _official_zero_snr()()(1000, do_append_zero=False, flip=True)
    ref = F.interpolate(preview, size=(63, 68, 120), mode="trilinear", align_corners=True)
    sigma = sigmas.to(ref.device)[220]
    ref = ref * sigma + noise * (1 - sigma**2)**0.5
    ours = refiner_initial_latent(preview, 1088, 1920, 220, noise)
    assert torch.equal(ours, ref)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


def _tiny_configs():
    from fastvideo.configs.models.dits.magi2_refiner import Magi2RefinerArchConfig, Magi2RefinerConfig
    from tests.local_tests.helpers.magi2_official import official_refiner_config
    ours = Magi2RefinerConfig(arch_config=Magi2RefinerArchConfig(**TINY_ARCH))
    ref = official_refiner_config(
        num_layers=TINY_ARCH["num_layers"],
        hidden_size=TINY_ARCH["hidden_size"],
        head_dim=TINY_ARCH["head_dim"],
        num_query_groups=TINY_ARCH["num_query_groups"],
        text_in_channels=TINY_ARCH["text_in_channels"],
        mm_layers=list(TINY_ARCH["mm_layers"]),
        local_attn_layers=list(TINY_ARCH["local_attn_layers"]),
        post_norm_layers=[],
    )
    return ours, ref


@torch.no_grad()
def _randomize_(module: torch.nn.Module, seed: int = 0) -> None:
    gen = torch.Generator().manual_seed(seed)
    for name, tensor in sorted(module.state_dict(keep_vars=True).items()):
        if name.endswith("rope.bands"):
            continue
        if name.endswith("norm.weight"):
            value = 0.1 * torch.randn(tensor.shape, generator=gen)
        elif tensor.dim() >= 2:
            value = torch.randn(tensor.shape, generator=gen) / tensor.shape[-1]**0.5
        else:
            value = 0.02 * torch.randn(tensor.shape, generator=gen)
        tensor.data.copy_(value.to(tensor.dtype))


def _build_pair(official):
    from fastvideo.models.dits.magi2 import Magi2RefinerTransformer
    our_cfg, ref_cfg = _tiny_configs()
    ref = official["model"].Transformer(ref_cfg)
    _randomize_(ref)
    ours = Magi2RefinerTransformer(our_cfg)
    missing, unexpected = ours.load_state_dict(ref.state_dict(), strict=True)
    assert not missing and not unexpected
    return ref.cuda().eval(), ours.cuda().eval()


def test_magi2_refiner_state_dict_matches_official(dist_single_rank, official):
    from fastvideo.models.dits.magi2 import Magi2RefinerTransformer
    our_cfg, ref_cfg = _tiny_configs()
    ref_sd = official["model"].Transformer(ref_cfg).state_dict()
    our_sd = Magi2RefinerTransformer(our_cfg).state_dict()
    assert set(ref_sd) == set(our_sd)
    for name, tensor in ref_sd.items():
        assert our_sd[name].shape == tensor.shape, name
        assert our_sd[name].dtype == tensor.dtype, name


@pytest.fixture
def exact_mode(monkeypatch):
    import torch._dynamo

    from tests.local_tests.helpers.magi2_official import use_flex_window_attention
    monkeypatch.setattr(torch._dynamo.config, "disable", True)
    use_flex_window_attention(monkeypatch)
    yield


def _run_official(official, ref, latent, text, block_size, radius):
    proxy = _official_proxy(official, block_size, radius)
    out = ref(*proxy.process_input(_official_inputs(latent, text)))
    video, _ = proxy.process_output(out)
    return video


def _run_ours(ours, latent, text, block_size):
    from fastvideo.forward_context import set_forward_context
    from fastvideo.pipelines.basic.magi2.refiner import pack_refiner, unpack_refiner
    packed = pack_refiner(latent[0], text[0].float(), block_size)
    with set_forward_context(current_timestep=0, attn_metadata=None):
        out = ours(packed.tokens,
                   coords_mapping=packed.coords,
                   modality_mapping=packed.modality,
                   video_shape=packed.video_shape)
    return unpack_refiner(packed, out).unsqueeze(0)


@torch.no_grad()
def test_magi2_refiner_tiny_forward_bitwise(dist_single_rank, official, exact_mode):
    require_cuda()
    ref, ours = _build_pair(official)
    block_size, radius = TINY_ARCH["window_block_size"], TINY_ARCH["window_block_radius"]
    latent, text = _inputs(TINY_VIDEO, TINY_TEXT, TINY_ARCH["text_in_channels"])
    ref_out = _run_official(official, ref, latent, text, block_size, radius)
    our_out = _run_ours(ours, latent, text, block_size)
    ref_out = ref_out.reshape(our_out.shape)
    print(f"[magi2 refiner tiny bitwise] {diff_stats(our_out, ref_out)}")
    assert torch.equal(our_out, ref_out)


@torch.no_grad()
def test_magi2_refiner_tiny_forward_vs_release_fallback(dist_single_rank, official, monkeypatch):
    """Against the release's own non-Hopper window attention (FA2 per range plus LSE merge, here an fp32
    stand-in for FA2) instead of the shared kernel: equal up to bf16 attention rounding."""
    require_cuda()
    from tests.local_tests.helpers.magi2_official import use_release_fallback_attention
    use_release_fallback_attention(monkeypatch)
    ref, ours = _build_pair(official)
    block_size, radius = TINY_ARCH["window_block_size"], TINY_ARCH["window_block_radius"]
    latent, text = _inputs(TINY_VIDEO, TINY_TEXT, TINY_ARCH["text_in_channels"])
    # The official forward is wrapped in torch.compile; run it eager. The port
    # runs as in production (compiled FlexAttention on CUDA).
    with torch._dynamo.config.patch(disable=True):
        ref_out = _run_official(official, ref, latent, text, block_size, radius)
    our_out = _run_ours(ours, latent, text, block_size).reshape(ref_out.shape)
    stats = diff_stats(our_out, ref_out)
    # Noise floor: the official model itself with bf16 FlexAttention instead of
    # the fp32 FA2 stand-in.
    from tests.local_tests.helpers.magi2_official import flex_attention_from_ranges
    monkeypatch.setattr(official["model"], "flex_flash_attn_func", flex_attention_from_ranges)
    with torch._dynamo.config.patch(disable=True):
        floor_out = _run_official(official, ref, latent, text, block_size, radius)
    floor = diff_stats(floor_out, ref_out)
    print(f"[magi2 refiner tiny vs release fallback] port {stats} official-with-flex {floor}")
    assert stats["rel_l2"] < 2 * floor["rel_l2"] + 1e-4


def test_magi2_refiner_tiny_config_is_window_sized():
    # Guard: the tiny grid must have more blocks than the window covers, or
    # the window mask would be dense and the test would not exercise it.
    grid = [math.ceil(n / b) for n, b in zip(TINY_VIDEO, TINY_ARCH["window_block_size"])]
    assert all(g > 2 * r + 1 for g, r in zip(grid, TINY_ARCH["window_block_radius"]))
