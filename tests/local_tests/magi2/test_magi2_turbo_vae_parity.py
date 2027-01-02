# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 Turbo VAE decoder parity with the released weights.

The official ``TurboVAED`` is built by the release's ``get_turbo_vaed`` from
``turbo_vae/TurboV3-Wan22-TinyShallow_7_7.json`` and ``checkpoint.ckpt`` (EMA
weights, bf16, as ``inference_engine`` does); the port loads the converter's
``turbo_vae/``. Both decode the same bf16 latents with the sliding-window
decode (first chunk 7, step 7) and must agree bit for bit, including clips
whose length needs padding and single-chunk clips.

``decode`` is ``magi_compile``d in the release; here both sides run eager.

Environment: ``MAGI2_RELEASE_DIR``, ``MAGI2_FASTVIDEO_DIR``,
``MAGI2_OFFICIAL_REF_DIR`` (see ``README.md``).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from tests.local_tests.magi2._common import diff_stats, require_cuda

_ROOT = Path(__file__).resolve().parents[4]
RELEASE_DIR = Path(os.environ.get("MAGI2_RELEASE_DIR", _ROOT / "magi2-weights" / "MAGI-2-preview"))
FASTVIDEO_DIR = Path(os.environ.get("MAGI2_FASTVIDEO_DIR", _ROOT / "magi2-weights" / "MAGI-2-preview-FastVideo"))


@pytest.fixture(scope="module")
def decoders():
    require_cuda()
    for path in (RELEASE_DIR / "turbo_vae" / "checkpoint.ckpt", FASTVIDEO_DIR / "turbo_vae"):
        if not path.exists():
            pytest.skip(f"{path} not found")
    from tests.local_tests.helpers.magi2_official import import_official_refiner
    turbo = import_official_refiner("inference.model.turbo_vaed")
    from fastvideo.models.vaes.magi2_turbo_vae import Magi2TurboVAE
    ref = turbo.get_turbo_vaed(str(RELEASE_DIR / "turbo_vae" / "TurboV3-Wan22-TinyShallow_7_7.json"),
                               str(RELEASE_DIR / "turbo_vae" / "checkpoint.ckpt"),
                               device="cuda",
                               weight_dtype=torch.bfloat16)
    ours = Magi2TurboVAE.from_pretrained(str(FASTVIDEO_DIR / "turbo_vae")).cuda().eval()
    return ref, ours


def test_magi2_turbo_vae_weights_match_official(decoders):
    ref, ours = decoders
    ref_sd = {k: v for k, v in ref.state_dict().items() if k.startswith("decoder.")}
    our_sd = ours.state_dict()
    assert set(our_sd) == set(ref_sd)
    for name, tensor in ref_sd.items():
        assert our_sd[name].dtype == tensor.dtype, name
        assert torch.equal(our_sd[name], tensor), name


@torch.no_grad()
@pytest.mark.parametrize("frames,height,width", [(7, 6, 8), (13, 6, 10), (21, 8, 6), (63, 4, 4)])
def test_magi2_turbo_vae_decode_bitwise(decoders, frames, height, width):
    ref, ours = decoders
    gen = torch.Generator(device="cuda").manual_seed(frames)
    z = torch.randn(1, 48, frames, height, width, device="cuda", generator=gen).bfloat16()
    ref_out = ref.decode(z)
    our_out = ours.decode(z)
    assert our_out.shape == ref_out.shape == (1, 3, 4 * (frames - 1) + 1, 16 * height, 16 * width)
    print(f"[magi2 turbo vae {frames}x{height}x{width}] {diff_stats(our_out, ref_out)}")
    assert torch.equal(our_out, ref_out)
