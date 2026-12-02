# SPDX-License-Identifier: Apache-2.0
"""Check PJiT attention layouts against masked SDPA using a tiny CPU or CUDA model."""

import pytest
import torch

from fastvideo import envs
from fastvideo.attention.backends.abstract import PackedAttentionMetadata
from fastvideo.attention.backends.sdpa import SDPABackend
from fastvideo.configs.models.dits.pjit import PJiTArchConfig, PJiTConfig
from fastvideo.models.dits import pjit
from fastvideo.platforms import AttentionBackendEnum


class _PackedSDPABackend(SDPABackend):
    """Run the Flash packing path on CPU with shared SDPA as the numerical backend."""

    @staticmethod
    def get_name():
        return "FLASH_ATTN"


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.inference_mode()
def test_pjit_flash_attention_keeps_guidance_branches_separate(monkeypatch, device):
    if device == "cuda":
        if not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability()[0] < 8:
            pytest.skip("Requires an NVIDIA GPU with native BF16 support")
        pytest.importorskip("flash_attn")
        from fastvideo.attention.backends.flash_attn import FlashAttentionBackend
        backend = FlashAttentionBackend
    else:
        backend = _PackedSDPABackend

    # Keep the release's head width (128) while using just two heads and two trunk blocks.
    arch = PJiTArchConfig(dim=256, num_heads=2, num_layers=2, ffn_dim=96, refiner_blocks=1, refiner_ffn_dim=72,
                          adaln_rank=8, text_dim=12, text_len=7, freq_dim=16, bottleneck_dim=8, patch=(1, 4, 4),
                          rope_max_positions=16)
    torch.manual_seed(2075)
    dense = pjit.PyramidJiT(PJiTConfig(arch_config=arch, _resolved_attention_backend=AttentionBackendEnum.TORCH_SDPA))
    for name, parameter in dense.named_parameters():
        if name.endswith("weight") and "norm" in name:
            parameter.fill_(1.)
        else:
            parameter.normal_(std=.05)
    if device == "cpu":
        monkeypatch.setattr(pjit, "get_attn_backend", lambda *args, **kwargs: backend)
    with envs.FASTVIDEO_NVFP4_FA4.override(True):
        flash = pjit.PyramidJiT(PJiTConfig(arch_config=arch, _resolved_attention_backend=AttentionBackendEnum.FLASH_ATTN))
    flash.load_state_dict(dense.state_dict())
    dense.to(device).eval()
    flash.to(device).eval()
    assert isinstance(flash.blocks[0].attn.impl, backend.get_impl_cls())

    inputs = dict(x_t=torch.randn(2, 3, 1, 8, 12, device=device), text=torch.randn(2, 7, 12, device=device),
                  text_lens=torch.tensor([6, 2], dtype=torch.int32, device=device),
                  t=torch.tensor([1000, 720], device=device))
    # Four of Linum's five trained sizes are patch-aligned; avoid copying
    # the entire pixel tensor on every denoising step.
    def check_pixel_storage(module, args):
        assert args[0].data_ptr() == inputs["x_t"].data_ptr()

    flash.patch_embed.register_forward_pre_hook(check_pixel_storage)
    with torch.autocast(device, dtype=torch.bfloat16):
        expected = dense(**inputs)

    calls = []
    impl_cls = backend.get_impl_cls()
    original_forward = impl_cls.forward

    def record_forward(impl, query, key, value, attn_metadata):
        assert query.dtype == key.dtype == value.dtype == torch.bfloat16
        lengths = None
        if attn_metadata is not None:
            assert isinstance(attn_metadata, PackedAttentionMetadata)
            lengths = attn_metadata.packed_sequence.query_lengths
        calls.append((tuple(query.shape[:2]), lengths))
        return original_forward(impl, query, key, value, attn_metadata)

    monkeypatch.setattr(impl_cls, "forward", record_forward)
    with torch.autocast(device, dtype=torch.bfloat16):
        actual = flash(**inputs)

    # The two captions have 6 and 2 valid tokens. Joint attention adds
    # six image tokens to each, preserving the two document boundaries.
    assert calls == [((2, 6), None), ((1, 8), (6, 2)), ((1, 20), (12, 8)), ((1, 20), (12, 8))]
    torch.testing.assert_close(actual, expected, rtol=.02, atol=.02)
