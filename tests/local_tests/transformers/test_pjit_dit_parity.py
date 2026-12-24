# SPDX-License-Identifier: Apache-2.0
"""Tiny Pyramid-JiT checkpoint parity against Linum's independent implementation.

Put the Linum-AI/pjit-21k checkout (95403933f3727abe947977c75915a53292e1d841)
on PYTHONPATH or set PJIT_REFERENCE_ROOT to its directory. MPS uses a CPU reference for
the fp64/complex128 operations. CUDA compares both implementations on the same device.
"""
import os

import pytest
import torch

from fastvideo.configs.models.dits.pjit import PJiTArchConfig, PJiTConfig
from fastvideo.models.dits.pjit import PyramidJiT
from fastvideo.platforms import AttentionBackendEnum


PARITY_SCOPE = "implementation_subcomponent"


@pytest.mark.parametrize(("device", "bf16", "backend"), [
    pytest.param("cpu", False, "TORCH_SDPA", id="cpu-fp32"),
    pytest.param("cpu", True, "TORCH_SDPA", id="cpu-bf16"),
    pytest.param("mps", False, "TORCH_SDPA", id="mps-fp32"),
    pytest.param("mps", True, "TORCH_SDPA", id="mps-bf16"),
    pytest.param("cuda", True, "TORCH_SDPA", id="cuda-bf16-sdpa"),
    pytest.param("cuda", True, "FLASH_ATTN", id="cuda-bf16-flash"),
])
def test_pjit_dit_against_linum(device, bf16, backend, monkeypatch):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and (not torch.cuda.is_available() or torch.version.hip is not None
                             or torch.cuda.get_device_capability()[0] < 8):
        pytest.skip("Requires an NVIDIA GPU with native BF16 support")
    if backend == "FLASH_ATTN":
        pytest.importorskip("flash_attn", reason="Install flash-attn to exercise the CUDA FlashAttention backend")
        from fastvideo.attention.backends.flash_attn import FlashAttentionBackend as selected_backend
    else:
        from fastvideo.attention.backends.sdpa import SDPABackend as selected_backend
    if root := os.environ.get("PJIT_REFERENCE_ROOT"):
        monkeypatch.syspath_prepend(root)
    official = pytest.importorskip("pjit_21k", reason="add the official Linum-AI/pjit-21k checkout to PYTHONPATH")
    from pjit_21k.config import PyramidJiTConfig

    torch.manual_seed(2075)
    # CUDA exercises the released 128-wide heads with a small number of tokens and layers.
    arch = dict(dim=256 if device == "cuda" else 48, num_heads=2, num_layers=2, ffn_dim=96,
                refiner_blocks=1, refiner_ffn_dim=72,
                adaln_rank=8, text_dim=12, text_len=7, freq_dim=16, bottleneck_dim=8, patch=(1, 4, 4),
                rope_max_positions=16)

    official.set_attention_backend("sdpa")
    reference = official.PyramidJiT(PyramidJiTConfig(**arch)).eval()
    config = PJiTConfig(arch_config=PJiTArchConfig(**arch), _resolved_attention_backend=AttentionBackendEnum[backend])
    # Exercise strict loading and explicit CPU RoPE initialization under the
    # same meta-construction pattern used to load the release.
    with torch.device("meta"):
        candidate = PyramidJiT(config)
    assert isinstance(candidate.blocks[0].attn.impl, selected_backend.get_impl_cls()), f"Expected {backend} dispatch"
    candidate.load_state_dict(reference.state_dict(), strict=True, assign=True)
    candidate = candidate.to(device).eval()
    # Odd image dimensions require patch padding/cropping. Different caption
    # lengths exercise masking independently in positive and negative branches.
    inputs = dict(x_t=torch.randn(2, 3, 1, 9, 14), text=torch.randn(2, 7, 12),
                  text_lens=torch.tensor([6, 2], dtype=torch.int32), t=torch.tensor([1000, 720]))
    check_layers = ("image_refiner.0", "text_refiner.0", "blocks.0", "blocks.1")

    def run(model, target_device):
        activations = {}
        handles = [model.get_submodule(name).register_forward_hook(
            lambda _m, _inputs, output, name=name: activations.update({name: output.detach().cpu()}))
                   for name in check_layers]
        with torch.inference_mode(), torch.autocast(target_device, dtype=torch.bfloat16, enabled=bf16):
            output = model(**{key: x.to(target_device) for key, x in inputs.items()})
        for handle in handles:
            handle.remove()
        activations["output"] = output.cpu()
        return activations

    reference_device = "cuda" if device == "cuda" else "cpu"
    expected = run(reference.to(reference_device), reference_device)
    actual = run(candidate, device)
    assert actual["output"].shape == inputs["x_t"].shape
    for name in actual:
        # BF16 reductions depend on the device kernels. CPU uses the same
        # kernels on both sides and permits a tighter tolerance.
        atol, rtol = (2e-2, 1e-2) if bf16 and device != "cpu" else (1e-5, 1e-5)
        torch.testing.assert_close(actual[name], expected[name], atol=atol, rtol=rtol, msg=lambda m: f"{name}: {m}")
