import pytest
import torch
import triton

from fastvideo_kernel.triton_kernels.sla_triton import _attn_bwd_preprocess

BLOCK_M = 64


def _run_preprocess(o_s: torch.Tensor, do_s: torch.Tensor) -> torch.Tensor:
    batch, heads, seq_len, head_dim = o_s.shape
    deltas = torch.empty((batch, heads, seq_len), dtype=torch.float32, device=o_s.device)
    grid = (triton.cdiv(seq_len, BLOCK_M), batch * heads)
    _attn_bwd_preprocess[grid](o_s, do_s, deltas, seq_len, head_dim, BLOCK_M)
    return deltas


def _fp32_reference(o_s: torch.Tensor, do_s: torch.Tensor) -> torch.Tensor:
    return (o_s.float() * do_s.float()).sum(dim=-1)


@pytest.mark.cuda
def test_bwd_preprocess_fp16_accumulation_overflow() -> None:
    o_s = torch.full((2, 16, 4096, 128), 24.0, dtype=torch.float16, device="cuda")
    do_s = torch.full_like(o_s, 24.0)

    deltas = _run_preprocess(o_s, do_s)

    assert torch.isfinite(deltas).all()
    torch.testing.assert_close(deltas, _fp32_reference(o_s, do_s), rtol=0.0, atol=0.0)


@pytest.mark.cuda
def test_bwd_preprocess_fp16_product_overflow() -> None:
    o_s = torch.zeros((1, 1, BLOCK_M, 128), dtype=torch.float16, device="cuda")
    do_s = torch.zeros_like(o_s)
    o_s[..., 0] = 300.0
    do_s[..., 0] = 300.0

    deltas = _run_preprocess(o_s, do_s)

    assert torch.isfinite(deltas).all()
    torch.testing.assert_close(deltas, _fp32_reference(o_s, do_s), rtol=0.0, atol=0.0)


@pytest.mark.cuda
def test_bwd_preprocess_bf16_accuracy_against_fp32_reference() -> None:
    generator = torch.Generator(device="cuda").manual_seed(0)
    o_s = torch.randn((2, 8, 1024, 128), generator=generator, dtype=torch.float32, device="cuda")
    do_s = torch.randn((2, 8, 1024, 128), generator=generator, dtype=torch.float32, device="cuda")
    o_s = (o_s * 4.0).to(torch.bfloat16)
    do_s = (do_s * 4.0).to(torch.bfloat16)

    deltas = _run_preprocess(o_s, do_s)

    torch.testing.assert_close(deltas, _fp32_reference(o_s, do_s), rtol=1e-4, atol=1e-3)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_bwd_preprocess_partial_block(dtype: torch.dtype) -> None:
    generator = torch.Generator(device="cuda").manual_seed(1)
    shape = (1, 2, BLOCK_M + 2, 128)
    o_s = torch.randn(shape, generator=generator, dtype=torch.float32, device="cuda").to(dtype)
    do_s = torch.randn(shape, generator=generator, dtype=torch.float32, device="cuda").to(dtype)

    deltas = _run_preprocess(o_s, do_s)

    torch.testing.assert_close(deltas, _fp32_reference(o_s, do_s), rtol=1e-4, atol=1e-3)
