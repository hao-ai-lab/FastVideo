# SPDX-License-Identifier: Apache-2.0
"""Numeric parity test: FastVideo's KandinskyS2VTransformer3DModel vs. the
diffusers reference (see tests/local_tests/kandinsky_s2v/README.md).

The reference must be importable (from the installed `diffusers` if it provides
Kandinsky S2V, else from a `diffusers` checkout at
KANDINSKY_S2V_DIFFUSERS_REPO_PATH), and the transformer weights of an official
Diffusers repo must exist on disk. Absent either, this skips -- a skip is not a
verified pass.

One forward of one chunk with every input the transformer takes: a noisy
latent, the reference frame, all three FramePack memory scales (random, so the
memory path is exercised), text, pooled text and speech features.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

os.environ.setdefault("MASTER_ADDR", "localhost")
os.environ.setdefault("MASTER_PORT", "29517")
os.environ.setdefault("FASTVIDEO_ATTENTION_BACKEND", "TORCH_SDPA")
os.environ.setdefault("DIFFUSERS_ATTN_BACKEND", "native")

_DEFAULT_WEIGHTS_DIR = "official_weights/kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers"


def _resolve_transformer_path() -> Path:
    root = Path(os.getenv("KANDINSKY_S2V_DIFFUSERS_PATH", _DEFAULT_WEIGHTS_DIR))
    return Path(os.getenv("KANDINSKY_S2V_TRANSFORMER_PATH", str(root / "transformer")))


def import_diffusers_kandinsky_s2v():
    """The installed `diffusers` first, then a checkout at KANDINSKY_S2V_DIFFUSERS_REPO_PATH."""
    try:
        import diffusers
        if hasattr(diffusers, "KandinskyS2VTransformer3DModel"):
            return diffusers
    except ImportError:
        pass
    repo_path = os.getenv("KANDINSKY_S2V_DIFFUSERS_REPO_PATH")
    if not repo_path:
        return None
    src_path = str(Path(repo_path) / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    for name in [m for m in sys.modules if m == "diffusers" or m.startswith("diffusers.")]:
        sys.modules.pop(name)
    try:
        import diffusers
        return diffusers if hasattr(diffusers, "KandinskyS2VTransformer3DModel") else None
    except ImportError:
        return None


def test_kandinsky_s2v_transformer_parity():
    transformer_path = _resolve_transformer_path()
    if not transformer_path.exists():
        pytest.skip(f"Kandinsky S2V transformer weights not found at {transformer_path}")
    if not torch.cuda.is_available():
        pytest.skip("Kandinsky S2V transformer parity test requires CUDA.")
    diffusers = import_diffusers_kandinsky_s2v()
    if diffusers is None:
        pytest.skip("diffusers.KandinskyS2VTransformer3DModel is not importable: the installed diffusers lacks it "
                    "and KANDINSKY_S2V_DIFFUSERS_REPO_PATH is unset or doesn't resolve. See README.md.")
    from diffusers.modular_pipelines.kandinsky_s2v.before_denoise import memory_rope_pos
    from diffusers.modular_pipelines.kandinsky_s2v.modular_pipeline import audio_rope_pos

    from fastvideo.configs.models.dits import KandinskyS2VConfig
    from fastvideo.configs.pipelines import PipelineConfig
    from fastvideo.fastvideo_args import FastVideoArgs
    from fastvideo.models.loader.component_loader import TransformerLoader

    device = torch.device("cuda:0")
    dtype = torch.bfloat16

    # Pro is ~40 GB, so with a second GPU the reference goes there.
    ref_device = torch.device("cuda:1") if torch.cuda.device_count() > 1 else device
    # torch_dtype (not .to(dtype)) so the reference keeps its fp32 modules, as the pipeline loads it.
    reference = diffusers.KandinskyS2VTransformer3DModel.from_pretrained(transformer_path,
                                                                         torch_dtype=dtype).to(ref_device).eval()

    args = FastVideoArgs(
        model_path=str(transformer_path),
        dit_cpu_offload=False,
        dit_layerwise_offload=False,
        use_fsdp_inference=False,
        pipeline_config=PipelineConfig(dit_config=KandinskyS2VConfig(), dit_precision="bf16"),
    )
    args.device = device
    model = TransformerLoader().load(str(transformer_path), args).to(device).eval()

    # Same parameters, same dtypes.
    ref_params = dict(reference.named_parameters())
    fv_params = dict(model.named_parameters())
    assert sorted(ref_params) == sorted(fv_params)
    dtype_mismatch = [n for n in ref_params if ref_params[n].dtype != fv_params[n].dtype]
    assert not dtype_mismatch, f"dtype differs for {len(dtype_mismatch)} params, e.g. {dtype_mismatch[:5]}"
    value_mismatch = [n for n in ref_params if not torch.equal(ref_params[n].to(device), fv_params[n])]
    assert not value_mismatch, f"values differ for {len(value_mismatch)} params, e.g. {value_mismatch[:5]}"

    config = reference.config
    gen = torch.Generator(device="cpu").manual_seed(0)
    num_frames, height, width = 8, 16, 16
    num_audio_tokens = 1 + (num_frames - 1) * 4
    num_text_tokens = 23

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=gen).to(device=device, dtype=dtype)

    memory = [randn(bucket, height, width, config.in_visual_dim) for bucket in config.frame_buckets]  # [1x, 2x, 4x]
    patch = config.patch_size
    inputs = {
        "hidden_states": randn(1, num_frames, height, width, config.in_visual_dim),
        "encoder_hidden_states": randn(1, num_text_tokens, config.in_text_dim),
        "audio_hidden_states": randn(1, num_audio_tokens, config.in_audio_dim),
        "reference_hidden_states": randn(1, 1, height, width, config.in_visual_dim),
        "memory_hidden_states": tuple(m.unsqueeze(0) for m in reversed(memory)),
        "timestep": torch.tensor([750.0], device=device),
        "pooled_projections": randn(1, config.in_text_dim2),
        "visual_rope_pos": [
            torch.arange(num_frames, device=device),
            torch.arange(height // patch[1], device=device),
            torch.arange(width // patch[2], device=device),
        ],
        "reference_rope_pos": [
            torch.tensor([config.index_rope_ref_image], device=device),
            torch.arange(height // patch[1], device=device),
            torch.arange(width // patch[2], device=device),
        ],
        "memory_rope_pos": tuple(reversed(memory_rope_pos(config, memory, device))),
        "text_rope_pos": torch.arange(num_text_tokens, device=device),
        "audio_rope_pos": audio_rope_pos(num_audio_tokens, num_frames, device),
        "scale_factor": (1.0, 2.0, 2.0),
    }

    def to_ref(value):
        if isinstance(value, torch.Tensor):
            return value.to(ref_device)
        if isinstance(value, list | tuple):
            return type(value)(to_ref(v) for v in value)
        return value

    with torch.no_grad():
        expected = reference(**{k: to_ref(v) for k, v in inputs.items()}, return_dict=False)[0].to(device)
        actual = model(**inputs)

    assert actual.shape == expected.shape == (1, num_frames, height, width, config.out_visual_dim)
    max_diff = (actual.float() - expected.float()).abs().max().item()
    print(f"max |fastvideo - diffusers| = {max_diff:.3e}, "
          f"bit-identical = {torch.equal(actual, expected)}")
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
