# SPDX-License-Identifier: Apache-2.0
"""CUDA golden candidate for block 0 of the released Pyramid-JiT transformer.

Run explicitly with `pytest -q -rs tests/local_tests/pjit/pjit_block_golden.py`.
Keep this outside the merge lane until the target-runner reference is verified.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from fastvideo.attention.backends.sdpa import SDPABackend, SDPAMetadata
from fastvideo.configs.models.dits.pjit import PJiTArchConfig
from fastvideo.forward_context import set_forward_context
from fastvideo.models.dits.pjit import _Block, _grid_rotations, _rotary_frequencies
from fastvideo.tests.golden_gate._harness import DEFAULT_SEED
from fastvideo.tests.golden_gate._tensor_golden import assert_tensor_golden, deterministic_forward

MODEL_ID = "Linum-AI/pjit-21k"
MODEL_REVISION = "251725ad9a0618f0a4ba3cdf4a488d35312be352"
ATTENTION_BACKEND = "TORCH_SDPA"
BLOCK_INDEX = 0
IMAGE_GRID = (1, 2, 3)
CAPTION_LENGTHS = (4, 2)


def _make_inputs(arch: PJiTArchConfig, device: torch.device, seed: int) -> dict:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    batch_size = len(CAPTION_LENGTHS)
    text_tokens = max(CAPTION_LENGTHS)
    image_tokens = math.prod(IMAGE_GRID)
    token_count = image_tokens + text_tokens
    valid_lengths = image_tokens + torch.tensor(CAPTION_LENGTHS, device=device)
    mask = torch.arange(token_count, device=device)[None, :] < valid_lengths[:, None]

    # The image and text refiner residuals promote the joint token input to FP32.
    tokens = torch.randn((batch_size, token_count, arch.dim), generator=generator, dtype=torch.float32).to(device)
    conditioning = torch.randn((batch_size, arch.adaln_rank), generator=generator, dtype=torch.float32)
    conditioning = conditioning.to(device=device, dtype=torch.bfloat16)
    rotations = _rotary_frequencies(arch)
    image_rope = _grid_rotations(rotations, *IMAGE_GRID)
    text_rope = rotations[:1].expand(text_tokens, -1, -1)

    return {
        "x": tokens.masked_fill(~mask.unsqueeze(-1), 0),
        "c": conditioning,
        "mask": mask,
        "rope": torch.cat((image_rope, text_rope)).to(device),
        "metadata": SDPAMetadata(current_timestep=0, attn_mask=mask),
        "indices": None,
    }


def _run_block(checkpoint: Path, device: torch.device, seed: int) -> torch.Tensor:
    config = json.loads((checkpoint / "config.json").read_text())["architecture"]
    arch = PJiTArchConfig(**config)
    with torch.device("meta"):
        block = _Block(arch, arch.ffn_dim, SDPABackend)

    # Linum ships one file. Read only this block's tensors into memory.
    prefix = f"blocks.{BLOCK_INDEX}."
    with safe_open(checkpoint / "model.safetensors", framework="pt", device="cpu") as weights:
        state = {key.removeprefix(prefix): weights.get_tensor(key) for key in weights.keys() if key.startswith(prefix)}
    assert all(tensor.dtype == torch.float32 for tensor in state.values()), "PJiT requires FP32 master weights"
    block.load_state_dict(state, strict=True, assign=True)
    del state
    block.to(device).eval().requires_grad_(False)

    inputs = _make_inputs(arch, device, seed)
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16), set_forward_context(
            current_timestep=0, attn_metadata=None):
        return block(**inputs)


def test_pjit_golden_gate() -> None:
    with deterministic_forward(ATTENTION_BACKEND) as device:
        checkpoint = Path(snapshot_download(MODEL_ID,
                                            revision=MODEL_REVISION,
                                            allow_patterns=["config.json", "model.safetensors"]))
        output = _run_block(checkpoint, device, DEFAULT_SEED)
        assert_tensor_golden(
            "pjit_layer0",
            {"block_output": output},
            identity={
                "model_id": MODEL_ID,
                "revision": MODEL_REVISION,
                "block": BLOCK_INDEX,
                "image_grid": IMAGE_GRID,
                "caption_lengths": CAPTION_LENGTHS,
                "weight_dtype": "float32",
                "autocast_dtype": "bfloat16",
            },
            attention_backend=ATTENTION_BACKEND,
        )
