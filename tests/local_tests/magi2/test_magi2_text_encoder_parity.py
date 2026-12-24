# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 prompt embeddings: FastVideo vs the official Qwen3.5-27B encoder.

The reference is the release's ``Qwen35TextEncoder`` (Transformers
``Qwen3_5TextModel``, CJK-isolating tokenizer, ``hidden_states[-3]``). The
FastVideo side is ``Magi2TextEncodingStage.encode_text`` with the converted
``tokenizer/`` and the ``text_encoder/`` loaded by the production
``TextEncoderLoader``. Both run in bf16 on one GPU, one after the other
(about 55 GB each).

Environment: ``MAGI2_FASTVIDEO_DIR`` (converter output); Qwen/Qwen3.5-27B in the HF cache.
"""

from __future__ import annotations

import gc
import json
from types import SimpleNamespace

import pytest
import torch

from tests.local_tests.magi2._common import diff_stats, dist_single_rank, require_cuda
from tests.local_tests.magi2.test_magi2_real_weights_parity import FASTVIDEO_DIR, _require

__all__ = ["dist_single_rank"]

PROMPTS = (
    "A red fox crosses fresh snow at sunrise while wind hisses through the pines.",
    "一只橘猫在雨夜的霓虹街头奔跑，远处传来电车的铃声。",
    json.dumps({
        "global_layer": {
            "context": "Harbor at dusk",
            "description": "Gulls circle over fishing boats.",
            "audio_baseline": {
                "ambience": "waves and gulls"
            },
        }
    }),
)


@torch.no_grad()
def test_text_embeddings_match_official(dist_single_rank):
    require_cuda()
    _require(FASTVIDEO_DIR / "text_encoder")
    from tests.local_tests.helpers.magi2_official import import_official
    qwen = import_official("inference.model.qwen35")

    # The official encoder loads weights and tokenizer from one directory:
    # the original Qwen3.5-27B snapshot (the release's text_encoder/ is a copy).
    from huggingface_hub import snapshot_download
    try:
        qwen_dir = snapshot_download("Qwen/Qwen3.5-27B", local_files_only=True)
    except Exception:
        pytest.skip("Qwen/Qwen3.5-27B is not in the local HF cache")
    reference = qwen.Qwen35TextEncoder(qwen_dir, device="cuda", precision=torch.bfloat16, skip_layer=2)
    expected = [reference.encode(p).to(torch.bfloat16).cpu() for p in PROMPTS]
    del reference
    gc.collect()
    torch.cuda.empty_cache()

    from transformers import AutoTokenizer

    from fastvideo.configs.pipelines.magi2 import Magi2T2VConfig
    from fastvideo.models.loader.component_loader import TextEncoderLoader
    from fastvideo.pipelines.basic.magi2.stages import Magi2TextEncodingStage

    pipeline_config = Magi2T2VConfig()
    args = SimpleNamespace(
        pipeline_config=pipeline_config,
        text_encoder_cpu_offload=False,
        override_text_encoder_quant=None,
        override_text_encoder_safetensors=None,
        pin_cpu_memory=False,
        disable_offload_on_unified_memory=lambda device_id, offload_flag=None: False,
    )
    encoder = TextEncoderLoader().load(str(FASTVIDEO_DIR / "text_encoder"), args)
    tokenizer = AutoTokenizer.from_pretrained(str(FASTVIDEO_DIR / "tokenizer"), padding_side="right")
    stage = Magi2TextEncodingStage(text_encoders=[encoder], tokenizers=[tokenizer])
    for prompt, ref in zip(PROMPTS, expected):
        ours = stage.encode_text(prompt, args)[0].cpu()
        stats = diff_stats(ours, ref)
        print(f"[text encoder] tokens={ref.shape[1]} {stats}")
        assert ours.shape == ref.shape
        assert stats["rel_l2"] < 2e-2, stats
