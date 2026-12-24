# SPDX-License-Identifier: Apache-2.0
"""Build a random-weight MAGI-2 repo for the pipeline smoke test.

The DiT is ``TINY_ARCH`` and the text encoder a 4-layer Qwen3.5 (three
linear-attention layers and one full-attention layer) whose hidden size matches
the tiny DiT's text input. The VAE, audio VAE, tokenizer and scheduler are
symlinked from a converted release, so loading and decoding run the real
components. With ``--refiner`` the repo also gets a random-weight 2-layer
refiner (``transformer_2/``, ``TINY_REFINER_ARCH``) and the release's Turbo
VAE (``turbo_vae/``, symlinked).

    python -m tests.local_tests.magi2._tiny_repo <converted-release> <dst> [--refiner]

Run in its own process: building the DiT initializes a single-rank process group.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

_SHARED = ("vae", "audio_vae", "tokenizer", "scheduler")

# The release's window geometry and every structural feature, at small width.
TINY_REFINER_ARCH = dict(
    num_layers=2,
    hidden_size=256,
    head_dim=128,
    num_query_groups=1,
    mm_layers=(0, 1),
    local_attn_layers=(0, 1),
)


def build(src: Path, dst: Path, refiner: bool = False) -> None:
    from fastvideo.distributed.parallel_state import maybe_init_distributed_environment_and_model_parallel
    from fastvideo.models.dits.magi2 import Magi2PreviewTransformer
    from tests.local_tests.magi2._common import TINY_ARCH, randomize_, tiny_fastvideo_config

    for key, value in (("MASTER_ADDR", "127.0.0.1"), ("MASTER_PORT", "29614"), ("RANK", "0"), ("WORLD_SIZE", "1"),
                       ("LOCAL_RANK", "0")):
        os.environ.setdefault(key, value)
    maybe_init_distributed_environment_and_model_parallel(1, 1)

    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for sub in _SHARED:
        (dst / sub).symlink_to((src / sub).resolve(), target_is_directory=True)
    # Only the components built or linked here; the source may also declare the
    # refiner and the Turbo VAE, which only ``--refiner`` adds.
    index = json.loads((src / "model_index.json").read_text())
    for name in ("transformer_2", "turbo_vae"):
        index.pop(name, None)
    (dst / "model_index.json").write_text(json.dumps(index, indent=2))

    dit = Magi2PreviewTransformer(tiny_fastvideo_config(), hf_config={})
    randomize_(dit, seed=0)
    (dst / "transformer").mkdir()
    save_file({k: v.contiguous() for k, v in dit.state_dict().items()}, str(dst / "transformer" / "model.safetensors"))
    dit_config = json.loads((src / "transformer" / "config.json").read_text())
    dit_config.update({k: list(v) if isinstance(v, tuple) else v for k, v in TINY_ARCH.items()})
    (dst / "transformer" / "config.json").write_text(json.dumps(dit_config, indent=2))

    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

    text_config = json.loads((src / "text_encoder" / "config.json").read_text())
    text_config.update(
        hidden_size=TINY_ARCH["text_in_channels"],
        intermediate_size=512,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        mtp_num_hidden_layers=0,
    )
    text_config["rope_parameters"]["mrope_section"] = [3, 3, 2]
    torch.manual_seed(0)
    encoder = Qwen3_5TextModel(Qwen3_5TextConfig(**{k: v
                                                    for k, v in text_config.items()
                                                    if k != "architectures"})).to(torch.bfloat16)
    (dst / "text_encoder").mkdir()
    save_file({f"model.language_model.{k}": v.contiguous()
               for k, v in encoder.state_dict().items()}, str(dst / "text_encoder" / "model.safetensors"))
    (dst / "text_encoder" / "config.json").write_text(json.dumps(text_config, indent=2))

    if refiner:
        _build_refiner(src, dst)


def _build_refiner(src: Path, dst: Path) -> None:
    from fastvideo.configs.models.dits.magi2_refiner import Magi2RefinerArchConfig, Magi2RefinerConfig
    from fastvideo.models.dits.magi2 import Magi2RefinerTransformer
    from tests.local_tests.magi2._common import TINY_ARCH, randomize_

    arch = dict(TINY_REFINER_ARCH, text_in_channels=TINY_ARCH["text_in_channels"])
    refiner = Magi2RefinerTransformer(Magi2RefinerConfig(arch_config=Magi2RefinerArchConfig(**arch)))
    randomize_(refiner, seed=1)
    (dst / "transformer_2").mkdir()
    save_file({k: v.contiguous()
               for k, v in refiner.state_dict().items()}, str(dst / "transformer_2" / "model.safetensors"))
    config = json.loads((src / "transformer_2" / "config.json").read_text())
    config.update({k: list(v) if isinstance(v, tuple) else v for k, v in arch.items()})
    (dst / "transformer_2" / "config.json").write_text(json.dumps(config, indent=2))
    (dst / "turbo_vae").symlink_to((src / "turbo_vae").resolve(), target_is_directory=True)
    index = json.loads((dst / "model_index.json").read_text())
    index["transformer_2"] = ["diffusers", "Magi2RefinerTransformer"]
    index["turbo_vae"] = "turbo_vae"
    (dst / "model_index.json").write_text(json.dumps(index, indent=2))


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]), refiner="--refiner" in sys.argv[3:])
