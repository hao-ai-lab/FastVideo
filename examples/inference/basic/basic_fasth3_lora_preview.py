# SPDX-License-Identifier: Apache-2.0
"""Run a FastH3 four-step Preview LoRA with the measured FastVideo defaults.

This is the LoRA counterpart of ``basic_fasth3.py``. Both routes share the
same performance profile: four DiT forwards, regional fullgraph DiT compile,
H3 fusions, compiled and sequence-parallel video VAE decode, replicated DiT,
pinned CPU offload, FA4, and the ptx_blackwell tile-64 kernel for VSA adapters.

The FastH3 adapters include low-rank factors plus exact dense deltas. Some also
provide the VSA compression gate that is absent from the base checkpoint. Pass
the adapter at construction so all three payload types receive the same
``--lora-strength``. The attention backend is inferred from that payload unless
``--vsa`` or ``--no-vsa`` is specified explicitly.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence

try:
    from . import basic_fasth3
except ImportError:
    import basic_fasth3  # type: ignore[no-redef]

BASE_MODEL = "MiniMaxAI/MiniMax-H3"


def _infer_vsa_setting(ap: argparse.ArgumentParser, cli: argparse.Namespace) -> argparse.Namespace:
    from fastvideo.models.loader.lora_patch import DenseLoRAPatch

    patch = DenseLoRAPatch.from_adapter(cli.lora_path, strength=cli.lora_strength)
    has_gate = bool(patch and any("gate_compress" in k for k in patch.replacement_parameters))
    if cli.vsa is None:
        cli.vsa = has_gate
    elif has_gate and not cli.vsa:
        ap.error(f"{cli.lora_path} provides to_gate_compress and must run with VSA; drop --no-vsa")
    return cli


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = basic_fasth3.build_parser(description=__doc__)
    ap.set_defaults(model_path=BASE_MODEL, output="outputs/fasth3_lora_preview")
    ap.add_argument("--lora-path", required=True)
    ap.add_argument("--lora-strength", type=float, default=1.0)
    ap.add_argument("--vsa", action=argparse.BooleanOptionalAction, default=None)
    cli = basic_fasth3.validate_args(ap, ap.parse_args(argv))
    if not math.isfinite(cli.lora_strength):
        ap.error("--lora-strength must be finite")
    return _infer_vsa_setting(ap, cli)


def main() -> None:
    cli = parse_args()
    print(f"FastH3 adapter: {cli.lora_path}")
    print(f"LoRA strength: {cli.lora_strength:g}")
    print(f"Attention: {'VSA-H3' if cli.vsa else 'dense FA4'}")
    basic_fasth3.run(cli)


if __name__ == "__main__":
    main()
