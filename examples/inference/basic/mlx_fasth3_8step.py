# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Sequence

try:
    from . import mlx_fasth3
except ImportError:
    import mlx_fasth3  # type: ignore[no-redef]

# Expects FastVideo/FastVideo-FastH3-8-Step-V2 via --model-root and --mlx-checkpoint.
NUM_FORWARDS = 8
VALID_STEPS = (NUM_FORWARDS, NUM_FORWARDS + 1)


def parse_args(argv: Sequence[str] | None = None):
    ap = mlx_fasth3.build_parser()
    ap.set_defaults(steps=NUM_FORWARDS, vsa=True, vsa_sparsity=0.8, vsa_tile_size=64)
    ns = ap.parse_args(argv)
    if ns.steps not in VALID_STEPS:
        ap.error(f"--steps must be {VALID_STEPS[0]} or {VALID_STEPS[1]} for FastH3 8-Step V2")
    return ns


def main() -> None:
    mlx_fasth3.run(parse_args())


if __name__ == "__main__":
    main()
