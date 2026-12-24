# SPDX-License-Identifier: Apache-2.0
"""Guard the boundary between the modular trainer and the legacy stack.

``fastvideo.train`` must not import ``fastvideo.training``. The existing
exceptions are listed below so the list only shrinks: a new cross-import
fails, and removing an import requires deleting its allowlist entry.

Static analysis only; this test imports neither fastvideo nor torch.
"""
import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
TRAIN_ROOT = REPO_ROOT / "fastvideo" / "train"
LEGACY_PACKAGE = "fastvideo.training"

# Files with a pre-existing dependency on the legacy training stack.
KNOWN_CROSS_IMPORTS = {
    "fastvideo/train/callbacks/ema.py",
    "fastvideo/train/callbacks/posthoc_ema.py",
    "fastvideo/train/callbacks/validation.py",
    "fastvideo/train/methods/base.py",
    "fastvideo/train/methods/rl/diffusion_nft.py",
    "fastvideo/train/models/cosmos/cosmos.py",
    "fastvideo/train/models/hunyuan/hunyuan.py",
    "fastvideo/train/models/hunyuan15/hunyuan15.py",
    "fastvideo/train/models/kandinsky5/kandinsky5.py",
    "fastvideo/train/models/matrixgame2/matrixgame2.py",
    "fastvideo/train/models/wan/wan.py",
    "fastvideo/train/utils/optimizer.py",
    "fastvideo/train/utils/tracking.py",
}


def _is_legacy_import(module: str) -> bool:
    return module == LEGACY_PACKAGE or module.startswith(f"{LEGACY_PACKAGE}.")


def _cross_imports() -> dict[str, list[int]]:
    violations: dict[str, list[int]] = {}

    for path in sorted(TRAIN_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        lines = []

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            else:
                continue

            if any(_is_legacy_import(module) for module in modules):
                lines.append(node.lineno)

        if lines:
            violations[path.relative_to(REPO_ROOT).as_posix()] = lines

    return violations


def test_training_stack_boundary_only_allows_known_cross_imports():
    actual = _cross_imports()
    actual_files = set(actual)

    unexpected = actual_files - KNOWN_CROSS_IMPORTS
    stale = KNOWN_CROSS_IMPORTS - actual_files

    assert not unexpected, (
        "New fastvideo.train -> fastvideo.training imports are forbidden. "
        f"Move the shared dependency or update the modular trainer: {sorted(unexpected)}"
    )
    assert not stale, (
        "These allowlisted files no longer import fastvideo.training; delete "
        f"their entries from KNOWN_CROSS_IMPORTS: {sorted(stale)}"
    )
