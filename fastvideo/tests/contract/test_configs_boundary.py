# SPDX-License-Identifier: Apache-2.0
"""Keep configs independent of pipeline implementations, including imports inside functions."""

import ast
from collections import Counter
from importlib.util import resolve_name
from pathlib import Path

import pytest

CONFIGS_ROOT = Path(__file__).resolve().parents[2] / "configs"

# Only lower counts or remove entries. Moving LTX2 also requires changing registry initialization.
KNOWN_IMPORTS = {
    "pipelines/__init__.py: fastvideo.pipelines.basic.ltx2.pipeline_configs.LTX2T2VConfig": 1,
}


def _check_imports(root: Path, allowed: dict[str, int]) -> None:
    found: Counter[str] = Counter()
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        package = ".".join(("fastvideo", "configs", *relative.parent.parts))
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            prefix = ""
            if isinstance(node, ast.ImportFrom):
                prefix = resolve_name("." * node.level + (node.module or ""), package) + "."
            for alias in node.names:
                target = prefix + alias.name
                if target == "fastvideo.pipelines" or target.startswith("fastvideo.pipelines."):
                    found[f"{relative.as_posix()}: {target}"] += 1

    known = Counter(allowed)
    new, stale = found - known, known - found
    assert not (new or stale), (
        f"New configs -> pipelines imports: {dict(new)}\n"
        f"Remove stale KNOWN_IMPORTS entries: {dict(stale)}")


def test_configs_import_boundary():
    _check_imports(CONFIGS_ROOT, KNOWN_IMPORTS)


@pytest.mark.parametrize("statement", [
    "import os, fastvideo.pipelines.basic as basic",
    "from fastvideo.pipelines.basic import demo",
    "from fastvideo import pipelines",
    "from ...pipelines import demo",
])
def test_rejects_local_pipeline_imports(tmp_path, statement):
    folder = tmp_path / "nested"
    folder.mkdir()
    (folder / "example.py").write_text(f"def load():\n    {statement}\n", encoding="utf-8")
    with pytest.raises(AssertionError, match=r"nested/example.py: fastvideo\.pipelines"):
        _check_imports(tmp_path, {})


def test_allowlist_counts_each_import_and_rejects_stale_entries(tmp_path):
    path = tmp_path / "example.py"
    source = "from fastvideo.pipelines.basic import demo\n"
    allowed = {"example.py: fastvideo.pipelines.basic.demo": 1}
    path.write_text(source, encoding="utf-8")
    _check_imports(tmp_path, allowed)

    path.write_text(source * 2, encoding="utf-8")
    with pytest.raises(AssertionError, match="New configs -> pipelines imports: .*example.py"):
        _check_imports(tmp_path, allowed)

    path.write_text("from .pipelines import demo\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="stale KNOWN_IMPORTS entries: .*example.py"):
        _check_imports(tmp_path, allowed)
