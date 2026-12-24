# SPDX-License-Identifier: Apache-2.0
"""release.py decides which tags publish, so a wrong tag must stop before the build."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "release" / "release.py"


@pytest.fixture
def release(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("release_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "fastvideo").mkdir()
    (tmp_path / "pyproject.toml").write_text('version = "1.2.3"\n    "fastvideo-kernel==0.3.6; sys_platform",\n')
    (tmp_path / "pyproject_other.toml").write_text('version = "1.2.3"\n')
    (tmp_path / "fastvideo" / "version.py").write_text('__version__ = "1.2.3"\n')
    monkeypatch.setattr(module, "FILES", {tmp_path / p.relative_to(module.ROOT): r for p, r in module.FILES.items()})
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "on_pypi", lambda package, version: version == "0.3.6")
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    return module


def test_matching_tags_are_accepted(release):
    release.check("v1.2.3", stamp=False, final_only=True)
    release.check("v1.2.3rc1", stamp=False, final_only=False)
    assert release.read_version() == "1.2.3"


def test_candidate_is_stamped_into_every_file(release):
    release.check("v1.2.3rc1", stamp=True, final_only=False)
    assert set(release.read_versions().values()) == {"1.2.3rc1"}


@pytest.mark.parametrize(("tag", "final_only"), [("1.2.3", False), ("v1.2.4", False), ("v1.2.3-rc1", False),
                                                 ("v1.2.3rc1", True)])
def test_wrong_tags_are_rejected(release, tag, final_only):
    with pytest.raises(SystemExit):
        release.check(tag, stamp=True, final_only=final_only)
    assert release.read_version() == "1.2.3"


def test_unpublished_kernel_is_rejected(release, monkeypatch):
    monkeypatch.setattr(release, "on_pypi", lambda package, version: False)
    with pytest.raises(SystemExit, match="fastvideo-kernel 0.3.6"):
        release.check("v1.2.3", stamp=False, final_only=False)


def test_versions_that_disagree_are_rejected(release):
    (release.ROOT / "pyproject_other.toml").write_text('version = "1.2.2"\n')
    with pytest.raises(SystemExit, match="disagree"):
        release.check("v1.2.3", stamp=False, final_only=False)
