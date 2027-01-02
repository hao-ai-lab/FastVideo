# SPDX-License-Identifier: Apache-2.0
import os
import subprocess
from pathlib import Path

import pytest

_LANE = Path(__file__).resolve().parents[3] / ".buildkite/scripts/lanes/performance.sh"
_SHELL_STUBS = """
export() {
    if [[ $1 == PERF_REPORTS_DIR=* ]]; then
        builtin export "PERF_REPORTS_DIR=$PWD/reports"
    else
        builtin export "$@"
    fi
}
nvidia-smi() { :; }
pytest() {
    printf 'benchmark: %s %s\\n' "$PERF_RUN_SOURCE" "$PERF_UPLOAD_POLICY"
    return "$PYTEST_STATUS"
}
python() {
    if [[ $1 == */compare_baseline.py ]]; then
        printf 'compare: %s\\n' "$PERF_PYTEST_RC"
        return "$COMPARE_STATUS"
    else
        printf 'dashboard\\n'
    fi
}
source "$1"
"""
_SCHEDULED = {
    "BUILDKITE_BRANCH": "main",
    "BUILDKITE_SOURCE": "api",
    "BUILDKITE_PIPELINE_SLUG": "fastvideo-performance-lane",
    "TEST_SCOPE": "direct",
}
_TOKEN_NAMES = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_API_KEY")


def _run_lane(tmp_path, build, *, pytest_status=0, compare_status=0, trace=False):
    return subprocess.run(
        ["/bin/bash", "-xc" if trace else "-c", _SHELL_STUBS, "performance-lane", str(_LANE)],
        cwd=tmp_path,
        env={"PATH": os.defpath, "PYTEST_STATUS": str(pytest_status), "COMPARE_STATUS": str(compare_status), **build},
        capture_output=True,
        text=True,
        check=False,
        timeout=5,
    )


@pytest.mark.parametrize("build", [
    {**_SCHEDULED, **dict.fromkeys(_TOKEN_NAMES, "")},
    {"BUILDKITE_BRANCH": "main", "BUILDKITE_SOURCE": "schedule"},
    {"BUILDKITE_BRANCH": "main", "TEST_SCOPE": "full"},
])
def test_required_publication_without_token_fails_before_benchmark(tmp_path, build):
    result = _run_lane(tmp_path, build)

    assert result.returncode == 1
    assert "HF_TOKEN" in result.stderr
    assert "benchmark:" not in result.stdout
    assert "compare:" not in result.stdout
    assert not (tmp_path / "reports" / "gpu_telemetry.csv").exists()


@pytest.mark.parametrize("token_name", _TOKEN_NAMES)
def test_required_publication_accepts_existing_token_names(tmp_path, token_name):
    result = _run_lane(tmp_path, {**_SCHEDULED, token_name: "test-only-placeholder"}, pytest_status=3, trace=True)

    assert result.returncode == 3
    assert result.stdout.splitlines()[:3] == ["benchmark: scheduled_main always", "compare: 3", "dashboard"]
    assert "test-only-placeholder" not in result.stdout + result.stderr


def test_required_publication_propagates_compare_failure(tmp_path):
    result = _run_lane(tmp_path, {**_SCHEDULED, "HF_TOKEN": "test-only-placeholder"}, compare_status=1)

    assert result.returncode == 1
    assert result.stdout.splitlines()[:3] == ["benchmark: scheduled_main always", "compare: 0", "dashboard"]


@pytest.mark.parametrize(("build", "policy"), [
    ({**_SCHEDULED, "BUILDKITE_PULL_REQUEST": "123"}, "pr never"),
    ({"BUILDKITE_BRANCH": "main", "TEST_SCOPE": "direct"}, "unknown pass"),
    ({"BUILDKITE_BRANCH": "feature", "TEST_SCOPE": "full"}, "unknown never"),
])
def test_other_scopes_keep_existing_policy_without_token(tmp_path, build, policy):
    result = _run_lane(tmp_path, build)

    assert result.returncode == 0
    assert result.stdout.splitlines()[:3] == [f"benchmark: {policy}", "compare: 0", "dashboard"]
