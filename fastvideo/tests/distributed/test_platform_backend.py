# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for torch.distributed backend selection."""

from types import SimpleNamespace

import pytest
import torch.distributed as dist

import fastvideo.platforms as platforms
from fastvideo.distributed.parallel_state import _platform_backend


def _fake_platform(*, cuda_alike: bool = False, npu: bool = False, device_name: str = "cpu") -> SimpleNamespace:
    return SimpleNamespace(
        is_cuda_alike=lambda: cuda_alike,
        is_npu=lambda: npu,
        device_name=device_name,
    )


@pytest.fixture
def cuda_platform(monkeypatch):
    monkeypatch.setattr(platforms, "_current_platform", _fake_platform(cuda_alike=True, device_name="cuda"))


@pytest.fixture
def cpu_platform(monkeypatch):
    monkeypatch.setattr(platforms, "_current_platform", _fake_platform(cuda_alike=False, npu=False, device_name="cpu"))


def test_platform_backend_requires_torch_distributed(monkeypatch, cuda_platform):
    monkeypatch.setattr(dist, "is_available", lambda: False)
    # A PyTorch build without distributed support may not define backend probes;
    # calling one before checking is_available() raises AttributeError.
    monkeypatch.delattr(dist, "is_nccl_available", raising=False)

    with pytest.raises(RuntimeError, match="torch.distributed is not available"):
        _platform_backend()


def test_platform_backend_rejects_cuda_without_any_backend(monkeypatch, cuda_platform):
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_nccl_available", lambda: False)
    monkeypatch.setattr(dist, "is_gloo_available", lambda: False)

    with pytest.raises(RuntimeError, match="Neither NCCL nor Gloo is available"):
        _platform_backend()


def test_platform_backend_falls_back_to_gloo_on_cuda_without_nccl(monkeypatch, cuda_platform):
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_nccl_available", lambda: False)
    monkeypatch.setattr(dist, "is_gloo_available", lambda: True)

    assert _platform_backend() == "gloo"


def test_platform_backend_uses_nccl_when_available(monkeypatch, cuda_platform):
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_nccl_available", lambda: True)
    monkeypatch.setattr(dist, "is_gloo_available", lambda: False)

    assert _platform_backend() == "nccl"


def test_platform_backend_requires_gloo_on_cpu(monkeypatch, cpu_platform):
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_gloo_available", lambda: False)

    with pytest.raises(RuntimeError, match="The gloo backend is not available"):
        _platform_backend()


def test_platform_backend_uses_gloo_on_cpu(monkeypatch, cpu_platform):
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_gloo_available", lambda: True)

    assert _platform_backend() == "gloo"
