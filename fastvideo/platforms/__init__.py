# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/platforms/__init__.py
import glob
import os
import traceback
from typing import TYPE_CHECKING

from fastvideo.logger import init_logger
from fastvideo.platforms.interface import AttentionBackendEnum, Platform, PlatformEnum  # noqa: F401
from fastvideo.utils import resolve_obj_by_qualname

logger = init_logger(__name__)


def cuda_platform_plugin() -> str | None:
    detected = False
    try:
        from fastvideo.utils import import_pynvml

        nvml = import_pynvml()
        nvml.nvmlInit()
        try:
            detected = nvml.nvmlDeviceGetCount() > 0
        finally:
            nvml.nvmlShutdown()
    except Exception as exc:
        if "nvml" not in type(exc).__name__.lower():
            raise
        if os.path.isfile("/etc/nv_tegra_release") or os.path.exists("/sys/class/tegra-firmware"):
            detected = True
    if detected:
        logger.info("CUDA is available")
        return "fastvideo.platforms.cuda.CudaPlatform"
    return None


def mps_platform_plugin() -> str | None:
    try:
        import torch

        if torch.backends.mps.is_available():
            logger.info("MPS (Metal Performance Shaders) is available")
            return "fastvideo.platforms.mps.MpsPlatform"
    except Exception as exc:
        logger.info("MPS detection failed: %s", exc)
    return None


def npu_platform_plugin() -> str | None:
    try:
        import torch
        import torch_npu  # noqa: F401

        if torch.npu.is_available():
            logger.info("NPU is available")
            return "fastvideo.platforms.npu.NPUPlatform"
    except ImportError:
        logger.error("NPU detection failed: PyTorch or PyTorch_NPU is not installed")
    except AttributeError:
        logger.error("NPU detection failed: PyTorch has no 'npu' attribute (use Ascend-adapted PyTorch)")
    except Exception as exc:
        logger.error("NPU detection failed: unknown error - %s", str(exc))
    return None


def cpu_platform_plugin() -> str | None:
    return "fastvideo.platforms.cpu.CpuPlatform"


def _rocm_device_node_accessible() -> bool:
    rw = os.R_OK | os.W_OK
    if not os.access("/dev/kfd", rw):
        return False
    return any(os.access(path, rw) for path in sorted(glob.glob("/dev/dri/renderD*")))  # codespell:ignore renderd


def rocm_platform_plugin() -> str | None:
    detected = False
    try:
        import amdsmi

        amdsmi.amdsmi_init()
        try:
            if len(amdsmi.amdsmi_get_processor_handles()) > 0:
                detected = True
                logger.info("ROCm platform is available")
        finally:
            amdsmi.amdsmi_shut_down()
    except Exception as exc:
        logger.debug("ROCm platform is unavailable: %s", exc)

    if not detected:
        try:
            import torch

            hip_ver = getattr(torch.version, "hip", None)
            if hip_ver and _rocm_device_node_accessible():
                detected = True
                logger.info("ROCm platform is available (torch HIP %s; detected without amdsmi)", hip_ver)
        except Exception as exc:
            logger.debug("ROCm platform is unavailable via torch: %s", exc)

    return "fastvideo.platforms.rocm.RocmPlatform" if detected else None


builtin_platform_plugins = {
    "cuda": cuda_platform_plugin,
    "rocm": rocm_platform_plugin,
    "mps": mps_platform_plugin,
    "cpu": cpu_platform_plugin,
    "npu": npu_platform_plugin,
}

_PLUGIN_ORDER = (
    mps_platform_plugin,
    rocm_platform_plugin,
    cuda_platform_plugin,
    npu_platform_plugin,
    cpu_platform_plugin,
)


def resolve_current_platform_cls_qualname() -> str:
    for probe in _PLUGIN_ORDER:
        qualname = probe()
        if qualname is not None:
            return qualname
    raise RuntimeError("No platform plugin found. Please check your installation.")


_current_platform = None
_init_trace: str = ""

if TYPE_CHECKING:
    current_platform: Platform


def __getattr__(name: str):
    if name == "current_platform":
        global _current_platform, _init_trace
        if _current_platform is None:
            _current_platform = resolve_obj_by_qualname(resolve_current_platform_cls_qualname())()
            _init_trace = "".join(traceback.format_stack())
        return _current_platform
    if name in globals():
        return globals()[name]
    raise AttributeError(f"No attribute named '{name}' exists in {__name__}.")


__all__ = ["Platform", "PlatformEnum", "current_platform", "_init_trace"]
