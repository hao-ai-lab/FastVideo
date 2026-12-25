# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/platforms/__init__.py
import glob
import os
import traceback
from typing import TYPE_CHECKING

from fastvideo.logger import init_logger
# AttentionBackendEnum is imported by other files, do not remove
from fastvideo.platforms.interface import AttentionBackendEnum, Platform, PlatformEnum  # noqa: F401
from fastvideo.utils import resolve_obj_by_qualname

logger = init_logger(__name__)


def cuda_platform_plugin() -> str | None:
    detected = False
    try:
        from fastvideo.utils import import_pynvml

        nvml = import_pynvml()  # type: ignore[no-untyped-call]
        nvml.nvmlInit()
        try:
            # NOTE: Edge case: fastvideo cpu build on a GPU machine.
            # Third-party pynvml can be imported in cpu build,
            # we need to check if fastvideo is built with cpu too.
            # Otherwise, fastvideo will always activate cuda plugin
            # on a GPU machine, even if in a cpu build.
            detected = nvml.nvmlDeviceGetCount() > 0
        finally:
            nvml.nvmlShutdown()
    except Exception as exc:
        if "nvml" not in type(exc).__name__.lower():
            # If the error is not related to NVML, re-raise it.
            raise
        # CUDA is supported on Jetson, but NVML may not be.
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
        # Importing torch_npu initializes the NPU backend.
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
    """True when this process has read/write permission on the AMD compute
    device node and on at least one GPU render node.

    The ROCm runtime opens both: /dev/kfd for compute and a DRM render node
    under /dev/dri for each GPU, so a container given /dev/kfd but no render
    node has no usable GPU. Looking at the nodes rather than querying the GPU
    runtime keeps platform detection from initializing ROCm when fastvideo is
    imported. Permission bits are not proof that an open() succeeds, so this
    stays a heuristic.
    """
    rw = os.R_OK | os.W_OK
    if not os.access("/dev/kfd", rw):
        return False
    render_nodes = sorted(glob.glob("/dev/dri/renderD*"))  # codespell:ignore renderd
    return any(os.access(node, rw) for node in render_nodes)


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
        # Images built on rocm/pytorch ship a ROCm (HIP) torch but no amdsmi
        # Python package, and the PyPI amdsmi wheel cannot load its library
        # there, so the amdsmi check above finds no device and the CPU
        # platform wins. A HIP torch build plus the AMD compute and render
        # device nodes is a ROCm GPU.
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


def resolve_current_platform_cls_qualname() -> str:
    # Looked up at call time, so a patched module attribute is honoured. CPU is the last resort.
    for probe in (
            mps_platform_plugin,
            rocm_platform_plugin,
            cuda_platform_plugin,
            npu_platform_plugin,
            cpu_platform_plugin,
    ):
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
        # lazy init current_platform.
        # 1. out-of-tree platform plugins need `from fastvideo.platforms import
        #    Platform` so that they can inherit `Platform` class. Therefore,
        #    we cannot resolve `current_platform` during the import of
        #    `fastvideo.platforms`.
        # 2. when users use out-of-tree platform plugins, they might run
        #    `import fastvideo`, some fastvideo internal code might access
        #    `current_platform` during the import, and we need to make sure
        #    `current_platform` is only resolved after the plugins are loaded
        #    (we have tests for this, if any developer violate this, they will
        #    see the test failures).
        global _current_platform, _init_trace
        if _current_platform is None:
            _current_platform = resolve_obj_by_qualname(resolve_current_platform_cls_qualname())()
            _init_trace = "".join(traceback.format_stack())
        return _current_platform
    if name in globals():
        return globals()[name]
    raise AttributeError(f"No attribute named '{name}' exists in {__name__}.")


__all__ = ["Platform", "PlatformEnum", "current_platform", "_init_trace"]
