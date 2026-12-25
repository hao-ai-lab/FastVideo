# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/platforms/cpu.py
import platform

import torch

from fastvideo.platforms.interface import AttentionBackendEnum, CpuArchEnum, Platform, PlatformEnum

_ARCH_MAP = {
    "x86_64": CpuArchEnum.X86,
    "amd64": CpuArchEnum.X86,
    "i386": CpuArchEnum.X86,
    "i686": CpuArchEnum.X86,
    "arm64": CpuArchEnum.ARM,
    "aarch64": CpuArchEnum.ARM,
}


class CpuPlatform(Platform):
    _enum = PlatformEnum.CPU
    device_name = "CPU"
    device_type = "cpu"
    dispatch_key = "CPU"

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: AttentionBackendEnum | None,
        head_size: int,
        dtype: torch.dtype,
    ) -> str:
        if selected_backend not in (None, AttentionBackendEnum.TORCH_SDPA):
            raise NotImplementedError(
                f"{selected_backend.name} is not supported on CPU. "
                "Set FASTVIDEO_ATTENTION_BACKEND to TORCH_SDPA."
            )
        return "fastvideo.attention.backends.sdpa.SDPABackend"

    @classmethod
    def get_cpu_architecture(cls) -> CpuArchEnum:
        return _ARCH_MAP.get(platform.machine().lower(), CpuArchEnum.UNSPECIFIED)

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return platform.processor()

    @classmethod
    def get_device_uuid(cls, device_id: int = 0) -> str:
        return platform.machine()

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        return 0

    @classmethod
    def is_async_output_supported(cls, enforce_eager: bool | None) -> bool:
        return True

    @classmethod
    def get_current_memory_usage(cls, device: torch.types.Device | None = None) -> float:
        return 0.0

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return "fastvideo.distributed.device_communicators.cpu_communicator.CpuCommunicator"
