import gc
from datetime import timedelta

import torch
from torch.distributed import ProcessGroup
from torch.distributed.distributed_c10d import PrefixStore

import fastvideo.envs as envs
from fastvideo.logger import init_logger
from fastvideo.platforms.interface import AttentionBackendEnum, Platform, PlatformEnum

logger = init_logger(__name__)


class NPUPlatform(Platform):
    _enum = PlatformEnum.NPU
    device_name: str = "npu"
    device_type: str = "npu"
    simple_compile_backend: str = "eager"
    ray_device_key: str = "NPU"
    device_control_env_var: str = "ASCEND_RT_VISIBLE_DEVICES"
    dispatch_key: str = "PrivateUse1"

    def is_sleep_mode_available(self) -> bool:
        return True

    @classmethod
    def get_device_capability(cls, device_id: int = 0):
        return None

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return torch.npu.get_device_name(device_id)

    @classmethod
    def is_async_output_supported(cls, enforce_eager: bool | None) -> bool:
        return True

    @classmethod
    def inference_mode(cls):
        return torch.inference_mode()

    @classmethod
    def set_device(cls, device: torch.device):
        torch.npu.set_device(device)

    @classmethod
    def empty_cache(cls):
        torch.npu.empty_cache()

    @classmethod
    def synchronize(cls):
        torch.npu.synchronize()

    @classmethod
    def mem_get_info(cls) -> tuple[int, int]:
        return torch.npu.mem_get_info()

    @classmethod
    def clear_npu_memory(cls):
        gc.collect()
        torch.npu.empty_cache()
        torch.npu.reset_peak_memory_stats()

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: AttentionBackendEnum | None,
        head_size: int,
        dtype: torch.dtype,
    ) -> str:
        env_val = envs.FASTVIDEO_ATTENTION_BACKEND.get()
        logger.info("Trying FASTVIDEO_ATTENTION_BACKEND=%s", env_val)
        if env_val == "TORCH_SDPA":
            logger.info("Using Torch SDPA backend.")
        else:
            logger.info("Ascend NPU only supports the Torch SDPA backend.")
        return "fastvideo.attention.backends.sdpa.SDPABackend"

    @classmethod
    def get_current_memory_usage(cls, device: torch.types.Device | None = None) -> float:
        torch.npu.reset_peak_memory_stats(device)
        return torch.npu.max_memory_allocated(device)

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return "fastvideo.distributed.device_communicators.npu_communicator.NpuCommunicator"

    @classmethod
    def is_pin_memory_available(cls):
        return True

    @classmethod
    def get_torch_device(cls):
        return torch.npu

    @classmethod
    def stateless_init_device_torch_dist_pg(
        cls,
        backend: str,
        prefix_store: PrefixStore,
        group_rank: int,
        group_size: int,
        timeout: timedelta,
    ) -> ProcessGroup:
        from torch.distributed import is_hccl_available
        from torch_npu._C._distributed_c10d import ProcessGroupHCCL

        assert is_hccl_available()
        pg = ProcessGroup(prefix_store, group_rank, group_size, ProcessGroup.Options(backend=backend))
        hccl_opts = ProcessGroupHCCL.Options()
        hccl_opts._timeout = timeout
        hccl_pg = ProcessGroupHCCL(prefix_store, group_rank, group_size, hccl_opts)
        hccl_pg._set_sequence_number_for_group()
        pg._register_backend(torch.device("npu"), ProcessGroup.BackendType.CUSTOM, hccl_pg)
        return pg
