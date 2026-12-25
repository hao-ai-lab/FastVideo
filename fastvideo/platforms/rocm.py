# SPDX-License-Identifier: Apache-2.0
# Adapted from rocm/vllm: https://github.com/ROCm/vllm/blob/v0.7.3%2Brocm/vllm/platforms/rocm.py
import os

import torch

import fastvideo.envs as envs
from fastvideo.logger import init_logger
from fastvideo.platforms.interface import AttentionBackendEnum, DeviceCapability, Platform, PlatformEnum

logger = init_logger(__name__)

_SDPA_CLS = "fastvideo.attention.backends.sdpa.SDPABackend"
_FLASH_CLS = "fastvideo.attention.backends.flash_attn.FlashAttentionBackend"


def _vsa_cute_opt_in() -> bool:
    """True when fastvideo_kernel would send its 128/256-token block-sparse
    forward to the FlashAttention-4 CuTe kernels, which are CUDA-only.

    These variables belong to fastvideo-kernel; this mirrors its rule in
    fastvideo_kernel.block_sparse_attn_256._resolve_backend: the CuTe opt-in
    applies unless one of the force-Triton switches is set.
    """
    if os.environ.get("FASTVIDEO_VSA_TRITON") == "1" or os.environ.get("FASTVIDEO_KERNEL_VSA_FORCE_TRITON") == "1":
        return False
    return os.environ.get("FASTVIDEO_VSA_CUTEDSL") == "1"


def _select_rocm_flash_or_sdpa(head_size: int, dtype: torch.dtype) -> str:
    if dtype not in (torch.float16, torch.bfloat16):
        logger.info("Cannot use FlashAttention backend for dtype other than torch.float16 or torch.bfloat16.")
        logger.info("Using Torch SDPA backend.")
        return _SDPA_CLS
    try:
        import flash_attn  # noqa: F401
        from fastvideo.attention.backends.flash_attn import FlashAttentionBackend

        if head_size not in FlashAttentionBackend.get_supported_head_sizes():
            logger.info("Cannot use FlashAttention-2 backend for head size %d.", head_size)
            logger.info("Using Torch SDPA backend.")
            return _SDPA_CLS
    except ImportError:
        logger.info("Cannot use FlashAttention backend because the flash_attn package is not found. "
                    "Make sure that flash_attn was built and installed (on by default).")
        logger.info("Using Torch SDPA backend.")
        return _SDPA_CLS
    logger.info("Using Flash Attention backend.")
    return _FLASH_CLS


# ROCm uses the same torch.cuda interface
class RocmPlatform(Platform):
    _enum = PlatformEnum.ROCM
    device_name: str = "rocm"
    device_type: str = "cuda"  # torch uses 'cuda' backend string
    dispatch_key: str = "CUDA"
    ray_device_key: str = "GPU"
    device_control_env_var: str = "CUDA_VISIBLE_DEVICES"

    @classmethod
    def get_device_capability(cls, device_id: int = 0) -> DeviceCapability:
        major, minor = torch.cuda.get_device_capability(device_id)
        return DeviceCapability(major=major, minor=minor)

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return str(torch.cuda.get_device_name(device_id))

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        return torch.cuda.get_device_properties(device_id).total_memory

    @classmethod
    def is_async_output_supported(cls, enforce_eager: bool | None) -> bool:
        if enforce_eager:
            logger.warning("To see benefits of async output processing, enable CUDA graph. "
                           "Since enforce-eager is enabled, async output processor cannot be used")
            return False
        return True

    @classmethod
    def log_warnings(cls) -> None:
        return None

    @classmethod
    def get_current_memory_usage(cls, device: torch.device | None = None) -> float:
        torch.cuda.reset_peak_memory_stats(device)
        return float(torch.cuda.max_memory_allocated(device))

    @classmethod
    def get_torch_device(cls):
        return torch.cuda

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: AttentionBackendEnum | None,
        head_size: int,
        dtype: torch.dtype,
    ) -> str:
        logger.info("Trying FASTVIDEO_ATTENTION_BACKEND=%s", envs.FASTVIDEO_ATTENTION_BACKEND.get())

        if selected_backend == AttentionBackendEnum.TORCH_SDPA:
            logger.info("Using Torch SDPA backend.")
            return _SDPA_CLS

        if selected_backend == AttentionBackendEnum.VIDEO_SPARSE_ATTN:
            # fastvideo_kernel's block-sparse attention dispatcher takes its
            # Triton route here: the ThunderKittens kernels are CUDA-only and
            # the CuTe fastpath (FASTVIDEO_VSA_CUTEDSL) is not available on ROCm.
            try:
                from fastvideo_kernel import video_sparse_attn  # noqa: F401
            except ImportError as exc:
                raise ImportError("VIDEO_SPARSE_ATTN selected but fastvideo_kernel is not importable. On ROCm it "
                                  "runs through its Triton kernels; build it with fastvideo-kernel/build.sh --rocm "
                                  "or pick a different FASTVIDEO_ATTENTION_BACKEND.") from exc
            logger.info("Using Video Sparse Attention backend (Triton kernels).")
            return "fastvideo.attention.backends.video_sparse_attn.VideoSparseAttentionBackend"

        if selected_backend == AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3:
            try:
                from fastvideo_kernel.block_sparse_attn_256 import block_sparse_attn_256_bshd  # noqa: F401
            except ImportError as exc:
                raise ImportError("VIDEO_SPARSE_ATTN_H3 selected but fastvideo_kernel is not importable. On ROCm "
                                  "its block-sparse kernels run through Triton; build it with "
                                  "fastvideo-kernel/build.sh --rocm or pick a different "
                                  "FASTVIDEO_ATTENTION_BACKEND.") from exc
            if _vsa_cute_opt_in():
                # Without this check the backend is selected and the first
                # 256-token forward fails inside the CuTe import.
                raise ValueError("FASTVIDEO_VSA_CUTEDSL=1 sends VIDEO_SPARSE_ATTN_H3 to the FlashAttention-4 CuTe "
                                 "kernels, which are CUDA-only. Unset it on ROCm, or set FASTVIDEO_VSA_TRITON=1 "
                                 "to keep the Triton kernels.")
            logger.info("Using MiniMax-H3 Video Sparse Attention backend (Triton kernels).")
            return "fastvideo.attention.backends.video_sparse_attn_h3.MiniMaxH3VSABackend"

        if selected_backend == AttentionBackendEnum.SAGE_ATTN:
            raise ValueError(f"{selected_backend.name} is not supported on {cls.device_name}.")

        if selected_backend and selected_backend != AttentionBackendEnum.FLASH_ATTN:
            raise ValueError(f"Invalid attention backend for {cls.device_name}: {selected_backend}")

        return _select_rocm_flash_or_sdpa(head_size, dtype)

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return "fastvideo.distributed.device_communicators.cuda_communicator.CudaCommunicator"  # works for ROCm too
