# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/distributed/device_communicators/pynccl_wrapper.py

# This file is a pure Python wrapper for the NCCL library.
# The main purpose is to use NCCL combined with CUDA graph.
# Before writing this script, we tried the following approach:
# 1. We tried to use `cupy`, it calls NCCL correctly, but `cupy` itself
#  often gets stuck when initializing the NCCL communicator.
# 2. We tried to use `torch.distributed`, but `torch.distributed.all_reduce`
#  contains many other potential cuda APIs, that are not allowed during
#  capturing the CUDA graph. For further details, please check
# https://discuss.pytorch.org/t/pytorch-cudagraph-with-nccl-operation-failed/ .
#
# Another rejected idea is to write a C/C++ binding for NCCL. It is usually
# doable, but we often encounter issues related with nccl versions, and need
# to switch between different versions of NCCL. See
# https://github.com/NVIDIA/nccl/issues/1234 for more details.
# A C/C++ binding is not flexible enough to handle this. It requires
# recompilation of the code every time we want to switch between different
# versions. This current implementation, with a **pure** Python wrapper, is
# more flexible. We can easily switch between different versions of NCCL by
# changing the environment variable `FASTVIDEO_NCCL_SO_PATH`, or the `so_file`
# variable in the code.

#TODO(will): support FASTVIDEO_NCCL_SO_PATH
import ctypes
import platform
from dataclasses import dataclass
from typing import Any

import torch
from torch.distributed import ReduceOp

from fastvideo.logger import init_logger
from fastvideo.utils import find_nccl_library

logger = init_logger(__name__)

# === export types and functions from nccl to Python ===
# for the original nccl definition, please check
# https://github.com/NVIDIA/nccl/blob/master/src/nccl.h.in
_P = ctypes.POINTER
_c_int = ctypes.c_int
_c_size = ctypes.c_size_t

ncclResult_t = _c_int
ncclComm_t = ctypes.c_void_p
cudaStream_t = ctypes.c_void_p
buffer_type = ctypes.c_void_p
ncclDataType_t = _c_int
ncclRedOp_t = _c_int


class ncclUniqueId(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_byte * 128)]


class ncclDataTypeEnum:
    ncclInt8 = ncclChar = 0
    ncclUint8 = 1
    ncclInt32 = ncclInt = 2
    ncclUint32 = 3
    ncclInt64 = 4
    ncclUint64 = 5
    ncclFloat16 = ncclHalf = 6
    ncclFloat32 = ncclFloat = 7
    ncclFloat64 = ncclDouble = 8
    ncclBfloat16 = 9
    ncclNumTypes = 10

    _MAP = {
        torch.int8: ncclInt8,
        torch.uint8: ncclUint8,
        torch.int32: ncclInt32,
        torch.int64: ncclInt64,
        torch.float16: ncclFloat16,
        torch.float32: ncclFloat32,
        torch.float64: ncclFloat64,
        torch.bfloat16: ncclBfloat16,
    }

    @classmethod
    def from_torch(cls, dtype: torch.dtype) -> int:
        if dtype not in cls._MAP:
            raise ValueError(f"Unsupported dtype: {dtype}")
        return cls._MAP[dtype]


class ncclRedOpTypeEnum:
    ncclSum = 0
    ncclProd = 1
    ncclMax = 2
    ncclMin = 3
    ncclAvg = 4
    ncclNumOps = 5

    _MAP = {
        ReduceOp.SUM: ncclSum,
        ReduceOp.PRODUCT: ncclProd,
        ReduceOp.MAX: ncclMax,
        ReduceOp.MIN: ncclMin,
        ReduceOp.AVG: ncclAvg,
    }

    @classmethod
    def from_torch(cls, op: ReduceOp) -> int:
        # Compare with == and `op` on the left: a ReduceOp instance equals ReduceOp.SUM, but a dict lookup misses it.
        for torch_op, nccl_op in cls._MAP.items():
            if op == torch_op:
                return nccl_op
        raise ValueError(f"Unsupported op: {op}")


@dataclass
class Function:
    name: str
    restype: Any
    argtypes: list[Any]


class NCCLLibrary:
    # C signatures are in nccl.h. ncclComm_t and cudaStream_t are already pointer types.
    exported_functions = [
        Function("ncclGetErrorString", ctypes.c_char_p, [ncclResult_t]),
        Function("ncclGetVersion", ncclResult_t, [_P(_c_int)]),
        Function("ncclGetUniqueId", ncclResult_t, [_P(ncclUniqueId)]),
        Function("ncclCommInitRank", ncclResult_t, [_P(ncclComm_t), _c_int, ncclUniqueId, _c_int]),
        Function("ncclAllReduce", ncclResult_t,
                 [buffer_type, buffer_type, _c_size, ncclDataType_t, ncclRedOp_t, ncclComm_t, cudaStream_t]),
        Function("ncclAllGather", ncclResult_t,
                 [buffer_type, buffer_type, _c_size, ncclDataType_t, ncclComm_t, cudaStream_t]),
        Function("ncclReduceScatter", ncclResult_t,
                 [buffer_type, buffer_type, _c_size, ncclDataType_t, ncclRedOp_t, ncclComm_t, cudaStream_t]),
        Function("ncclSend", ncclResult_t, [buffer_type, _c_size, ncclDataType_t, _c_int, ncclComm_t, cudaStream_t]),
        Function("ncclRecv", ncclResult_t, [buffer_type, _c_size, ncclDataType_t, _c_int, ncclComm_t, cudaStream_t]),
        Function("ncclBroadcast", ncclResult_t,
                 [buffer_type, buffer_type, _c_size, ncclDataType_t, _c_int, ncclComm_t, cudaStream_t]),
        # be cautious! this is a collective call, it will block until all
        # processes in the communicator have called this function.
        # because Python object destruction can happen in random order,
        # it is better not to call it at all.
        Function("ncclCommDestroy", ncclResult_t, [ncclComm_t]),
    ]

    path_to_library_cache: dict[str, Any] = {}
    path_to_dict_mapping: dict[str, dict[str, Any]] = {}

    def __init__(self, so_file: str | None = None):
        path = so_file or find_nccl_library()
        try:
            if path not in NCCLLibrary.path_to_dict_mapping:
                NCCLLibrary.path_to_library_cache[path] = ctypes.CDLL(path)
            self.lib = NCCLLibrary.path_to_library_cache[path]
        except Exception:
            logger.error(
                "Failed to load NCCL library from %s ."
                "It is expected if you are not running on NVIDIA/AMD GPUs."
                "Otherwise, the nccl library might not exist, be corrupted "
                "or it does not support the current platform %s."
                "If you already have the library, please set the "
                "environment variable FASTVIDEO_NCCL_SO_PATH"
                " to point to the correct nccl library path.",
                path,
                platform.platform(),
            )
            raise

        if path not in NCCLLibrary.path_to_dict_mapping:
            bound: dict[str, Any] = {}
            for spec in NCCLLibrary.exported_functions:
                sym = getattr(self.lib, spec.name)
                sym.restype, sym.argtypes = spec.restype, spec.argtypes
                bound[spec.name] = sym
            NCCLLibrary.path_to_dict_mapping[path] = bound
        self._funcs = NCCLLibrary.path_to_dict_mapping[path]

    def ncclGetErrorString(self, result: ncclResult_t) -> str:
        return str(self._funcs["ncclGetErrorString"](result).decode("utf-8"))

    def NCCL_CHECK(self, result: ncclResult_t) -> None:
        if result != 0:
            raise RuntimeError(f"NCCL error: {self.ncclGetErrorString(result)}")

    def ncclGetVersion(self) -> str:
        raw = _c_int()
        self.NCCL_CHECK(self._funcs["ncclGetVersion"](ctypes.byref(raw)))
        s = str(raw.value)  # something like 21903 --> "2.19.3"
        return f"{s[0].lstrip('0')}.{s[1:3].lstrip('0')}.{s[3:].lstrip('0')}"

    def ncclGetUniqueId(self) -> ncclUniqueId:
        uid = ncclUniqueId()
        self.NCCL_CHECK(self._funcs["ncclGetUniqueId"](ctypes.byref(uid)))
        return uid

    def ncclCommInitRank(self, world_size: int, unique_id: ncclUniqueId, rank: int) -> ncclComm_t:
        comm = ncclComm_t()
        self.NCCL_CHECK(self._funcs["ncclCommInitRank"](ctypes.byref(comm), world_size, unique_id, rank))
        return comm

    def ncclAllReduce(self, sendbuff: buffer_type, recvbuff: buffer_type, count: int, datatype: int, op: int,
                      comm: ncclComm_t, stream: cudaStream_t) -> None:
        self.NCCL_CHECK(self._funcs["ncclAllReduce"](sendbuff, recvbuff, count, datatype, op, comm, stream))

    def ncclReduceScatter(self, sendbuff: buffer_type, recvbuff: buffer_type, count: int, datatype: int, op: int,
                          comm: ncclComm_t, stream: cudaStream_t) -> None:
        self.NCCL_CHECK(self._funcs["ncclReduceScatter"](sendbuff, recvbuff, count, datatype, op, comm, stream))

    def ncclAllGather(self, sendbuff: buffer_type, recvbuff: buffer_type, count: int, datatype: int, comm: ncclComm_t,
                      stream: cudaStream_t) -> None:
        self.NCCL_CHECK(self._funcs["ncclAllGather"](sendbuff, recvbuff, count, datatype, comm, stream))

    def ncclSend(self, sendbuff: buffer_type, count: int, datatype: int, dest: int, comm: ncclComm_t,
                 stream: cudaStream_t) -> None:
        self.NCCL_CHECK(self._funcs["ncclSend"](sendbuff, count, datatype, dest, comm, stream))

    def ncclRecv(self, recvbuff: buffer_type, count: int, datatype: int, src: int, comm: ncclComm_t,
                 stream: cudaStream_t) -> None:
        self.NCCL_CHECK(self._funcs["ncclRecv"](recvbuff, count, datatype, src, comm, stream))

    def ncclBroadcast(self, sendbuff: buffer_type, recvbuff: buffer_type, count: int, datatype: int, root: int,
                      comm: ncclComm_t, stream: cudaStream_t) -> None:
        self.NCCL_CHECK(self._funcs["ncclBroadcast"](sendbuff, recvbuff, count, datatype, root, comm, stream))

    def ncclCommDestroy(self, comm: ncclComm_t) -> None:
        self.NCCL_CHECK(self._funcs["ncclCommDestroy"](comm))


__all__ = [
    "NCCLLibrary", "ncclDataTypeEnum", "ncclRedOpTypeEnum", "ncclUniqueId", "ncclComm_t", "cudaStream_t", "buffer_type"
]
