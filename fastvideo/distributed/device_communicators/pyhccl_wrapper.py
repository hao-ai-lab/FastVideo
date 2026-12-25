import ctypes
import platform
from dataclasses import dataclass
from typing import Any

import torch
from torch.distributed import ReduceOp

from fastvideo.logger import init_logger
from fastvideo.utils import find_hccl_library

logger = init_logger(__name__)

_P = ctypes.POINTER
_c_int = ctypes.c_int
_c_size = ctypes.c_size_t

hcclResult_t = _c_int
hcclComm_t = ctypes.c_void_p
aclrtStream_t = ctypes.c_void_p
buffer_type = ctypes.c_void_p
hcclDataType_t = _c_int
hcclRedOp_t = _c_int


class hcclUniqueId(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_byte * 4108)]


class hcclDataTypeEnum:
    hcclInt8 = 0
    hcclInt16 = 1
    hcclInt32 = 2
    hcclFloat16 = 3
    hcclFloat32 = 4
    hcclInt64 = 5
    hcclUint64 = 6
    hcclUint8 = 7
    hcclUint16 = 8
    hcclUint32 = 9
    hcclFloat64 = 10
    hcclBfloat16 = 11
    hcclInt128 = 12

    _MAP = {
        torch.int8: hcclInt8,
        torch.uint8: hcclUint8,
        torch.int32: hcclInt32,
        torch.int64: hcclInt64,
        torch.float16: hcclFloat16,
        torch.float32: hcclFloat32,
        torch.float64: hcclFloat64,
        torch.bfloat16: hcclBfloat16,
    }

    @classmethod
    def from_torch(cls, dtype: torch.dtype) -> int:
        if dtype not in cls._MAP:
            raise ValueError(f"Unsupported dtype: {dtype}")
        return cls._MAP[dtype]


class hcclRedOpTypeEnum:
    hcclSum = 0
    hcclProd = 1
    hcclMax = 2
    hcclMin = 3

    _MAP = {ReduceOp.SUM: hcclSum, ReduceOp.PRODUCT: hcclProd, ReduceOp.MAX: hcclMax, ReduceOp.MIN: hcclMin}

    @classmethod
    def from_torch(cls, op: ReduceOp) -> int:
        # Compare with == and `op` on the left: a ReduceOp instance equals ReduceOp.SUM, but a dict lookup misses it.
        for torch_op, hccl_op in cls._MAP.items():
            if op == torch_op:
                return hccl_op
        raise ValueError(f"Unsupported op: {op}")


@dataclass
class Function:
    name: str
    restype: Any
    argtypes: list[Any]


class HCCLLibrary:
    exported_functions = [
        Function("HcclGetErrorString", ctypes.c_char_p, [hcclResult_t]),
        Function("HcclGetRootInfo", hcclResult_t, [_P(hcclUniqueId)]),
        Function("HcclCommInitRootInfo", hcclResult_t,
                 [_c_int, _P(hcclUniqueId), _c_int, _P(hcclComm_t)]),
        Function("HcclAllReduce", hcclResult_t,
                 [buffer_type, buffer_type, _c_size, hcclDataType_t, hcclRedOp_t, hcclComm_t, aclrtStream_t]),
        Function("HcclBroadcast", hcclResult_t,
                 [buffer_type, _c_size, hcclDataType_t, _c_int, hcclComm_t, aclrtStream_t]),
        Function("HcclCommDestroy", hcclResult_t, [hcclComm_t]),
    ]

    path_to_library_cache: dict[str, Any] = {}
    path_to_dict_mapping: dict[str, dict[str, Any]] = {}

    def __init__(self, so_file: str | None = None):
        path = so_file or find_hccl_library()
        try:
            if path not in HCCLLibrary.path_to_dict_mapping:
                HCCLLibrary.path_to_library_cache[path] = ctypes.CDLL(path)
            self.lib = HCCLLibrary.path_to_library_cache[path]
        except Exception:
            logger.error(
                "Failed to load HCCL library from %s. "
                "It is expected if you are not running on Ascend NPUs."
                "Otherwise, the hccl library might not exist, be corrupted "
                "or it does not support the current platform %s. "
                "If you already have the library, please set the "
                "environment variable FASTVIDEO_HCCL_SO_PATH"
                " to point to the correct hccl library path.",
                path,
                platform.platform(),
            )
            raise

        if path not in HCCLLibrary.path_to_dict_mapping:
            bound: dict[str, Any] = {}
            for spec in HCCLLibrary.exported_functions:
                sym = getattr(self.lib, spec.name)
                sym.restype, sym.argtypes = spec.restype, spec.argtypes
                bound[spec.name] = sym
            HCCLLibrary.path_to_dict_mapping[path] = bound
        self._funcs = HCCLLibrary.path_to_dict_mapping[path]

    def hcclGetErrorString(self, result: hcclResult_t) -> str:
        return self._funcs["HcclGetErrorString"](result).decode("utf-8")

    def HCCL_CHECK(self, result: hcclResult_t) -> None:
        if result != 0:
            raise RuntimeError(f"HCCL error: {self.hcclGetErrorString(result)}")

    def hcclGetUniqueId(self) -> hcclUniqueId:
        uid = hcclUniqueId()
        self.HCCL_CHECK(self._funcs["HcclGetRootInfo"](ctypes.byref(uid)))
        return uid

    def hcclCommInitRank(self, world_size: int, unique_id: hcclUniqueId, rank: int) -> hcclComm_t:
        comm = hcclComm_t()
        self.HCCL_CHECK(self._funcs["HcclCommInitRootInfo"](world_size, ctypes.byref(unique_id), rank,
                                                            ctypes.byref(comm)))
        return comm

    def hcclAllReduce(self, sendbuff: buffer_type, recvbuff: buffer_type, count: int, datatype: int, op: int,
                      comm: hcclComm_t, stream: aclrtStream_t) -> None:
        self.HCCL_CHECK(self._funcs["HcclAllReduce"](sendbuff, recvbuff, count, datatype, op, comm, stream))

    def hcclBroadcast(self, buf: buffer_type, count: int, datatype: int, root: int, comm: hcclComm_t,
                      stream: aclrtStream_t) -> None:
        self.HCCL_CHECK(self._funcs["HcclBroadcast"](buf, count, datatype, root, comm, stream))

    def hcclCommDestroy(self, comm: hcclComm_t) -> None:
        self.HCCL_CHECK(self._funcs["HcclCommDestroy"](comm))


__all__ = [
    "HCCLLibrary", "hcclDataTypeEnum", "hcclRedOpTypeEnum", "hcclUniqueId", "hcclComm_t", "aclrtStream_t", "buffer_type"
]
