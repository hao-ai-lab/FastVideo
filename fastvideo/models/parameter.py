# SPDX-License-Identifier: Apache-2.0
# Adapted from: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/model_executor/parameter.py
from collections.abc import Callable
from fractions import Fraction
from typing import Any

import torch
from torch.nn import Parameter

from fastvideo.distributed import get_tp_rank
from fastvideo.logger import init_logger
from fastvideo.models.utils import _make_synced_weight_loader

logger = init_logger(__name__)


def _adjust_shard_indexes_for_packing(shard_size, shard_offset, packed_factor) -> tuple[Any, Any]:
    return shard_size // packed_factor, shard_offset // packed_factor


class BasevLLMParameter(Parameter):
    def __new__(cls, data: torch.Tensor, **kwargs):
        return super().__new__(cls, data=data, requires_grad=False)

    def __init__(self, data: torch.Tensor, weight_loader: Callable):
        from fastvideo.platforms import current_platform

        # During weight loading, we often do something like:
        # narrowed_tensor = param.data.narrow(0, offset, len)
        # narrowed_tensor.copy_(real_weight)
        # expecting narrowed_tensor and param.data to share the same storage.
        # However, on TPUs, narrowed_tensor will lazily propagate to the base
        # tensor, which is param.data, leading to the redundant memory usage.
        # This sometimes causes OOM errors during model loading. To avoid this,
        # we sync the param tensor after its weight loader is called.
        self._weight_loader = _make_synced_weight_loader(weight_loader) if current_platform.is_tpu() else weight_loader

    @property
    def weight_loader(self):
        return self._weight_loader

    def _is_1d_and_scalar(self, loaded_weight: torch.Tensor) -> bool:
        return self.data.ndim == 1 and self.data.numel() == 1 and loaded_weight.ndim == 0 and loaded_weight.numel() == 1

    def _assert_and_load(self, loaded_weight: torch.Tensor) -> None:
        assert self.data.shape == loaded_weight.shape or self._is_1d_and_scalar(loaded_weight)
        self.data.copy_(loaded_weight)

    def load_column_parallel_weight(self, loaded_weight: torch.Tensor) -> None:
        self._assert_and_load(loaded_weight)

    def load_row_parallel_weight(self, loaded_weight: torch.Tensor) -> None:
        self._assert_and_load(loaded_weight)

    def load_merged_column_weight(self, loaded_weight: torch.Tensor, **kwargs) -> None:
        self._assert_and_load(loaded_weight)

    def load_qkv_weight(self, loaded_weight: torch.Tensor, **kwargs) -> None:
        self._assert_and_load(loaded_weight)


class _ColumnvLLMParameter(BasevLLMParameter):
    def __init__(self, output_dim: int, **kwargs):
        self._output_dim = output_dim
        super().__init__(**kwargs)

    @property
    def output_dim(self):
        return self._output_dim

    def _maybe_adjust_packing(self, shard_size: int, shard_offset: int) -> tuple[int, int]:
        if isinstance(self, (PackedColumnParameter, PackedvLLMParameter)) and self.packed_dim == self.output_dim:
            return self.adjust_shard_indexes_for_packing(shard_offset=shard_offset, shard_size=shard_size)
        return shard_size, shard_offset

    def load_column_parallel_weight(self, loaded_weight: torch.Tensor) -> None:
        rank = get_tp_rank()
        width = self.data.shape[self.output_dim]
        sliced = loaded_weight.narrow(self.output_dim, rank * width, width)
        assert self.data.shape == sliced.shape
        self.data.copy_(sliced)

    def load_merged_column_weight(self, loaded_weight: torch.Tensor, **kwargs) -> None:
        offset = kwargs.get("shard_offset")
        width = kwargs.get("shard_size")
        if offset is None or width is None:
            raise ValueError("shard_offset and shard_size must be provided")
        width, offset = self._maybe_adjust_packing(width, offset)
        rank = get_tp_rank()
        dst = self.data.narrow(self.output_dim, offset, width)
        src = loaded_weight.narrow(self.output_dim, rank * width, width)
        assert dst.shape == src.shape
        dst.copy_(src)

    def load_qkv_weight(self, loaded_weight: torch.Tensor, **kwargs) -> None:
        offset = kwargs.get("shard_offset")
        width = kwargs.get("shard_size")
        shard_id = kwargs.get("shard_id")
        num_heads = kwargs.get("num_heads")
        assert offset is not None and width is not None and shard_id is not None and num_heads is not None
        width, offset = self._maybe_adjust_packing(width, offset)
        rank = get_tp_rank()
        src_shard = rank if shard_id == "q" else rank // num_heads
        dst = self.data.narrow(self.output_dim, offset, width)
        src = loaded_weight.narrow(self.output_dim, src_shard * width, width)
        assert dst.shape == src.shape
        dst.copy_(src)


class RowvLLMParameter(BasevLLMParameter):
    def __init__(self, input_dim: int, **kwargs):
        self._input_dim = input_dim
        super().__init__(**kwargs)

    @property
    def input_dim(self):
        return self._input_dim

    def load_row_parallel_weight(self, loaded_weight: torch.Tensor) -> None:
        rank = get_tp_rank()
        width = self.data.shape[self.input_dim]
        sliced = loaded_weight.narrow(self.input_dim, rank * width, width)
        if sliced.ndim == 0:
            sliced = sliced.reshape(1)
        assert self.data.shape == sliced.shape
        self.data.copy_(sliced)


class ModelWeightParameter(_ColumnvLLMParameter, RowvLLMParameter):
    pass


class GroupQuantScaleParameter(_ColumnvLLMParameter, RowvLLMParameter):
    pass


class ChannelQuantScaleParameter(_ColumnvLLMParameter):
    pass


class BlockQuantScaleParameter(_ColumnvLLMParameter, RowvLLMParameter):
    pass


class PerTensorScaleParameter(BasevLLMParameter):
    """One scale per logical matrix of a fused linear layer (e.g. 3 for QKV), loaded by shard id.

    Additional parameter manipulation may be handled for each quantization config
    specifically, within process_weights_after_loading.
    """

    def __init__(self, **kwargs):
        self.qkv_idxs = {"q": 0, "k": 1, "v": 2}
        super().__init__(**kwargs)

    def _shard_id_as_int(self, shard_id: str | int) -> int:
        if isinstance(shard_id, int):
            return shard_id
        assert isinstance(shard_id, str) and shard_id in self.qkv_idxs
        return self.qkv_idxs[shard_id]

    # For row parallel layers, no sharding needed
    # load weight into parameter as is
    def load_row_parallel_weight(self, *args, **kwargs) -> None:
        super().load_row_parallel_weight(*args, **kwargs)

    def load_column_parallel_weight(self, *args, **kwargs) -> None:
        super().load_row_parallel_weight(*args, **kwargs)

    def load_merged_column_weight(self, *args, **kwargs) -> None:
        self._load_into_shard_id(*args, **kwargs)

    def load_qkv_weight(self, *args, **kwargs) -> None:
        self._load_into_shard_id(*args, **kwargs)

    def _load_into_shard_id(self, loaded_weight: torch.Tensor, shard_id: str | int, **kwargs) -> None:
        idx = self._shard_id_as_int(shard_id)
        # AutoFP8 scales do not have a shape
        # compressed-tensors scales do have a shape
        if loaded_weight.ndim != 0:
            assert loaded_weight.shape[0] == 1
            loaded_weight = loaded_weight[0]
        dst = self.data[idx]
        assert dst.shape == loaded_weight.shape
        dst.copy_(loaded_weight)


class _PackedParamMixin:
    def __init__(self, packed_factor: int | Fraction, packed_dim: int, **kwargs):
        self._packed_factor = packed_factor
        self._packed_dim = packed_dim
        super().__init__(**kwargs)

    @property
    def packed_dim(self):
        return self._packed_dim

    @property
    def packed_factor(self):
        return self._packed_factor

    def adjust_shard_indexes_for_packing(self, shard_size, shard_offset) -> tuple[Any, Any]:
        return _adjust_shard_indexes_for_packing(shard_size, shard_offset, self.packed_factor)


class PackedColumnParameter(_PackedParamMixin, _ColumnvLLMParameter):
    pass


class PackedvLLMParameter(_PackedParamMixin, ModelWeightParameter):
    """Weights packed on disk, e.g. GPTQ Marlin int4 or int8 weights packed into int32."""


def permute_param_layout_(param: BasevLLMParameter, input_dim: int, output_dim: int, **kwargs) -> BasevLLMParameter:
    """Permute ``param`` in place to the given input/output (and packed) dims, asserting if it would need repacking."""
    cur_in = getattr(param, "input_dim", None)
    cur_out = getattr(param, "output_dim", None)
    if cur_in is None or cur_out is None:
        assert param.data.dim() == 2, (
            "permute_param_layout_ only supports 2D parameters when either input_dim or output_dim is not set"
        )
        assert cur_in is not None or cur_out is not None, "either input or output dim must be set"
        if cur_in is None:
            cur_in = (cur_out + 1) % 2
        if cur_out is None:
            cur_out = (cur_in + 1) % 2

    order = [ax for ax in range(param.data.dim()) if ax not in (cur_in, cur_out)]
    order.insert(input_dim, cur_in)
    order.insert(output_dim, cur_out)

    if "packed_dim" in kwargs:
        assert hasattr(param, "packed_dim") and param.packed_dim == order[kwargs["packed_dim"]], (
            "permute_param_layout_ currently doesn't support repacking"
        )

    param.data = param.data.permute(*order)
    if hasattr(param, "_input_dim"):
        param._input_dim = input_dim
    if hasattr(param, "_output_dim"):
        param._output_dim = output_dim
    if "packed_dim" in kwargs and hasattr(param, "_packed_dim"):
        param._packed_dim = kwargs["packed_dim"]
    return param
