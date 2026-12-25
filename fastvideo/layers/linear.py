# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/model_executor/layers/linear.py

from abc import abstractmethod
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from fastvideo.distributed import (
    divide,
    get_tp_rank,
    get_tp_world_size,
    split_tensor_along_last_dim,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from fastvideo.layers.quantization.base_config import QuantizationConfig, QuantizeMethodBase
from fastvideo.logger import init_logger

# yapf: disable
from fastvideo.models.parameter import (BasevLLMParameter,
                                        BlockQuantScaleParameter,
                                        PackedColumnParameter,
                                        PackedvLLMParameter,
                                        PerTensorScaleParameter,
                                        RowvLLMParameter)
# yapf: enable
from fastvideo.models.utils import set_weight_attrs

logger = init_logger(__name__)

WEIGHT_LOADER_V2_SUPPORTED = [
    "CompressedTensorsLinearMethod",
    "AWQMarlinLinearMethod",
    "AWQLinearMethod",
    "GPTQMarlinLinearMethod",
    "Fp8LinearMethod",
    "MarlinLinearMethod",
    "QQQLinearMethod",
    "GPTQMarlin24LinearMethod",
    "TPUInt8LinearMethod",
    "GPTQLinearMethod",
    "FBGEMMFp8LinearMethod",
    "ModelOptFp8LinearMethod",
    "IPEXAWQLinearMethod",
    "IPEXGPTQLinearMethod",
    "HQQMarlinMethod",
    "QuarkLinearMethod",
]

_QKV_SHARD_INDEX = {"q": 0, "k": 1, "v": 2}


def adjust_scalar_to_fused_array(param: torch.Tensor, loaded_weight: torch.Tensor,
                                 shard_id: str | int) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice a fused (QKV or MLP) param, which holds one scale per logical matrix, at ``shard_id``."""
    if isinstance(shard_id, str):
        shard_id = _QKV_SHARD_INDEX[shard_id]
    elif not isinstance(shard_id, int):
        raise ValueError(f"Unknown Shard Id {shard_id}")

    # AutoFP8 scales do not have a shape
    # compressed-tensors scales do have a shape
    if len(loaded_weight.shape) != 0:
        assert loaded_weight.shape[0] == 1
        loaded_weight = loaded_weight[0]

    return param[shard_id], loaded_weight


def _with_shape(loaded_weight: torch.Tensor) -> torch.Tensor:
    # Scales on disk often do not have a shape (such as in the case of AutoFP8).
    return loaded_weight.reshape(1) if len(loaded_weight.shape) == 0 else loaded_weight


def _copy_weight(param_data: torch.Tensor, loaded_weight: torch.Tensor) -> None:
    assert param_data.shape == loaded_weight.shape
    param_data.copy_(loaded_weight)


def _load_tp_shard(param: Parameter, loaded_weight: torch.Tensor, dim: int | None) -> None:
    """Copy this tensor-parallel rank's slice of ``loaded_weight`` along ``dim`` into ``param``."""
    tp_rank = get_tp_rank()
    # bitsandbytes loads the weights of the specific portion, no need to narrow
    if dim is not None and not getattr(param, "is_sharded_weight", False):
        shard_size = param.data.shape[dim]
        loaded_weight = loaded_weight.narrow(dim, tp_rank * shard_size, shard_size)
    _copy_weight(param.data, _with_shape(loaded_weight))


def _load_fused_weight(layer: torch.nn.Module, param: Parameter, loaded_weight: torch.Tensor,
                       shards: list[tuple[Any, int, int]]) -> None:
    """Load a weight that is already fused on disk (e.g., Phi-3's gate_up_proj and qkv_proj) shard by shard."""
    output_dim = getattr(param, "output_dim", None)
    if output_dim is None:
        param_data = param.data
        if getattr(param, "needs_scalar_to_array", False):
            param_data, loaded_weight = adjust_scalar_to_fused_array(param_data, loaded_weight, 0)
        _copy_weight(param_data, loaded_weight)
        return
    for shard_id, shard_offset, shard_size in shards:
        layer.weight_loader(param, loaded_weight.narrow(output_dim, shard_offset, shard_size), shard_id)


def _load_fused_weight_v2(layer: torch.nn.Module, param: BasevLLMParameter, loaded_weight: torch.Tensor,
                          shards: list[tuple[Any, int, int]]) -> None:
    """Split a layer that is already fused on disk, which has no shard id, and load each shard with its id.

    An example of a model with these fused layers: https://huggingface.co/microsoft/Phi-3-mini-4k-instruct
    """
    for shard_id, shard_offset, shard_size in shards:
        # If quantized, we need to adjust the offset and size to account for the packing.
        if isinstance(param, PackedColumnParameter | PackedvLLMParameter) and param.packed_dim == param.output_dim:
            shard_size, shard_offset = param.adjust_shard_indexes_for_packing(shard_size=shard_size,
                                                                              shard_offset=shard_offset)
        layer.weight_loader_v2(param, loaded_weight.narrow(param.output_dim, shard_offset, shard_size), shard_id)


class LinearMethodBase(QuantizeMethodBase):
    """Base class for different (maybe quantized) linear methods."""

    @abstractmethod
    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        """Create the weights of a linear layer and set them as attributes of the layer.

        Args:
            layer: The layer that is using the LinearMethodBase factory.
            input_size_per_partition: Size of the weight input dim on rank X.
            output_partition_sizes: Sizes of the output dim of each logical
                weight on rank X. E.g., output_partition_sizes for QKVLinear
                is a list contains the width of Wq, Wk, Wv on rank X.
            input_size: Size of the input dim of the weight across all ranks.
            output_size: Size of the output dim of the weight across all ranks.
            params_dtype: Datatype of the parameters.
        """
        raise NotImplementedError

    @abstractmethod
    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply the weights in layer to the input tensor. Expects create_weights to have been called before."""
        raise NotImplementedError


class UnquantizedLinearMethod(LinearMethodBase):
    """Linear method without quantization."""

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        weight = Parameter(
            torch.empty(sum(output_partition_sizes), input_size_per_partition, dtype=params_dtype),
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, extra_weight_attrs)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # NOTE: this assumes that we are using amp when using cuda; amp isn't supported in mps, so cast the bias there
        if bias is not None and not torch.cuda.is_available():
            bias = bias.to(x.dtype)
        return F.linear(x, layer.weight, bias)


class LinearBase(torch.nn.Module):
    """Base linear layer.

    Args:
        input_size: input dimension of the linear layer.
        output_size: output dimension of the linear layer.
        bias: If true, add bias.
        skip_bias_add: This was added to enable performance optimizations where bias can be fused with other
                       element-wise operations. If true, skip adding bias but instead return it.
        params_dtype: Data type for the parameters.
        quant_config: Quantization configure.
        prefix: The name of the layer in the state dict, including all parents (e.g. model.layers.0.qkv_proj)
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.skip_bias_add = skip_bias_add
        self.params_dtype = torch.get_default_dtype() if params_dtype is None else params_dtype
        self.quant_config = quant_config
        self.prefix = prefix
        quant_method = None if quant_config is None else quant_config.get_quant_method(self, prefix=prefix)
        # ``get_quant_method`` returns ``None`` for layers the config has decided not to quantize (e.g. ``NVFP4Config``
        # only tags a curated subset of LTX-2 attention/FFN layers). These behave like a plain ``nn.Linear``.
        self.quant_method: QuantizeMethodBase | None = (UnquantizedLinearMethod()
                                                        if quant_method is None else quant_method)

    def _create_partition_weights(self) -> None:
        assert self.quant_method is not None
        self.quant_method.create_weights(
            layer=self,
            input_size_per_partition=self.input_size_per_partition,
            output_partition_sizes=self.output_partition_sizes,
            input_size=self.input_size,
            output_size=self.output_size,
            params_dtype=self.params_dtype,
            weight_loader=(self.weight_loader_v2 if self.quant_method.__class__.__name__ in WEIGHT_LOADER_V2_SUPPORTED
                           else self.weight_loader),
        )

    def _create_bias(self, bias: bool, size: int, dtype: torch.dtype | None) -> None:
        if bias:
            self.bias = Parameter(torch.empty(size, dtype=dtype))
            set_weight_attrs(self.bias, {"output_dim": 0, "weight_loader": self.weight_loader})
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, Parameter | None]:
        raise NotImplementedError


class ReplicatedLinear(LinearBase):
    """Replicated linear layer. See ``LinearBase`` for the arguments."""

    # Opt-in instrumentation: when True, ``forward`` records every unique ``(input_shape, output_shape)`` pair
    # across all instances with the subclass that produced it, to show which GEMM shapes need quantized kernels.
    enable_shape_tracking = False
    _shape_to_layer_types: dict[tuple[torch.Size, torch.Size], set[str]] = {}

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = True,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__(input_size, output_size, skip_bias_add, params_dtype, quant_config, prefix=prefix)
        assert self.quant_method is not None
        self.quant_method.create_weights(
            self,
            self.input_size,
            [self.output_size],
            self.input_size,
            self.output_size,
            self.params_dtype,
            weight_loader=self.weight_loader,
        )
        self._create_bias(bias, self.output_size, self.params_dtype)

    def weight_loader(self, param: Parameter, loaded_weight: torch.Tensor) -> None:
        loaded_weight = _with_shape(loaded_weight)
        assert param.size() == loaded_weight.size(), (f"Tried to load weights of size {loaded_weight.size()}"
                                                      f"to a parameter of size {param.size()}")
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, Parameter | None]:
        assert self.quant_method is not None
        output = self.quant_method.apply(self, x, None if self.skip_bias_add else self.bias)
        if self.enable_shape_tracking:
            self._track_shape(x.shape, output.shape)
        return output, (self.bias if self.skip_bias_add else None)

    def extra_repr(self) -> str:
        return f"in_features={self.input_size}, output_features={self.output_size}, bias={self.bias is not None}"

    @classmethod
    def get_shape_mapping(cls) -> dict:
        """Get the mapping from (input_shape, output_shape) to layer types."""
        return cls._shape_to_layer_types.copy()

    @classmethod
    def reset_shape_tracking(cls) -> None:
        """Clear tracked shapes and layer type mappings."""
        cls._shape_to_layer_types.clear()

    def _track_shape(self, input_shape: torch.Size, output_shape: torch.Size) -> None:
        shape_key = (input_shape, output_shape)
        if shape_key not in self._shape_to_layer_types:
            self._shape_to_layer_types[shape_key] = set()
            logger.debug("Layer: %s | input shape: %s --> output shape: %s, Quant Method: %s", self.prefix, input_shape,
                         output_shape, self.quant_method.__class__.__name__)
        self._shape_to_layer_types[shape_key].add(self.__class__.__name__)

    @classmethod
    def print_shape_summary(cls) -> None:
        """Log a summary of all unique shapes and their layer types."""
        if not cls._shape_to_layer_types:
            logger.info("No shapes have been processed yet.")
            return

        lines = [
            "=== Matrix Multiplication Shape Summary ===",
            f"Total unique shapes: {len(cls._shape_to_layer_types)}",
        ]
        for i, ((input_shape, output_shape), layer_types) in enumerate(cls._shape_to_layer_types.items(), 1):
            lines.append(f"{i}. Input: {input_shape} → Output: {output_shape}")
            lines.append(f"   Layer types: {', '.join(sorted(layer_types))}")
        logger.info("\n".join(lines))


class ColumnParallelLinear(LinearBase):
    """Linear layer with column parallelism.

    The linear layer is defined as Y = XA + b. A is parallelized along
    its second dimension as A = [A_1, ..., A_p].

    Args (see ``LinearBase`` for the others):
        gather_output: If true, call all-gather on output and make Y available
                       to all GPUs, otherwise, every GPU will have its output
                       which is Y_i = XA_i
        output_sizes: list of output sizes packed into one output, like for QKV
                       the list would be size 3.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = True,
        gather_output: bool = False,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        output_sizes: list[int] | None = None,
        prefix: str = "",
    ):
        # Divide the weight matrix along the last dimension.
        self.tp_size = get_tp_world_size()
        self.input_size_per_partition = input_size
        self.output_size_per_partition = divide(output_size, self.tp_size)
        # If QKV or MergedColumn, use output size of each partition.
        partition_sizes = self.output_sizes if hasattr(self, "output_sizes") else [output_size]
        self.output_partition_sizes = [divide(size, self.tp_size) for size in partition_sizes]

        super().__init__(input_size, output_size, skip_bias_add, params_dtype, quant_config, prefix)
        self.gather_output = gather_output
        self._create_partition_weights()
        self._create_bias(bias, self.output_size_per_partition, params_dtype)

    def weight_loader(self, param: Parameter, loaded_weight: torch.Tensor) -> None:
        _load_tp_shard(param, loaded_weight, getattr(param, "output_dim", None))

    def weight_loader_v2(self, param: Parameter, loaded_weight: torch.Tensor) -> None:
        param.load_column_parallel_weight(loaded_weight=_with_shape(loaded_weight))

    def forward(self, input_: torch.Tensor) -> tuple[torch.Tensor, Parameter | None]:
        assert self.quant_method is not None
        output = self.quant_method.apply(self, input_, None if self.skip_bias_add else self.bias)
        if self.gather_output:
            output = tensor_model_parallel_all_gather(output)
        return output, (self.bias if self.skip_bias_add else None)

    def extra_repr(self) -> str:
        return (f"in_features={self.input_size}, output_features={self.output_size_per_partition}, "
                f"bias={self.bias is not None}, tp_size={get_tp_world_size()}, gather_output={self.gather_output}")


class MergedColumnParallelLinear(ColumnParallelLinear):
    """Packed linear layers with column parallelism.

    Similar to ColumnParallelLinear, but the weight matrix is concatenated
    along the output dimension. When the weight matrix is loaded, the
    different partitions are sharded separately.

    Args (see ``ColumnParallelLinear`` for the others):
        output_sizes: list of output dimensions of the linear layer.
    """

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        bias: bool = True,
        gather_output: bool = False,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        self.output_sizes = output_sizes
        tp_size = get_tp_world_size()
        assert all(output_size % tp_size == 0 for output_size in output_sizes)
        super().__init__(
            input_size=input_size,
            output_size=sum(output_sizes),
            bias=bias,
            gather_output=gather_output,
            skip_bias_add=skip_bias_add,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=prefix,
        )

    def _fused_shards(self) -> list[tuple[int, int, int]]:
        """(shard_id, shard_offset, shard_size) of each output in a fused weight."""
        return [(i, sum(self.output_sizes[:i]), size) for i, size in enumerate(self.output_sizes)]

    def weight_loader(
        self,
        param: Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: int | None = None,
    ) -> None:
        if loaded_shard_id is None:
            _load_fused_weight(self, param, loaded_weight, self._fused_shards())
            return

        assert loaded_shard_id < len(self.output_sizes)
        tp_rank, tp_size = get_tp_rank(), get_tp_world_size()
        param_data = param.data
        output_dim = getattr(param, "output_dim", None)
        if output_dim is not None:
            shard_offset = sum(self.output_sizes[:loaded_shard_id]) // tp_size
            shard_size = self.output_sizes[loaded_shard_id] // tp_size
            param_data = param_data.narrow(output_dim, shard_offset, shard_size)
            # bitsandbytes loads the weights of the specific portion, no need to narrow
            if not getattr(param, "is_sharded_weight", False):
                loaded_weight = loaded_weight.narrow(output_dim, tp_rank * shard_size, shard_size)
        elif getattr(param, "is_metadata", False):
            # Special case for AQLM codebooks: metadata indicates fixed size concatenated along dim 0
            shard_size = loaded_weight.shape[0]
            param_data = param_data.narrow(0, loaded_shard_id * shard_size, shard_size)
        elif getattr(param, "needs_scalar_to_array", False):
            # Special case for per-tensor scales in fused case.
            param_data, loaded_weight = adjust_scalar_to_fused_array(param_data, loaded_weight, loaded_shard_id)
        elif not getattr(param, "ignore_warning", False):
            logger.warning("Loading a weight without `output_dim` attribute in "
                           "MergedColumnParallelLinear, assume the weight is "
                           "the same for all partitions.")
        _copy_weight(param_data, loaded_weight)

    def _load_fused_module_from_checkpoint(self, param: BasevLLMParameter, loaded_weight: torch.Tensor) -> None:
        _load_fused_weight_v2(self, param, loaded_weight, self._fused_shards())

    def weight_loader_v2(
        self,
        param: BasevLLMParameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: int | None = None,
    ) -> None:
        if loaded_shard_id is None:
            if isinstance(param, PerTensorScaleParameter):
                param.load_merged_column_weight(loaded_weight=loaded_weight, shard_id=0)
            elif type(param) in (RowvLLMParameter, BasevLLMParameter):
                param.load_merged_column_weight(loaded_weight=loaded_weight)
            else:
                # TODO: @dsikka - move to parameter.py
                self._load_fused_module_from_checkpoint(param, loaded_weight)
            return

        assert loaded_shard_id < len(self.output_sizes)
        tp_size = get_tp_world_size()
        if isinstance(param, BlockQuantScaleParameter):
            # FIXME(will): add fp8 support (offsets and sizes in units of the quant_config's weight_block_size)
            raise NotImplementedError("FP8 is not implemented yet")

        param.load_merged_column_weight(
            loaded_weight=loaded_weight,
            shard_id=loaded_shard_id,
            shard_offset=sum(self.output_sizes[:loaded_shard_id]) // tp_size,
            shard_size=self.output_sizes[loaded_shard_id] // tp_size,
        )


class QKVParallelLinear(ColumnParallelLinear):
    """Linear layers for the attention's QKV transformation.

    Linear layers for the linear transformation of the query, key, and value
    vectors in the attention layer. The weight matrix is concatenated along
    the output dimension. The layer is parallelized along the head dimension.
    When the number of key/value heads is smaller than the number of query
    heads (e.g., multi-query/grouped-query attention), the key/value head may
    be replicated while the query heads are partitioned.

    Args (see ``LinearBase`` for the others):
        hidden_size: input hidden state size of the transformer.
        head_size: size of each attention head.
        total_num_heads: total number of attention query heads.
        total_num_kv_heads: total number of attention key/value heads. If
                            None, assume total_num_kv_heads = total_num_heads.
    """

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = True,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        self.hidden_size = hidden_size
        self.head_size = head_size
        self.total_num_heads = total_num_heads
        self.total_num_kv_heads = total_num_heads if total_num_kv_heads is None else total_num_kv_heads
        # Divide the weight matrix along the last dimension.
        tp_size = get_tp_world_size()
        self.num_heads = divide(self.total_num_heads, tp_size)
        if tp_size >= self.total_num_kv_heads:
            self.num_kv_heads = 1
            self.num_kv_head_replicas = divide(tp_size, self.total_num_kv_heads)
        else:
            self.num_kv_heads = divide(self.total_num_kv_heads, tp_size)
            self.num_kv_head_replicas = 1
        q_size = self.num_heads * self.head_size * tp_size
        kv_size = self.num_kv_heads * self.head_size * tp_size
        self.output_sizes = [q_size, kv_size, kv_size]

        super().__init__(
            input_size=self.hidden_size,
            output_size=q_size + 2 * kv_size,
            bias=bias,
            gather_output=False,
            skip_bias_add=skip_bias_add,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=prefix,
        )

    def _get_shard_offset_mapping(self, loaded_shard_id: str) -> int | None:
        return {
            "q": 0,
            "k": self.num_heads * self.head_size,
            "v": (self.num_heads + self.num_kv_heads) * self.head_size,
            "total": (self.num_heads + 2 * self.num_kv_heads) * self.head_size,
        }.get(loaded_shard_id)

    def _get_shard_size_mapping(self, loaded_shard_id: str) -> int | None:
        return {
            "q": self.num_heads * self.head_size,
            "k": self.num_kv_heads * self.head_size,
            "v": self.num_kv_heads * self.head_size,
        }.get(loaded_shard_id)

    def _fused_shards(self) -> list[tuple[str, int, int]]:
        """(shard_id, shard_offset, shard_size) of Q, K and V in a fused weight."""
        q_size = self.total_num_heads * self.head_size
        kv_size = self.total_num_kv_heads * self.head_size
        return [("q", 0, q_size), ("k", q_size, kv_size), ("v", q_size + kv_size, kv_size)]

    def _load_fused_module_from_checkpoint(self, param: BasevLLMParameter, loaded_weight: torch.Tensor):
        _load_fused_weight_v2(self, param, loaded_weight, self._fused_shards())

    def weight_loader_v2(
        self,
        param: BasevLLMParameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: str | None = None,
    ):
        if loaded_shard_id is None:  # special case for certain models
            if isinstance(param, PerTensorScaleParameter):
                param.load_qkv_weight(loaded_weight=loaded_weight, shard_id=0)
            elif type(param) in (RowvLLMParameter, BasevLLMParameter):
                param.load_qkv_weight(loaded_weight=loaded_weight)
            else:
                # TODO: @dsikka - move to parameter.py
                self._load_fused_module_from_checkpoint(param, loaded_weight)
            return

        assert loaded_shard_id in ["q", "k", "v"]
        param.load_qkv_weight(
            loaded_weight=loaded_weight,
            num_heads=self.num_kv_head_replicas,
            shard_id=loaded_shard_id,
            shard_offset=self._get_shard_offset_mapping(loaded_shard_id),
            shard_size=self._get_shard_size_mapping(loaded_shard_id),
        )

    def weight_loader(
        self,
        param: Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: str | None = None,
    ):
        if loaded_shard_id is None:
            _load_fused_weight(self, param, loaded_weight, self._fused_shards())
            return

        tp_rank = get_tp_rank()
        assert loaded_shard_id in ["q", "k", "v"]
        param_data = param.data
        output_dim = getattr(param, "output_dim", None)
        if output_dim is not None:
            shard_offset = self._get_shard_offset_mapping(loaded_shard_id)
            shard_size = self._get_shard_size_mapping(loaded_shard_id)
            assert shard_offset is not None and shard_size is not None
            param_data = param_data.narrow(output_dim, shard_offset, shard_size)
            # bitsandbytes loads the weights of the specific portion, no need to narrow
            if not getattr(param, "is_sharded_weight", False):
                shard_idx = tp_rank if loaded_shard_id == "q" else tp_rank // self.num_kv_head_replicas
                loaded_weight = loaded_weight.narrow(output_dim, shard_idx * shard_size, shard_size)
        elif getattr(param, "is_metadata", False):
            # Special case for AQLM codebooks: metadata indicates fixed size concatenated along dim 0
            size = loaded_weight.shape[0]
            param_data = param_data.narrow(0, _QKV_SHARD_INDEX[loaded_shard_id] * size, size)
        elif getattr(param, "needs_scalar_to_array", False):
            # Special case for per-tensor scales in fused case.
            param_data, loaded_weight = adjust_scalar_to_fused_array(param_data, loaded_weight, loaded_shard_id)
        elif not getattr(param, "ignore_warning", False):
            logger.warning("Loading a weight without `output_dim` attribute in "
                           "QKVParallelLinear, assume the weight is the same "
                           "for all partitions.")
        _copy_weight(param_data, loaded_weight)


class RowParallelLinear(LinearBase):
    """Linear layer with row parallelism.

    The linear layer is defined as Y = XA + b. A is parallelized along
    its first dimension as A = [A_1; ...; A_p] and X along its second
    dimension as X = [X_1, ..., X_p]. Note that bias is not parallelized.

    Args (see ``LinearBase`` for the others):
        input_is_parallel: If true, we assume that the input is already
                           split across the GPUs and we do not split
                           again.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = True,
        input_is_parallel: bool = True,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        reduce_results: bool = True,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        # Divide the weight matrix along the first dimension.
        self.tp_rank = get_tp_rank()
        self.tp_size = get_tp_world_size()
        self.input_size_per_partition = divide(input_size, self.tp_size)
        self.output_size_per_partition = output_size
        self.output_partition_sizes = [output_size]

        super().__init__(input_size, output_size, skip_bias_add, params_dtype, quant_config, prefix)
        self.input_is_parallel = input_is_parallel
        self.reduce_results = reduce_results

        self._create_partition_weights()
        if not reduce_results and (bias and not skip_bias_add):
            raise ValueError("When not reduce the results, adding bias to the "
                             "results can lead to incorrect results")
        self._create_bias(bias, self.output_size, params_dtype)

    def weight_loader(self, param: Parameter, loaded_weight: torch.Tensor):
        _load_tp_shard(param, loaded_weight, getattr(param, "input_dim", None))

    def weight_loader_v2(self, param: BasevLLMParameter, loaded_weight: torch.Tensor):
        param.load_row_parallel_weight(loaded_weight=_with_shape(loaded_weight))

    def forward(self, input_) -> tuple[torch.Tensor, Parameter | None]:
        if self.input_is_parallel:
            input_parallel = input_
        else:
            splitted_input = split_tensor_along_last_dim(input_, num_partitions=self.tp_size)
            input_parallel = splitted_input[get_tp_rank()].contiguous()

        assert self.quant_method is not None
        # Only fuse bias add into GEMM for rank 0 (this ensures that
        # bias will not get added more than once in TP>1 case)
        bias_ = None if (self.tp_rank > 0 or self.skip_bias_add) else self.bias
        output = self.quant_method.apply(self, input_parallel, bias=bias_)
        if self.reduce_results and self.tp_size > 1:
            output = tensor_model_parallel_all_reduce(output)
        return output, (self.bias if self.skip_bias_add else None)

    def extra_repr(self) -> str:
        return (f"input_features={self.input_size_per_partition}, output_features={self.output_size}, "
                f"bias={self.bias is not None}, tp_size={self.tp_size}, reduce_results={self.reduce_results}")
