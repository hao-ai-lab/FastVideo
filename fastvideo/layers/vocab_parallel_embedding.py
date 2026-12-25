# SPDX-License-Identifier: Apache-2.0
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter, UninitializedParameter

from fastvideo.distributed import (
    divide,
    get_tp_rank,
    get_tp_world_size,
    tensor_model_parallel_all_reduce,
)
from fastvideo.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
    method_has_implemented_embedding,
)
from fastvideo.models.parameter import BasevLLMParameter
from fastvideo.models.utils import set_weight_attrs
from fastvideo.platforms import current_platform

DEFAULT_VOCAB_PADDING_SIZE = 64


class UnquantizedEmbeddingMethod(QuantizeMethodBase):
    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        weight = Parameter(
            torch.empty(sum(output_partition_sizes), input_size_per_partition, dtype=params_dtype),
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, extra_weight_attrs)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        return F.linear(x, layer.weight, bias)

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_, layer.weight)


def pad_vocab_size(vocab_size: int, pad_to: int = DEFAULT_VOCAB_PADDING_SIZE) -> int:
    return ((vocab_size + pad_to - 1) // pad_to) * pad_to


def vocab_range_from_per_partition_vocab_size(
    per_partition_vocab_size: int,
    rank: int,
    offset: int = 0,
) -> Sequence[int]:
    start = rank * per_partition_vocab_size + offset
    return start, start + per_partition_vocab_size


def vocab_range_from_global_vocab_size(
    global_vocab_size: int,
    rank: int,
    world_size: int,
    offset: int = 0,
) -> Sequence[int]:
    return vocab_range_from_per_partition_vocab_size(divide(global_vocab_size, world_size), rank, offset=offset)


@dataclass
class VocabParallelEmbeddingShardIndices:
    padded_org_vocab_start_index: int
    padded_org_vocab_end_index: int
    padded_added_vocab_start_index: int
    padded_added_vocab_end_index: int
    org_vocab_start_index: int
    org_vocab_end_index: int
    added_vocab_start_index: int
    added_vocab_end_index: int

    @property
    def num_org_elements(self) -> int:
        return self.org_vocab_end_index - self.org_vocab_start_index

    @property
    def num_added_elements(self) -> int:
        return self.added_vocab_end_index - self.added_vocab_start_index

    @property
    def num_org_elements_padded(self) -> int:
        return self.padded_org_vocab_end_index - self.padded_org_vocab_start_index

    @property
    def num_added_elements_padded(self) -> int:
        return self.padded_added_vocab_end_index - self.padded_added_vocab_start_index

    @property
    def num_org_vocab_padding(self) -> int:
        return self.num_org_elements_padded - self.num_org_elements

    @property
    def num_added_vocab_padding(self) -> int:
        return self.num_added_elements_padded - self.num_added_elements

    @property
    def num_elements_padded(self) -> int:
        return self.num_org_elements_padded + self.num_added_elements_padded

    def __post_init__(self) -> None:
        assert self.padded_org_vocab_start_index <= self.padded_org_vocab_end_index
        assert self.padded_added_vocab_start_index <= self.padded_added_vocab_end_index
        assert self.org_vocab_start_index <= self.org_vocab_end_index
        assert self.added_vocab_start_index <= self.added_vocab_end_index
        assert self.org_vocab_start_index <= self.padded_org_vocab_start_index
        assert self.added_vocab_start_index <= self.padded_added_vocab_start_index
        assert self.org_vocab_end_index <= self.padded_org_vocab_end_index
        assert self.added_vocab_end_index <= self.padded_added_vocab_end_index
        assert self.num_org_elements <= self.num_org_elements_padded
        assert self.num_added_elements <= self.num_added_elements_padded


@torch.compile(dynamic=True, backend=current_platform.simple_compile_backend)
def get_masked_input_and_mask(
    input_: torch.Tensor,
    org_vocab_start_index: int,
    org_vocab_end_index: int,
    num_org_vocab_padding: int,
    added_vocab_start_index: int,
    added_vocab_end_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    in_org = (input_ >= org_vocab_start_index) & (input_ < org_vocab_end_index)
    in_added = (input_ >= added_vocab_start_index) & (input_ < added_vocab_end_index)
    org_span = (org_vocab_end_index - org_vocab_start_index) + num_org_vocab_padding
    shift = org_vocab_start_index * in_org + (added_vocab_start_index - org_span) * in_added
    keep = in_org | in_added
    return keep * (input_ - shift), ~keep


# Adapted from torch.nn.Embedding, note that we pad the vocabulary size to
class VocabParallelEmbedding(torch.nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        params_dtype: torch.dtype | None = None,
        org_num_embeddings: int | None = None,
        padding_size: int = DEFAULT_VOCAB_PADDING_SIZE,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        tp_rank = get_tp_rank()
        self.tp_size = get_tp_world_size()
        self.num_embeddings = num_embeddings
        self.padding_size = padding_size
        self.org_vocab_size = org_num_embeddings or num_embeddings
        self.num_added_embeddings = num_embeddings - self.org_vocab_size
        self.org_vocab_size_padded = pad_vocab_size(self.org_vocab_size, padding_size)
        self.num_embeddings_padded = pad_vocab_size(
            self.org_vocab_size_padded + self.num_added_embeddings,
            padding_size,
        )
        assert self.org_vocab_size_padded <= self.num_embeddings_padded

        self.shard_indices = self._get_indices(
            self.num_embeddings_padded,
            self.org_vocab_size_padded,
            self.num_embeddings,
            self.org_vocab_size,
            tp_rank,
            self.tp_size,
        )
        self.embedding_dim = embedding_dim

        qmethod = quant_config.get_quant_method(self, prefix=prefix) if quant_config is not None else None
        if qmethod is None:
            qmethod = UnquantizedEmbeddingMethod()
        if type(self.__class__) is VocabParallelEmbedding and not method_has_implemented_embedding(type(qmethod)):
            raise NotImplementedError(
                f"The class {type(qmethod).__name__} must implement "
                "the 'embedding' method, see UnquantizedEmbeddingMethod."
            )
        self.quant_method: QuantizeMethodBase = qmethod

        eff_dtype = torch.get_default_dtype() if params_dtype is None else params_dtype
        self.num_embeddings_per_partition = divide(self.num_embeddings_padded, self.tp_size)
        assert self.shard_indices.num_elements_padded == self.num_embeddings_per_partition
        self.num_org_embeddings_per_partition = self.shard_indices.num_org_elements
        self.num_added_embeddings_per_partition = self.shard_indices.num_added_elements

        self.quant_method.create_weights(
            self,
            self.embedding_dim,
            [self.num_embeddings_per_partition],
            self.embedding_dim,
            self.num_embeddings_padded,
            params_dtype=eff_dtype,
            weight_loader=self.weight_loader,
        )

    @classmethod
    def _get_indices(
        cls,
        vocab_size_padded: int,
        org_vocab_size_padded: int,
        vocab_size: int,
        org_vocab_size: int,
        tp_rank: int,
        tp_size: int,
    ) -> VocabParallelEmbeddingShardIndices:
        added_padded = vocab_size_padded - org_vocab_size_padded
        p_org_lo, p_org_hi = vocab_range_from_global_vocab_size(org_vocab_size_padded, tp_rank, tp_size)
        p_add_lo, p_add_hi = vocab_range_from_global_vocab_size(added_padded, tp_rank, tp_size, offset=org_vocab_size)
        return VocabParallelEmbeddingShardIndices(
            p_org_lo,
            p_org_hi,
            p_add_lo,
            p_add_hi,
            min(p_org_lo, org_vocab_size),
            min(p_org_hi, org_vocab_size),
            min(p_add_lo, vocab_size),
            min(p_add_hi, vocab_size),
        )

    def get_sharded_to_full_mapping(self) -> list[int] | None:
        if self.tp_size < 2:
            return None
        base_ids: list[int] = []
        added_ids: list[int] = []
        pad_ids: list[int] = []
        for rank in range(self.tp_size):
            si = self._get_indices(
                self.num_embeddings_padded,
                self.org_vocab_size_padded,
                self.num_embeddings,
                self.org_vocab_size,
                rank,
                self.tp_size,
            )
            r0 = self.num_embeddings_per_partition * rank
            org_end = r0 + si.num_org_elements
            org_pad_end = r0 + si.num_org_elements_padded
            add_end = org_pad_end + si.num_added_elements
            add_pad_end = org_pad_end + si.num_added_elements_padded
            assert add_pad_end == r0 + self.num_embeddings_per_partition
            base_ids.extend(range(r0, org_end))
            pad_ids.extend(range(org_end, org_pad_end))
            added_ids.extend(range(org_pad_end, add_end))
            pad_ids.extend(range(add_end, add_pad_end))
        mapping = base_ids + added_ids + pad_ids
        assert len(mapping) == self.num_embeddings_padded
        return mapping

    def weight_loader(self, param: Parameter, loaded_weight: torch.Tensor):
        out_dim = getattr(param, "output_dim", None)
        packed_dim = getattr(param, "packed_dim", None)

        if getattr(param, "is_gguf_weight_type", None):
            param.data.copy_(loaded_weight)
            param.weight_type = loaded_weight.item()
            return
        if isinstance(param, UninitializedParameter):
            dims = list(loaded_weight.shape)
            if out_dim is not None:
                dims[out_dim] = self.num_embeddings_per_partition
            param.materialize(tuple(dims), dtype=loaded_weight.dtype)

        if out_dim is None:
            assert param.data.shape == loaded_weight.shape
            param.data.copy_(loaded_weight)
            return

        lo = self.shard_indices.org_vocab_start_index
        width = self.shard_indices.org_vocab_end_index - lo
        if packed_dim is not None and packed_dim == out_dim:
            factor = param.packed_factor if isinstance(param, BasevLLMParameter) else param.pack_factor
            assert loaded_weight.shape[out_dim] == self.org_vocab_size // param.packed_factor
            lo //= factor
            width //= factor
        else:
            assert loaded_weight.shape[out_dim] == self.org_vocab_size

        shard = loaded_weight.narrow(out_dim, lo, width)
        rows = shard.shape[0]
        param[:rows].data.copy_(shard)
        param[rows:].data.fill_(0)

    def forward(self, input_):
        if self.tp_size > 1:
            si = self.shard_indices
            masked_ids, oob_mask = get_masked_input_and_mask(
                input_,
                si.org_vocab_start_index,
                si.org_vocab_end_index,
                si.num_org_vocab_padding,
                si.added_vocab_start_index,
                si.added_vocab_end_index,
            )
            emb = self.quant_method.embedding(self, masked_ids.long())
            emb.masked_fill_(oob_mask.unsqueeze(-1), 0)
        else:
            emb = self.quant_method.embedding(self, input_.long())
        return tensor_model_parallel_all_reduce(emb)

    def extra_repr(self) -> str:
        return (
            f"num_embeddings={self.num_embeddings_per_partition}, embedding_dim={self.embedding_dim}, "
            f"org_vocab_size={self.org_vocab_size}, num_embeddings_padded={self.num_embeddings_padded}, "
            f"tp_size={self.tp_size}"
        )
