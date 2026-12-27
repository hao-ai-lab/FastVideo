# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the LoRA side branch used on packed (NVFP4/FP8-like) linears.

A packed linear cannot absorb a low-rank delta without being re-quantized, so the adapter runs beside it as
``y = base(x) + strength * (alpha / rank) * B(A x)``. A stand-in packed method (int8 weight times a scale) keeps
the tests on CPU while exercising the same wrapper state the real NVFP4/FP8 methods leave behind: no ``weight``
parameter and a populated ``_nvfp4_weight`` buffer.
"""

from __future__ import annotations

import io

import pytest
import torch
import torch.nn.functional as F

import fastvideo.envs as envs
from fastvideo.layers.lora import linear as lora_linear
from fastvideo.layers.linear import ReplicatedLinear
from fastvideo.layers.lora.linear import BaseLayerWithLoRA, get_lora_layer, requires_side_branch

IN, OUT, RANK = 16, 12, 4


@pytest.fixture(autouse=True)
def _eager_forward(monkeypatch: pytest.MonkeyPatch):
    """``BaseLayerWithLoRA.forward`` is ``torch.compile``d; run it eagerly, and merge on CPU even on MPS hosts.

    Dynamo flags go through ``config.patch``: its module serves them via ``__getattr__``, so a
    ``monkeypatch.setattr`` teardown deletes the flag instead of restoring it (pytest 9).
    """
    monkeypatch.setattr(lora_linear, "get_local_torch_device", lambda: torch.device("cpu"))
    with torch._dynamo.config.patch(disable=True):
        yield


@pytest.fixture
def dynamo_enabled():
    """Re-enable dynamo inside the autouse eager scope for tests that compile on purpose."""
    with torch._dynamo.config.patch(disable=False):
        yield


class _PackedMethod:
    """Stand-in for a packed-weight quant method: dequantizes ``_nvfp4_weight * scale`` on every call."""

    def apply(self, layer, x, bias=None):
        weight = layer._nvfp4_weight.to(x.dtype) * layer._packed_scale.to(x.dtype)
        return F.linear(x, weight, bias)


def _dense_linear(seed: int = 0) -> ReplicatedLinear:
    torch.manual_seed(seed)
    layer = ReplicatedLinear(IN, OUT, bias=False, params_dtype=torch.bfloat16)
    with torch.no_grad():
        layer.weight.copy_(torch.randn(OUT, IN))
    return layer


def _packed_linear(seed: int = 0) -> ReplicatedLinear:
    layer = _dense_linear(seed)
    quantized = torch.round(layer.weight.detach().float() * 8).to(torch.int8)
    layer.register_parameter("weight", None)
    layer.register_buffer("_nvfp4_weight", quantized, persistent=False)
    layer.register_buffer("_packed_scale", torch.tensor(1 / 8), persistent=False)
    layer.quant_method = _PackedMethod()
    return layer


def test_a_wrapped_layer_without_an_adapter_runs_the_base_layer() -> None:
    """A dense wrapper with no adapter is the base layer.

    The pipeline wraps every linear when the first runtime adapter is set. A render that then runs without one, or a
    load that failed part-way, must still produce the base model's output instead of failing on the missing factors.
    """
    base = _dense_linear()
    wrapped = get_lora_layer(base)
    assert not wrapped.side_branch and wrapped.lora_A is None
    x = torch.randn(2, IN, dtype=torch.bfloat16)
    with torch.no_grad():
        assert torch.equal(wrapped(x)[0], base(x)[0])


@pytest.mark.parametrize("packed", [False, True])
def test_wrapped_layer_at_strength_zero_is_bitwise_the_base_layer(packed: bool) -> None:
    base = _packed_linear() if packed else _dense_linear()
    x = _x()
    with torch.no_grad():
        # Taken before wrapping, so a merge that wrongly rewrites the shared base weight cannot also change it.
        expected = base(x)[0].clone()
    layer = get_lora_layer(base)
    layer.set_lora_weights(*_factors(), lora_alpha=8, strength=0.0)
    assert layer.lora_A is not None and layer.lora_strength == 0.0
    with torch.no_grad():
        assert torch.equal(layer(x)[0], expected)


@pytest.mark.parametrize("backend", ["eager", "inductor"])
@pytest.mark.parametrize("adapter", [False, True])
def test_wrapping_does_not_change_a_compiled_block(dynamo_enabled, backend: str, adapter: bool) -> None:
    """Under a caller's compile the base layer is traced with the block, as it is unwrapped; the wrapper adds no
    region of its own, so the compiled block is unchanged with no adapter or at strength 0."""
    if backend == "inductor" and not torch.cuda.is_available():
        pytest.skip("Inductor execution requires a CUDA GPU for this regression")
    device = torch.device("cuda" if backend == "inductor" else "cpu")
    torch._dynamo.reset()

    class Block(torch.nn.Module):

        def __init__(self, proj: torch.nn.Module) -> None:
            super().__init__()
            self.proj = proj

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x)[0] + x[..., :OUT]

    x = _x().to(device)
    try:
        with torch.no_grad():
            expected = torch.compile(Block(_packed_linear().to(device)), backend=backend, fullgraph=True)(x)
            torch._dynamo.reset()
            layer = get_lora_layer(_packed_linear().to(device))
            if adapter:
                layer.set_lora_weights(*(factor.to(device) for factor in _factors()), lora_alpha=8, strength=0.0)
            actual = torch.compile(Block(layer), backend=backend, fullgraph=True)(x)
        assert torch.equal(actual, expected)
    finally:
        torch._dynamo.reset()


def test_wrapper_adds_no_compiled_region_around_the_base_layer(monkeypatch: pytest.MonkeyPatch,
                                                               dynamo_enabled) -> None:
    """Compiling a packed base layer on its own changes its numerics, so an uncompiled caller runs it eagerly."""
    torch._dynamo.reset()
    base = _packed_linear()
    layer = get_lora_layer(base)
    layer.set_lora_weights(*_factors(), lora_alpha=8, strength=0.5)
    seen: list[bool] = []
    original = base.forward

    def spy(x: torch.Tensor):
        seen.append(torch.compiler.is_compiling())
        return original(x)

    monkeypatch.setattr(base, "forward", spy)
    with torch.no_grad():
        layer(_x())
    assert seen == [False]


def _factors(seed: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(RANK, IN, generator=generator), torch.randn(OUT, RANK, generator=generator)


def _x(seed: int = 2) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(3, 5, IN, generator=generator).to(torch.bfloat16)


def test_packed_linear_selects_side_branch_and_dense_linear_merges() -> None:
    assert requires_side_branch(_packed_linear())
    assert not requires_side_branch(_dense_linear())
    assert get_lora_layer(_packed_linear()).side_branch
    assert not get_lora_layer(_dense_linear()).side_branch


@pytest.mark.parametrize("packed", [False, True])
def test_env_forces_side_branch_on_retained_dense_weight(packed: bool) -> None:
    base = _dense_linear()
    if packed:
        base.register_buffer("_nvfp4_weight", torch.zeros(1), persistent=False)
    assert not get_lora_layer(base).side_branch
    with envs.FASTVIDEO_LORA_SIDE_BRANCH.override(True):
        assert get_lora_layer(base).side_branch


def test_side_branch_chunked_update_matches_the_full_product(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lora_linear, "_SIDE_BRANCH_CHUNK_BYTES", 64)
    base = _packed_linear()
    layer = get_lora_layer(base)
    a, b = _factors()
    layer.set_lora_weights(a, b, lora_alpha=8, strength=0.75)
    x = _x()

    out, _ = layer(x)

    expected = base(x)[0].float() + 0.75 * (8 / RANK) * (x.float() @ a.bfloat16().float().T @ b.bfloat16().float().T)
    torch.testing.assert_close(out.float(), expected, atol=0.15, rtol=0.05)


@pytest.mark.parametrize("backend", ["eager", "inductor"])
def test_side_branch_chunked_update_compiles_fullgraph(monkeypatch: pytest.MonkeyPatch, dynamo_enabled,
                                                       backend: str) -> None:
    if backend == "inductor" and not torch.cuda.is_available():
        pytest.skip("Inductor execution requires a CUDA GPU for this regression")
    device = torch.device("cuda" if backend == "inductor" else "cpu")
    monkeypatch.setattr(lora_linear, "_SIDE_BRANCH_CHUNK_BYTES", 64)
    torch._dynamo.reset()
    base = _packed_linear().to(device)
    packed_before = base._nvfp4_weight.clone()
    layer = get_lora_layer(base)
    a, b = (factor.to(device) for factor in _factors())
    layer.set_lora_weights(a, b, lora_alpha=8, strength=0.75)

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = layer

        def forward(self, x):
            return self.proj(x)[0] + x[..., :OUT]

    block = Block()
    compiled = torch.compile(block, backend=backend, fullgraph=True)
    try:
        with torch.inference_mode():
            for tokens in (5, 7):
                x = torch.randn(3, tokens, IN, device=device, dtype=torch.bfloat16)
                base_out = base(x)[0].float()
                delta = x.float() @ a.bfloat16().float().T @ b.bfloat16().float().T
                expected = base_out + 0.75 * (8 / RANK) * delta + x[..., :OUT].float()
                out = compiled(x)
                torch.testing.assert_close(out.float(), expected, atol=0.2, rtol=0.05)
            layer.lora_strength = 0.0
            torch.testing.assert_close(compiled(x), base(x)[0] + x[..., :OUT], rtol=0, atol=0)
            layer.lora_strength = 0.5
            expected = base_out + 0.5 * (8 / RANK) * delta + x[..., :OUT].float()
            torch.testing.assert_close(compiled(x).float(), expected, atol=0.2, rtol=0.05)
        assert torch.equal(base._nvfp4_weight, packed_before)
    finally:
        torch._dynamo.reset()


def test_side_branch_strength_changes_do_not_recompile(dynamo_enabled) -> None:
    """A float strength is guarded by value, so fullgraph would fail after ``recompile_limit`` distinct strengths."""
    torch._dynamo.reset()
    base = _packed_linear()
    layer = get_lora_layer(base)
    a, b = _factors()
    layer.set_lora_weights(a, b, lora_alpha=8)
    graphs = []

    def backend(graph_module, example_inputs):
        graphs.append(graph_module)
        return graph_module

    compiled = torch.compile(lambda x: layer(x)[0], backend=backend, fullgraph=True)
    x = torch.randn(3, 5, IN, dtype=torch.bfloat16)
    delta = x.float() @ a.bfloat16().float().T @ b.bfloat16().float().T
    try:
        with torch.inference_mode(), torch._dynamo.config.patch(recompile_limit=2):
            for step in range(1, 21):
                layer.lora_strength = step / 20
                expected = base(x)[0].float() + step / 20 * (8 / RANK) * delta
                torch.testing.assert_close(compiled(x).float(), expected, atol=0.2, rtol=0.05)
        assert len(graphs) == 1
    finally:
        torch._dynamo.reset()


def test_side_branch_matches_base_plus_scaled_low_rank_product() -> None:
    base = _packed_linear()
    layer = get_lora_layer(base)
    a, b = _factors()
    layer.set_lora_weights(a, b, lora_alpha=8, strength=0.75)
    x = _x()

    out, _ = layer(x)

    expected = base(x)[0].float() + 0.75 * (8 / RANK) * (x.float() @ a.bfloat16().float().T @ b.bfloat16().float().T)
    torch.testing.assert_close(out.float(), expected, atol=0.15, rtol=0.05)
    assert not layer.merged


def test_side_branch_never_modifies_the_packed_base_weight() -> None:
    base = _packed_linear()
    packed_before = base._nvfp4_weight.clone()
    layer = get_lora_layer(base)
    a, b = _factors()

    layer.set_lora_weights(a, b, strength=1.0)
    layer.merge_lora_weights()
    layer.unmerge_lora_weights()

    assert torch.equal(base._nvfp4_weight, packed_before)
    assert base.weight is None
    assert layer.cpu_weight is None


def test_strength_zero_is_bitwise_identical_to_the_unadapted_layer() -> None:
    base = _packed_linear()
    x = _x()
    reference, _ = base(x)
    layer = get_lora_layer(base)
    a, b = _factors()

    layer.set_lora_weights(a, b, lora_alpha=16, strength=0.0)
    out, _ = layer(x)

    assert torch.equal(out, reference)


def test_strength_can_change_at_runtime_without_reloading() -> None:
    layer = get_lora_layer(_packed_linear())
    a, b = _factors()
    x = _x()
    layer.set_lora_weights(a, b, strength=1.0)
    full, _ = layer(x)
    layer.set_lora_weights(a, b, strength=0.5)
    half, _ = layer(x)
    layer.set_lora_weights(a, b, strength=0.0)
    off, _ = layer(x)

    base_out, _ = layer.base_layer(x)
    torch.testing.assert_close((half - base_out).float(), 0.5 * (full - base_out).float(), atol=0.1, rtol=0.05)
    assert torch.equal(off, base_out)


def test_layer_without_an_adapter_behaves_like_the_base_layer() -> None:
    base = _packed_linear()
    layer = get_lora_layer(base)
    x = _x()
    assert torch.equal(layer(x)[0], base(x)[0])


def test_side_branch_rejects_accumulating_a_second_adapter() -> None:
    layer = get_lora_layer(_packed_linear())
    a, b = _factors()
    layer.set_lora_weights(a, b)
    with pytest.raises(ValueError, match="Accumulating"):
        layer.set_lora_weights(a, b, accumulate=True)


@pytest.mark.parametrize("mode", ["dense", "training", "side_branch"])
def test_invalid_replacement_keeps_the_current_adapter(mode: str) -> None:
    training = mode == "training"
    base = _packed_linear() if mode == "side_branch" else _dense_linear()
    layer = get_lora_layer(base, lora_rank=RANK, lora_alpha=RANK, training_mode=training)
    a, b = _factors()
    layer.set_lora_weights(a, b, lora_alpha=RANK, strength=0.5, training_mode=training)
    previous_a, previous_b = layer.lora_A, layer.lora_B
    inputs = _x()
    output = layer(inputs)[0].detach().clone()
    assert (layer.cpu_weight is None) == (training or mode == "side_branch")

    invalid = [
        (a, b, float("nan"), 1.0),
        (a, b, RANK, float("inf")),
        (a.unsqueeze(0), b, RANK, 1.0),
        (a[:0], b[:, :0], RANK, 1.0),
        (a, b[:, :-1], RANK, 1.0),
        (a[:, :-1], b, RANK, 1.0),
        (a, b[:-1], RANK, 1.0),
    ]
    for new_a, new_b, alpha, strength in invalid:
        with pytest.raises(ValueError):
            layer.set_lora_weights(new_a, new_b, lora_alpha=alpha, strength=strength, training_mode=training)
        assert layer.lora_A is previous_a and layer.lora_B is previous_b
        assert layer.lora_strength == 0.5 and layer.lora_alpha == RANK
        torch.testing.assert_close(layer(inputs)[0], output, rtol=0, atol=0)


@pytest.mark.parametrize("axis", ["row", "column"])
def test_parallel_layer_merges_full_factors_into_local_partition(monkeypatch, axis: str) -> None:
    from fastvideo.layers import linear

    monkeypatch.setattr(linear, "get_tp_world_size", lambda: 2)
    monkeypatch.setattr(linear, "get_tp_rank", lambda: 1)
    monkeypatch.setattr(lora_linear, "get_tp_rank", lambda: 1)
    projection = linear.RowParallelLinear if axis == "row" else linear.ColumnParallelLinear
    base = projection(IN, OUT, bias=False, params_dtype=torch.float32)
    base.weight.data.zero_()
    layer = get_lora_layer(base)
    a, b = _factors()
    layer.set_lora_weights(a, b)
    full_delta = b @ a
    expected = full_delta[:, IN // 2:] if axis == "row" else full_delta[OUT // 2:, :]
    torch.testing.assert_close(layer.base_layer.weight, expected)


def test_fused_training_layer_accepts_stacked_projection_factors(monkeypatch) -> None:
    from fastvideo.layers import linear

    monkeypatch.setattr(linear, "get_tp_world_size", lambda: 1)
    base = linear.MergedColumnParallelLinear(IN, [OUT, OUT], bias=False, params_dtype=torch.bfloat16)
    layer = get_lora_layer(base, lora_rank=RANK, lora_alpha=RANK, training_mode=True)
    a, b = _factors()
    fused_b = torch.stack([b, b * 2])
    layer.set_lora_weights(a, fused_b, training_mode=True)
    torch.testing.assert_close(layer.lora_B, fused_b)
    with pytest.raises(ValueError, match="finite"):
        layer.set_lora_weights(a, fused_b, strength=float("nan"), training_mode=True)


def test_dense_linear_still_merges_and_unmerges_exactly() -> None:
    base = _dense_linear()
    original = base.weight.detach().clone()
    layer = get_lora_layer(base)
    a, b = _factors()

    layer.set_lora_weights(a, b, lora_alpha=RANK, strength=1.0)
    assert layer.merged
    assert not torch.equal(base.weight.detach(), original)
    layer.unmerge_lora_weights()
    assert torch.equal(base.weight.detach(), original)


def test_parallel_wrappers_keep_merging() -> None:
    assert BaseLayerWithLoRA.supports_side_branch
    from fastvideo.layers.lora.linear import ColumnParallelLinearWithLoRA, RowParallelLinearWithLoRA
    assert not ColumnParallelLinearWithLoRA.supports_side_branch
    assert not RowParallelLinearWithLoRA.supports_side_branch


def test_packed_nvfp4_side_branch_can_skip_repacking() -> None:
    from fastvideo.layers.quantization.nvfp4_config import NVFP4QuantizeMethod
    from fastvideo.pipelines.lora_pipeline import _all_side_branch

    base = _packed_linear()
    base.quant_method = object.__new__(NVFP4QuantizeMethod)
    assert _all_side_branch([get_lora_layer(base)])


def test_runtime_adapter_on_packed_nvfp4_without_constructor_lora_is_not_blocked() -> None:
    from types import SimpleNamespace

    from fastvideo.layers.quantization.nvfp4_config import NVFP4QuantizeMethod
    from fastvideo.pipelines.lora_pipeline import LoRAPipeline

    base = _packed_linear()
    base.quant_method = object.__new__(NVFP4QuantizeMethod)
    transformer = torch.nn.Module()
    transformer.layer = base
    pipeline = SimpleNamespace(_setting_constructor_adapter=False,
                               _constructor_dense_lora_path=None,
                               cur_adapter_name="",
                               cur_adapter_path="",
                               cur_adapter_strength=1.0,
                               lora_adapter_paths={},
                               lora_adapters={},
                               lora_initialized=False,
                               lora_layers={},
                               trainable_transformer_modules={"transformer": transformer})

    def convert_to_lora_layers() -> None:
        transformer.layer = get_lora_layer(base)
        layers = SimpleNamespace(lora_layers_by_block=lambda: iter([(None, {"layer": transformer.layer})]))
        pipeline.lora_layers["transformer"] = layers
        pipeline.lora_initialized = True

    pipeline.convert_to_lora_layers = convert_to_lora_layers
    with pytest.raises(ValueError, match="not found in the pipeline"):
        LoRAPipeline.set_lora_adapter(pipeline, "runtime-adapter")
    assert transformer.layer.side_branch


def test_forced_side_branch_over_unpacked_quantized_base_still_packs(env_overrides) -> None:
    """FASTVIDEO_LORA_SIDE_BRANCH=1 over a dense checkpoint must still run the deferred NVFP4/MXFP8 packing."""
    from fastvideo.layers.quantization.mxfp8_config import MXFP8QuantizeMethod
    from fastvideo.layers.quantization.nvfp4_config import NVFP4QuantizeMethod
    from fastvideo.pipelines import lora_pipeline

    env_overrides.enter_context(envs.FASTVIDEO_LORA_SIDE_BRANCH.override(True))
    for method_cls, buffer in ((NVFP4QuantizeMethod, "_nvfp4_weight"), (MXFP8QuantizeMethod, "_mxfp8_weight")):
        base = _dense_linear()
        base.quant_method = object.__new__(method_cls)
        base.register_buffer(buffer, None, persistent=False)
        layer = get_lora_layer(base)
        assert layer.side_branch
        assert not lora_pipeline._all_side_branch([layer]), f"{buffer}: unpacked base must not skip packing"

        base.register_buffer(buffer, torch.zeros(1), persistent=False)
        assert lora_pipeline._all_side_branch([layer]), f"{buffer}: once packed, repacking is skipped"


def _attention_only_block(env_overrides):
    """A block whose attention is LoRA-wrapped while its FFN linear still awaits the NVFP4 packing."""
    from types import SimpleNamespace

    from fastvideo.layers.quantization.nvfp4_config import NVFP4QuantizeMethod

    env_overrides.enter_context(envs.FASTVIDEO_LORA_SIDE_BRANCH.override(True))
    attention = get_lora_layer(_dense_linear())
    ffn = _dense_linear(seed=2)
    ffn.quant_method = object.__new__(NVFP4QuantizeMethod)
    ffn.register_buffer("_nvfp4_weight", None, persistent=False)
    block = torch.nn.Module()
    block.attn = attention
    block.ff = ffn
    layers = SimpleNamespace(lora_layers_by_block=lambda: iter([(block, {"attn": attention})]))
    pipeline = SimpleNamespace(lora_layers={"transformer": layers}, trainable_transformer_modules={})
    return pipeline, block, ffn


@pytest.mark.parametrize("method_name", ["merge_lora_weights", "unmerge_lora_weights"])
def test_unwrapped_linear_awaiting_packing_blocks_the_repack_skip(monkeypatch: pytest.MonkeyPatch,
                                                                  env_overrides,
                                                                  method_name: str) -> None:
    from fastvideo.pipelines import lora_pipeline

    pipeline, block, ffn = _attention_only_block(env_overrides)
    skips: list[bool] = []
    monkeypatch.setattr(lora_pipeline, "_convert_quantized_weights_after_lora_change",
                        lambda modules, skip=False: skips.append(skip))

    getattr(lora_pipeline.LoRAPipeline, method_name)(pipeline)
    assert skips == [False]

    ffn.register_buffer("_nvfp4_weight", torch.zeros(1), persistent=False)
    getattr(lora_pipeline.LoRAPipeline, method_name)(pipeline)
    assert skips == [False, True]


def test_attention_only_adapter_skips_repack_only_once_the_whole_block_is_packed(
        env_overrides) -> None:
    from fastvideo.pipelines.lora_pipeline import _all_side_branch

    pipeline, block, ffn = _attention_only_block(env_overrides)
    layers = list(pipeline.lora_layers["transformer"].lora_layers_by_block())[0][1].values()

    assert not _all_side_branch(layers, [block])
    ffn.register_buffer("_nvfp4_weight", torch.zeros(1), persistent=False)
    assert _all_side_branch(layers, [block])


def test_unmerge_after_a_second_merge_restores_the_original_weight() -> None:
    """Restoring must copy the snapshot: aliasing it on its own device lets the next merge overwrite it."""
    base = _dense_linear()
    original = base.weight.detach().clone()
    layer = get_lora_layer(base)
    layer.set_lora_weights(*_factors(1), lora_alpha=8, strength=1.0)
    layer.set_lora_weights(*_factors(2), lora_alpha=8, strength=1.0)

    layer.unmerge_lora_weights()

    assert torch.equal(layer.base_layer.weight, original)


def _accumulated_dense_layer(device="cpu", adapters=2):
    with torch.no_grad():
        base = ReplicatedLinear(4, 4, bias=False, params_dtype=torch.bfloat16).to(device)
        base.weight.fill_(10)
        layer = get_lora_layer(base)
        for index, update in enumerate([2, 5, 3, 4][:adapters]):
            layer.set_lora_weights(torch.ones(1, 4, dtype=torch.bfloat16, device=device),
                                   torch.full((4, 1), update, dtype=torch.bfloat16, device=device),
                                   accumulate=index > 0)
    return layer, torch.ones(2, 4, dtype=torch.bfloat16, device=device)


def test_merged_adapter_history_keeps_only_cpu_snapshots() -> None:
    layer, _ = _accumulated_dense_layer()
    assert len(layer._active_loras) == 2
    assert not layer._unmerged_lora_A and not layer._unmerged_lora_B
    layer.to("meta")
    assert all(parameter.device.type == "meta" for parameter in layer.parameters())
    assert all(tensor.device.type == "cpu" for contribution in layer._active_loras
               for tensor in (contribution.lora_A, contribution.lora_B))


def test_unified_memory_history_shares_adapter_storage(monkeypatch) -> None:
    monkeypatch.setattr(lora_linear, "_unified_memory_weight", lambda weight: True)
    layer, _ = _accumulated_dense_layer(adapters=1)
    saved = layer._active_loras[0]
    assert saved.lora_A.data_ptr() == layer.lora_A.data_ptr()
    assert saved.lora_B.data_ptr() == layer.lora_B.data_ptr()


def test_first_adapter_on_a_sharded_layer_without_a_snapshot(monkeypatch) -> None:
    # Unified memory keeps no base snapshot, and FSDP makes the weight a DTensor. Nothing is merged yet, so there is
    # nothing to restore.
    monkeypatch.setattr(lora_linear, "_skips_unmerge_snapshot", lambda base_layer: True)
    base = ReplicatedLinear(4, 4, bias=False)
    layer = BaseLayerWithLoRA(base)
    weight = base.weight.detach().clone()
    monkeypatch.setattr(lora_linear, "DTensor", torch.nn.Parameter)
    layer._reset_to_base_weight()
    assert not layer.merged
    assert torch.equal(base.weight, weight)


def test_unmerged_history_follows_module_moves_and_is_visible_to_offloader(env_overrides) -> None:
    from fastvideo.hooks.layerwise_offload import _offload_tensors

    env_overrides.enter_context(envs.FASTVIDEO_LAYERWISE_OFFLOAD_BUFFERS.override(False))
    layer, x = _accumulated_dense_layer()
    layer.unmerge_lora_weights()
    managed = dict(_offload_tensors(layer))
    for name in ("_unmerged_lora_A.0", "_unmerged_lora_B.0"):
        assert name in managed
        assert name in dict(layer.named_buffers())
        assert name not in dict(layer.named_parameters())
        assert name not in layer.state_dict()
        assert not managed[name].requires_grad
    layer.to(dtype=torch.float64)
    with torch.no_grad():
        torch.testing.assert_close(layer(x.double())[0], torch.full((2, 4), 68.0, dtype=torch.float64), rtol=0, atol=0)
    assert all(parameter.dtype == torch.float64 for parameter in layer._unmerged_lora_A)
    layer.to("meta")
    assert all(parameter.device.type == "meta" for parameter in layer.parameters())
    assert all(buffer.device.type == "meta" for buffer in layer.buffers())
    assert all(tensor.device.type == "cpu" for contribution in layer._active_loras
               for tensor in (contribution.lora_A, contribution.lora_B))


@pytest.mark.parametrize("adapters", [1, 2, 4])
def test_checkpoint_tensor_keys_do_not_depend_on_unmerged_staging(adapters) -> None:
    layer, _ = _accumulated_dense_layer(adapters=adapters)
    expected = {"base_layer.weight", "lora_A", "lora_B"}
    assert set(layer.state_dict()) == expected
    layer.unmerge_lora_weights()
    assert set(layer.state_dict()) == expected
    layer.merge_lora_weights()
    assert set(layer.state_dict()) == expected


@pytest.mark.parametrize("unmerged", [False, True])
def test_checkpoint_reload_with_same_base_and_adapter_configuration(unmerged) -> None:
    source, x = _accumulated_dense_layer()
    target, _ = _accumulated_dense_layer()
    with torch.no_grad():
        source.lora_B.fill_(6)
        source.merge_lora_weights()
        if unmerged:
            source.unmerge_lora_weights()
            target.unmerge_lora_weights()
        checkpoint = io.BytesIO()
        torch.save(source.state_dict(), checkpoint)
        checkpoint.seek(0)
        target.load_state_dict(torch.load(checkpoint, weights_only=True), strict=True)
        expected = source(x)[0]
        torch.testing.assert_close(target(x)[0], expected, rtol=0, atol=0)
        target.unmerge_lora_weights()
        torch.testing.assert_close(target(x)[0], expected, rtol=0, atol=0)
        target.merge_lora_weights()
        torch.testing.assert_close(target(x)[0], expected, rtol=0, atol=0)


def test_unmerged_checkpoint_load_does_not_require_staged_target_buffers() -> None:
    source, x = _accumulated_dense_layer()
    source.unmerge_lora_weights()
    target, _ = _accumulated_dense_layer()
    target.load_state_dict(source.state_dict(), strict=True)
    target.unmerge_lora_weights()
    with torch.no_grad():
        torch.testing.assert_close(target(x)[0], source(x)[0], rtol=0, atol=0)


@pytest.mark.parametrize("offload_buffers", [False, True])
def test_runtime_buffer_lists_offload_without_changing_ordinary_buffer_policy(offload_buffers) -> None:
    from fastvideo.hooks.layerwise_offload import OffloadableBufferList, _offload_tensors

    module = torch.nn.Module()
    module.nested = torch.nn.Module()
    module.nested.history = OffloadableBufferList([torch.ones(1)])
    module.register_buffer("ordinary", torch.ones(1), persistent=False)
    module.register_buffer("ordinary_large", torch.ones(1 << 20, dtype=torch.uint8), persistent=False)
    with envs.FASTVIDEO_LAYERWISE_OFFLOAD_BUFFERS.override(offload_buffers):
        managed = dict(_offload_tensors(module))
        expected = {"nested.history.0", "ordinary_large"} if offload_buffers else {"nested.history.0"}
        assert set(managed) == expected
        assert not module.state_dict()
        module.nested.history.get_buffer("0").data = torch.empty(0)
        assert set(dict(_offload_tensors(module, managed))) == expected


def test_unmerged_forward_does_not_transfer_cpu_history_each_call(monkeypatch) -> None:
    layer, x = _accumulated_dense_layer()
    layer.unmerge_lora_weights()
    snapshot_ids = {id(tensor) for contribution in layer._active_loras
                    for tensor in (contribution.lora_A, contribution.lora_B)}
    tensor_to = torch.Tensor.to

    def checked_to(tensor, *args, **kwargs):
        assert id(tensor) not in snapshot_ids, "CPU replay history must be staged before forward"
        return tensor_to(tensor, *args, **kwargs)

    with monkeypatch.context() as patch, torch.no_grad():
        patch.setattr(torch.Tensor, "to", checked_to)
        for _ in range(2):
            assert torch.equal(layer(x)[0], torch.full_like(x, 68))
    layer.merge_lora_weights()
    assert not layer._unmerged_lora_A and not layer._unmerged_lora_B


@pytest.mark.parametrize("unmerged", [False, True])
@pytest.mark.parametrize("snapshot", [True, False])
def test_failed_merge_part_way_keeps_previous_weight_and_history(monkeypatch, snapshot, unmerged) -> None:
    if not snapshot:
        monkeypatch.setattr(lora_linear, "_skips_unmerge_snapshot", lambda base_layer: True)
    layer, x = _accumulated_dense_layer(adapters=3)
    assert (layer.cpu_weight is not None) == snapshot
    if unmerged:
        layer.unmerge_lora_weights()
    weight = layer.base_layer.weight.detach().clone()
    history = layer._active_loras
    staged = [list(layer._unmerged_lora_A), list(layer._unmerged_lora_B)]
    real_merge = layer._merge_lora_contribution
    merged = 0

    def fail_on_second_contribution(contribution):
        nonlocal merged
        merged += 1
        if merged == 2:
            raise RuntimeError("injected merge failure")
        real_merge(contribution)

    with monkeypatch.context() as patch:
        patch.setattr(layer, "_merge_lora_contribution", fail_on_second_contribution)
        with pytest.raises(RuntimeError, match="injected merge failure"):
            layer.merge_lora_weights()

    assert merged == 2
    assert torch.equal(layer.base_layer.weight, weight)
    assert layer.merged != unmerged
    assert layer._active_loras is history and len(history) == 3
    assert [list(layer._unmerged_lora_A), list(layer._unmerged_lora_B)] == staged
    with torch.no_grad():
        assert torch.equal(layer(x)[0], torch.full_like(x, 80))

    layer.merge_lora_weights()
    assert torch.equal(layer.base_layer.weight, torch.full_like(weight, 20))
    layer.unmerge_lora_weights()
    assert torch.equal(layer.base_layer.weight, torch.full_like(weight, 10))
    with torch.no_grad():
        assert torch.equal(layer(x)[0], torch.full_like(x, 80))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Accumulated adapter offloading requires one CUDA GPU")
def test_accumulated_adapters_follow_real_layerwise_offload(monkeypatch) -> None:
    from fastvideo.hooks.hooks import ModuleHookManager
    from fastvideo.hooks.layerwise_offload import LayerwiseOffloadHook, LayerwiseOffloadState

    device = torch.device("cuda", torch.cuda.current_device())
    monkeypatch.setattr(lora_linear, "get_local_torch_device", lambda: device)
    layer, x = _accumulated_dense_layer(device)
    # Unified memory keeps the history on the device, because a CPU copy would come from the same pool.
    history_device = "cuda" if lora_linear._unified_memory_weight(x) else "cpu"
    state = LayerwiseOffloadState(torch.cuda.Stream(), device)
    hook = LayerwiseOffloadHook(state)
    manager = ModuleHookManager.get_from_or_default(layer)
    manager.append_forward_hook(hook)
    try:
        with hook.mutate_params_scope():
            layer.unmerge_lora_weights()
        assert "_unmerged_lora_A.0" in state.cpu_named_parameters
        assert "_unmerged_lora_B.0" in state.cpu_named_parameters
        for _ in range(2):
            with torch.no_grad():
                assert torch.equal(layer(x)[0], torch.full_like(x, 68))
            assert not state.gpu_named_parameters
            assert all(parameter.numel() == 0 for parameter in layer.parameters())
            assert all(buffer.numel() == 0 for buffer in layer.buffers())
            assert all(tensor.device.type == history_device for contribution in layer._active_loras
                       for tensor in (contribution.lora_A, contribution.lora_B))
        with hook.mutate_params_scope():
            layer.merge_lora_weights()
        assert not any(name.startswith("_unmerged_lora_") for name in state.cpu_named_parameters)
        with torch.no_grad():
            assert torch.equal(layer(x)[0], torch.full_like(x, 68))
    finally:
        manager.remove_forward_hook(hook.name())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Inductor and CUDA Graph execution require one CUDA GPU")
@pytest.mark.parametrize("adapters", [1, 2, 4])
def test_accumulated_adapters_run_with_cuda_inductor(monkeypatch, adapters) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    monkeypatch.setattr(lora_linear, "get_local_torch_device", lambda: device)
    layer, x = _accumulated_dense_layer(device, adapters)
    layer.unmerge_lora_weights()
    expected = torch.full_like(x, 4 * (10 + sum([2, 5, 3, 4][:adapters])))
    with torch.no_grad(), torch._dynamo.config.patch(disable=False):
        compiled = torch.compile(layer, backend="inductor", fullgraph=True, mode="reduce-overhead")
        for _ in range(3):
            assert torch.equal(compiled(x)[0], expected)
