from contextlib import contextmanager
from collections.abc import Iterable, Iterator
from itertools import chain
from typing import Any
import torch
from torch import nn
from fastvideo.hooks.hooks import ForwardHook, ModuleHookManager
import fastvideo.envs as envs
from fastvideo.hooks.pinned_memory import PinnedTensorArena
from fastvideo.logger import init_logger

logger = init_logger(__name__)


def _tensor_placeholder(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Create a rank-preserving empty placeholder on the specified device."""
    return torch.empty((0, ) * max(1, tensor.ndim), device=device, dtype=tensor.dtype)


# Buffers at least this large also stream (e.g. packed NVFP4 weights registered as buffers);
# small ones (scales, caches) stay resident. Opt in with FASTVIDEO_LAYERWISE_OFFLOAD_BUFFERS=1.
_BUFFER_OFFLOAD_MIN_BYTES = 1 << 20


class OffloadableBufferList(nn.Module):
    """Transient tensors that move with a module and always participate in offloading.

    Unlike parameters, these derived runtime tensors are excluded from checkpoints.
    """

    def __init__(self, tensors: Iterable[torch.Tensor] = ()) -> None:
        super().__init__()
        for index, tensor in enumerate(tensors):
            self.register_buffer(str(index), tensor, persistent=False)

    def __iter__(self) -> Iterator[torch.Tensor]:
        for tensor in self._buffers.values():
            if tensor is not None:
                yield tensor

    def __len__(self) -> int:
        return len(self._buffers)


def _offload_tensors(module: nn.Module, names: dict[str, torch.Tensor] | None = None):
    """Parameters, runtime buffer lists, placement markers and optionally large buffers.

    ``names`` restricts the walk to the tensors chosen at init: an offloaded buffer is a
    zero-element placeholder afterwards and would fail the size test.
    """
    if names is not None:
        for name, tensor in chain(module.named_parameters(), module.named_buffers()):
            if name in names:
                yield name, tensor
        return
    yield from module.named_parameters()
    runtime_buffers = {
        f"{prefix}.{name}" if prefix else name
        for prefix, child in module.named_modules() if isinstance(child, OffloadableBufferList)
        for name, _ in child.named_buffers(recurse=False)
    }
    offload_buffers = envs.FASTVIDEO_LAYERWISE_OFFLOAD_BUFFERS.get()
    for name, buf in module.named_buffers():
        # Empty placement markers follow weights, even when other buffers stay resident.
        is_weight_device = name.rsplit(".", 1)[-1] == "weight_device" and buf.numel() == 0
        if (name in runtime_buffers or is_weight_device
                or (offload_buffers and buf.numel() * buf.element_size() >= _BUFFER_OFFLOAD_MIN_BYTES)):
            yield name, buf


class LayerwiseOffloadState:

    def __init__(
        self,
        async_copy_stream: torch.cuda.Stream,
        device: torch.device,
        next_state: "LayerwiseOffloadState | None" = None,
    ) -> None:
        self.async_copy_stream = async_copy_stream
        self.next_state = next_state
        self.gpu_named_parameters: dict[str, torch.Tensor] = {}
        self.cpu_named_parameters: dict[str, torch.Tensor] = {}
        self.module_ref: nn.Module = None  # type: ignore
        self.device: torch.device = device
        self.cpu_arena: PinnedTensorArena | None = None

    def _will_offload(self, name: str) -> bool:
        return True

    def _managed_tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        for name, param in _offload_tensors(self.module_ref, self.cpu_named_parameters):
            if self._will_offload(name):
                yield name, param

    @torch.compiler.disable
    def on_init(self, module: nn.Module):
        self.module_ref = module
        self.clear_cpu_storage()
        self.cpu_arena = PinnedTensorArena(
            (name, param) for name, param in _offload_tensors(module) if self._will_offload(name))
        for name, param in _offload_tensors(self.module_ref):
            if self._will_offload(name):
                host = self.cpu_arena.empty_like(name, param)
                host.copy_(param.data.detach())
                self.cpu_named_parameters[name] = host
                param.data = _tensor_placeholder(param.data, self.device)

    def clear_cpu_storage(self) -> None:
        self.cpu_named_parameters.clear()
        if self.cpu_arena is not None:
            self.cpu_arena.close()
            self.cpu_arena = None

    @torch.compiler.disable
    def wait_and_replace_params(self):
        torch.cuda.current_stream().wait_stream(self.async_copy_stream)
        # now gpu_named_parameters are ready
        for name, param in self._managed_tensors():
            if name not in self.gpu_named_parameters:
                # first load with blocking load
                self.gpu_named_parameters[name] = self.cpu_named_parameters[name].to(self.device)
            param.data = self.gpu_named_parameters[name]

    @torch.compiler.disable
    def prefetch_params(self):
        compute_stream = torch.cuda.current_stream()
        with torch.cuda.stream(self.async_copy_stream):
            for name, _ in self._managed_tensors():
                assert name not in self.gpu_named_parameters
                gpu_param = self.cpu_named_parameters[name].to(self.device, non_blocking=True)
                gpu_param.record_stream(compute_stream)  # ensure tensor will not be freed until forward is completed
                self.gpu_named_parameters[name] = gpu_param

    @torch.compiler.disable
    def release_gpu_params(self):
        for name, param in self._managed_tensors():
            param.data = _tensor_placeholder(param.data, self.device)
            del self.gpu_named_parameters[name]
        assert not self.gpu_named_parameters


class LayerwiseOffloadHook(ForwardHook):
    """A hook that enables layerwise CPU offloading during forward pass."""

    def __init__(self, state: LayerwiseOffloadState) -> None:
        self.state = state

    def on_attach(self, module: nn.Module):
        self.state.on_init(module)

    def on_detach(self, module: nn.Module):
        self.state.async_copy_stream.synchronize()
        named_parameters = dict(_offload_tensors(module, self.state.cpu_named_parameters))
        for name, cpu_tensor in self.state.cpu_named_parameters.items():
            if name in named_parameters:
                gpu_tensor = self.state.gpu_named_parameters.get(name)
                named_parameters[name].data = gpu_tensor if gpu_tensor is not None else cpu_tensor.to(self.state.device)
            else:
                logger.warning("Parameter %s not found in module during detachment.", name)
        self.state.gpu_named_parameters.clear()
        self.state.clear_cpu_storage()
        self.state.next_state = None

    @classmethod
    def name(cls) -> str:
        return "LayerwiseOffloadHook"

    # These entry points only move parameters on the host side and must run eager. Without an explicit boundary,
    # torch.compile traces into the hook and bails at the disabled LayerwiseOffloadState methods: a graph break per
    # layer every step, which fragments the per-layer compiled region and blocks CUDA-graph capture.
    @torch.compiler.disable
    def pre_forward(self, module: nn.Module, *args, **kwargs):
        self.state.wait_and_replace_params()
        if self.state.next_state is not None:
            self.state.next_state.prefetch_params()
        return args, kwargs

    @torch.compiler.disable
    def post_forward(self, module: torch.nn.Module, output: Any):
        self.state.release_gpu_params()
        return output

    @contextmanager
    def mutate_params_scope(self):
        try:
            # load params to GPU and keep them there
            self.state.wait_and_replace_params()
            yield
        finally:
            # instead of releasing, we should overwrite the original params since they have been modified
            self.state.gpu_named_parameters.clear()
            self.state.on_init(self.state.module_ref)


def enable_layerwise_offload(model: nn.Module,
                             is_replace: bool = False,
                             *,
                             resident_blocks: int | None = None,
                             cyclic: bool = True):
    if not torch.cuda.is_available():
        logger.warning("CUDA is not available. Layerwise offloading is disabled.")
        return
    device = torch.device("cuda", torch.cuda.current_device())
    state_list: list[LayerwiseOffloadState] = []
    async_stream = torch.cuda.Stream()
    # The first N entries skip offloading and stay wherever the model is placed (normally the
    # GPU), so a GPU with spare memory streams only the remainder over PCIe.
    if resident_blocks is None:
        try:
            resident_blocks = envs.FASTVIDEO_LAYERWISE_RESIDENT_BLOCKS.get()
        except ValueError as error:
            logger.warning("Ignoring malformed FASTVIDEO_LAYERWISE_RESIDENT_BLOCKS: %s", error)
            resident_blocks = 0
    resident = max(0, resident_blocks)
    for name, submodule in model.named_children():
        if not isinstance(submodule, nn.ModuleList):
            continue
        for idx, module_entry in enumerate(submodule):
            if idx < resident:
                continue
            state = LayerwiseOffloadState(async_copy_stream=async_stream, device=device)
            state_list.append(state)
            hook_mgr = ModuleHookManager.get_from_or_default(module_entry)
            hook = LayerwiseOffloadHook(state)
            if not is_replace:
                hook_mgr.append_forward_hook(hook)
            elif hook_mgr.get_forward_hook(hook.name()) is None:
                raise AssertionError(f"Expect hook exists in {name} for replacement.")
            else:
                hook_mgr.replace_forward_hook(hook.name(), hook)
        break
    if not state_list:
        if resident > 0:
            logger.info("FASTVIDEO_LAYERWISE_RESIDENT_BLOCKS=%d keeps every block resident; nothing to offload",
                        resident)
            return
        raise ValueError("No nn.ModuleList found in the model for layerwise offloading.")

    # Repeated DiT steps prefetch the first block after the last. A once-per-request
    # encoder can skip that unused copy and release every layer after its forward.
    for state, next_state in zip(state_list, [*state_list[1:], state_list[0] if cyclic else None], strict=True):
        state.next_state = next_state
