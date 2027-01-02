# SPDX-License-Identifier: Apache-2.0
"""torchrun worker for ``test_magi2_sp_parity.py``.

Loads the full (single-rank) state dict and packed inputs written by the
test, builds the tiny preview DiT under sequence/expert parallelism, slices
the expert tensors with their ``weight_loader`` exactly as the production
loader does, and writes rank 0's output.
"""

from __future__ import annotations

import os
import sys

import torch


def load_full_state_dict(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    params = dict(model.named_parameters())
    params.update(dict(model.named_buffers()))
    for name, tensor in state.items():
        param = params[name]
        loader = getattr(param, "weight_loader", None)
        if callable(loader) and tuple(param.shape) != tuple(tensor.shape):
            loader(param, tensor.to(param.device, param.dtype))
        else:
            param.data.copy_(tensor)


def main(in_path: str, out_path: str) -> None:
    from fastvideo.distributed.parallel_state import maybe_init_distributed_environment_and_model_parallel
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    maybe_init_distributed_environment_and_model_parallel(1, world)
    torch.use_deterministic_algorithms(True, warn_only=True)

    from fastvideo.models.dits.magi2 import Magi2PreviewTransformer
    from tests.local_tests.magi2._common import tiny_fastvideo_config

    data = torch.load(in_path)
    model = Magi2PreviewTransformer(tiny_fastvideo_config()).cuda().eval()
    load_full_state_dict(model, {k: v.cuda() for k, v in data["state"].items()})
    model.set_moe_backend(data["moe_backend"], deterministic=True)
    inputs = {k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in data["inputs"].items()}
    with torch.no_grad():
        out = model(inputs.pop("x"), **inputs)
    if int(os.environ["RANK"]) == 0:
        torch.save(out.cpu(), out_path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
