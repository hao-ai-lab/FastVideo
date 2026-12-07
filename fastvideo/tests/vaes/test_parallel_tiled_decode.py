# SPDX-License-Identifier: Apache-2.0
"""CPU tests for ``ParallelTiledVAE.parallel_tiled_decode``.

Each simulated sequence-parallel rank runs in its own thread, and the three
``torch.distributed`` collectives the decode uses are replaced by a
barrier-synchronized in-process exchange. The real tile assignment, gather and
merge code runs unchanged and is compared bit-exactly with the serial
``tiled_decode``.
"""

import threading
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from fastvideo.models.vaes import common
from fastvideo.models.vaes.common import ParallelTiledVAE


class _ToyCausalVAE(ParallelTiledVAE):
    """Shape-faithful stand-in for a causal video VAE decoder.

    Latent ``T`` frames decode to ``4 * (T - 1) + 1`` pixel frames and each
    latent pixel becomes an 8x8 block, like HunyuanVideo's VAE.
    """

    def __init__(self) -> None:
        super().__init__(
            SimpleNamespace(
                tile_sample_min_height=32,
                tile_sample_min_width=32,
                tile_sample_min_num_frames=16,
                tile_sample_stride_height=24,
                tile_sample_stride_width=24,
                tile_sample_stride_num_frames=12,
                blend_num_frames=4,
                use_tiling=True,
                use_temporal_tiling=True,
                use_parallel_tiling=True,
                temporal_compression_ratio=4,
                spatial_compression_ratio=8,
                scaling_factor=1.0,
            ))

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _decode(self, z: torch.Tensor) -> torch.Tensor:
        first = F.interpolate(z[:, :, :1], scale_factor=(1, 8, 8))
        if z.shape[2] == 1:
            return first
        rest = F.interpolate(z[:, :, 1:], scale_factor=(4, 8, 8))
        return torch.cat([first, rest], dim=2)


class _ThreadedCollectives:
    """In-process stand-in for the collectives ``parallel_tiled_decode`` calls."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self.local = threading.local()
        self._barrier = threading.Barrier(world_size, timeout=30)
        self._slots: list = [None] * world_size

    def _exchange(self, value):
        rank = self.local.rank
        self._slots[rank] = value
        self._barrier.wait()
        values = list(self._slots)
        self._barrier.wait()
        return values

    def all_gather(self, outputs, tensor, group=None) -> None:
        for out, value in zip(outputs, self._exchange(tensor.clone()), strict=True):
            out.copy_(value)

    def all_gather_into_tensor(self, output, tensor, group=None) -> None:
        values = self._exchange(tensor.clone())
        output.copy_(torch.stack(values).reshape(output.shape))

    def all_gather_object(self, outputs, obj, group=None) -> None:
        outputs[:] = self._exchange(obj)


def _run_parallel_decode(monkeypatch, z: torch.Tensor, world_size: int) -> list:
    fake = _ThreadedCollectives(world_size)
    monkeypatch.setattr(common, "get_sp_world_size", lambda: world_size)
    monkeypatch.setattr(common, "get_sp_parallel_rank", lambda: fake.local.rank)
    monkeypatch.setattr(common.dist, "all_gather", fake.all_gather)
    monkeypatch.setattr(common.dist, "all_gather_into_tensor", fake.all_gather_into_tensor)
    monkeypatch.setattr(common.dist, "all_gather_object", fake.all_gather_object)

    results: list = [None] * world_size

    def worker(rank: int) -> None:
        fake.local.rank = rank
        try:
            results[rank] = _ToyCausalVAE().parallel_tiled_decode(z.clone())
        except BaseException as exc:  # noqa: BLE001 - surfaced per rank below
            results[rank] = exc
            fake._barrier.abort()

    threads = [threading.Thread(target=worker, args=(rank, )) for rank in range(world_size)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    return results


@pytest.mark.parametrize(
    ("latent_shape", "world_size"),
    [
        # 3x3 spatial tiles, one temporal tile: 9 tiles over 4 ranks is
        # assigned 3/3/3/0, so the last rank has nothing to decode.
        ((1, 4, 1, 9, 9), 4),
        # 4x7 spatial tiles (the HunyuanVideo 720x1280 single-frame layout):
        # 28 tiles over 8 ranks is assigned 4 x 7 ranks and 0 to the last.
        ((1, 4, 1, 12, 20), 8),
        # Fewer tiles than ranks.
        ((1, 4, 1, 3, 3), 4),
        # Every rank gets work; guards the ordinary path.
        ((1, 4, 6, 9, 9), 4),
    ],
)
def test_parallel_tiled_decode_matches_serial_when_a_rank_has_no_tiles(monkeypatch, latent_shape, world_size):
    torch.manual_seed(0)
    z = torch.randn(*latent_shape)
    expected = _ToyCausalVAE().tiled_decode(z.clone())

    results = _run_parallel_decode(monkeypatch, z, world_size)

    failures = {rank: result for rank, result in enumerate(results) if not isinstance(result, torch.Tensor)}
    assert not failures, f"ranks failed: {failures!r}"
    for result in results:
        torch.testing.assert_close(result, expected.to(result.dtype), rtol=0, atol=0)
