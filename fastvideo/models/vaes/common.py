# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from math import prod
from typing import Optional, cast

import numpy as np
import torch
import torch.distributed as dist
from diffusers.utils.torch_utils import randn_tensor

from fastvideo.configs.models import VAEConfig
from fastvideo.distributed import get_sp_parallel_rank, get_sp_world_size


class ParallelTiledVAE(ABC):
    tile_sample_min_height: int
    tile_sample_min_width: int
    tile_sample_min_num_frames: int
    tile_sample_stride_height: int
    tile_sample_stride_width: int
    tile_sample_stride_num_frames: int
    blend_num_frames: int
    use_tiling: bool
    use_temporal_tiling: bool
    use_parallel_tiling: bool

    def __init__(self, config: VAEConfig, **kwargs) -> None:
        self.config = config
        for name in ParallelTiledVAE.__annotations__:
            setattr(self, name, getattr(config, name))

    def to(self, device) -> 'ParallelTiledVAE':
        return self

    @property
    def temporal_compression_ratio(self) -> int:
        return cast(int, self.config.temporal_compression_ratio)

    @property
    def spatial_compression_ratio(self) -> int:
        return cast(int, self.config.spatial_compression_ratio)

    @property
    def scaling_factor(self) -> float | torch.Tensor:
        return cast(float | torch.Tensor, self.config.scaling_factor)

    @abstractmethod
    def _encode(self, *args, **kwargs) -> torch.Tensor:
        pass

    @abstractmethod
    def _decode(self, *args, **kwargs) -> torch.Tensor:
        pass

    def _latent_tile_sizes(self) -> tuple[int, int, int, int, int, int]:
        """Minimum (height, width, frames) and stride (height, width, frames) of a tile, in latent units."""
        spatial, temporal = self.spatial_compression_ratio, self.temporal_compression_ratio
        return (self.tile_sample_min_height // spatial, self.tile_sample_min_width // spatial,
                self.tile_sample_min_num_frames // temporal, self.tile_sample_stride_height // spatial,
                self.tile_sample_stride_width // spatial, self.tile_sample_stride_num_frames // temporal)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        _, _, num_frames, height, width = x.shape
        latent_num_frames = (num_frames - 1) // self.temporal_compression_ratio + 1

        if self.use_tiling and self.use_temporal_tiling and num_frames > self.tile_sample_min_num_frames:
            latents = self.tiled_encode(x)
        elif self.use_tiling and (width > self.tile_sample_min_width or height > self.tile_sample_min_height):
            latents = self.spatial_tiled_encode(x)
        else:
            latents = self._encode(x)
        return DiagonalGaussianDistribution(latents[:, :, :latent_num_frames])

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        _, _, num_frames, height, width = z.shape
        min_height, min_width, min_num_frames, *_ = self._latent_tile_sizes()
        num_sample_frames = (num_frames - 1) * self.temporal_compression_ratio + 1

        if self.use_tiling and self.use_parallel_tiling and get_sp_world_size() > 1:
            dec = self.parallel_tiled_decode(z)
        elif self.use_tiling and self.use_temporal_tiling and num_frames > min_num_frames:
            dec = self.tiled_decode(z)
        elif self.use_tiling and (width > min_width or height > min_height):
            dec = self.spatial_tiled_decode(z)
        else:
            dec = self._decode(z)
        return dec[:, :, :num_sample_frames]

    @staticmethod
    def _blend(a: torch.Tensor, b: torch.Tensor, blend_extent: int, dim: int) -> torch.Tensor:
        """Cross-fade the tail of `a` into the head of `b`, writing into `b`."""
        blend_extent = min(a.shape[dim], b.shape[dim], blend_extent)
        # The weights stay Python floats: a weight tensor in the (often bf16) tile dtype would round them.
        for i in range(blend_extent):
            weight = i / blend_extent
            b.select(dim, i).copy_(a.select(dim, i - blend_extent) * (1 - weight) + b.select(dim, i) * weight)
        return b

    def blend_v(self, a: torch.Tensor, b: torch.Tensor, blend_extent: int) -> torch.Tensor:
        return self._blend(a, b, blend_extent, -2)

    def blend_h(self, a: torch.Tensor, b: torch.Tensor, blend_extent: int) -> torch.Tensor:
        return self._blend(a, b, blend_extent, -1)

    def blend_t(self, a: torch.Tensor, b: torch.Tensor, blend_extent: int) -> torch.Tensor:
        return self._blend(a, b, blend_extent, -3)

    def _parallel_data_generator(self, gathered_results, gathered_dim_metadata) -> Iterator[tuple[torch.Tensor, int]]:
        global_idx = 0
        for i, per_rank_metadata in enumerate(gathered_dim_metadata):
            _start_shape = 0
            for shape in per_rank_metadata:
                mul_shape = prod(shape)
                yield (gathered_results[i, _start_shape:_start_shape + mul_shape].reshape(shape), global_idx)
                _start_shape += mul_shape
                global_idx += 1

    def parallel_tiled_decode(self, z: torch.FloatTensor) -> torch.FloatTensor:
        """
        Parallel version of tiled_decode that distributes both temporal and spatial computation across GPUs
        """
        world_size, rank = get_sp_world_size(), get_sp_parallel_rank()
        B, C, T, H, W = z.shape

        (tile_latent_min_height, tile_latent_min_width, tile_latent_min_num_frames, tile_latent_stride_height,
         tile_latent_stride_width, tile_latent_stride_num_frames) = self._latent_tile_sizes()
        blend_height = self.tile_sample_min_height - self.tile_sample_stride_height
        blend_width = self.tile_sample_min_width - self.tile_sample_stride_width

        num_t_tiles = (T + tile_latent_stride_num_frames - 1) // tile_latent_stride_num_frames
        num_h_tiles = (H + tile_latent_stride_height - 1) // tile_latent_stride_height
        num_w_tiles = (W + tile_latent_stride_width - 1) // tile_latent_stride_width
        total_spatial_tiles = num_h_tiles * num_w_tiles
        total_tiles = num_t_tiles * total_spatial_tiles

        tiles_per_rank = (total_tiles + world_size - 1) // world_size
        start_tile_idx = rank * tiles_per_rank
        end_tile_idx = min((rank + 1) * tiles_per_rank, total_tiles)

        local_results = []
        local_dim_metadata = []
        for global_idx in range(start_tile_idx, end_tile_idx):
            t_idx, spatial_idx = divmod(global_idx, total_spatial_tiles)
            h_idx, w_idx = divmod(spatial_idx, num_w_tiles)
            t_start = t_idx * tile_latent_stride_num_frames
            h_start = h_idx * tile_latent_stride_height
            w_start = w_idx * tile_latent_stride_width

            tile = self._decode(z[:, :, t_start:t_start + tile_latent_min_num_frames + 1,
                                  h_start:h_start + tile_latent_min_height, w_start:w_start + tile_latent_min_width])
            if t_start > 0:
                tile = tile[:, :, 1:, :, :]
            local_dim_metadata.append(tile.shape)
            local_results.append(tile.reshape(-1))

        if local_results:
            results = torch.cat(local_results, dim=0).contiguous()
        else:
            # The ceil split hands out tiles_per_rank tiles per rank, so the
            # trailing ranks can run out (for example 28 tiles on 8 ranks is
            # 4,4,4,4,4,4,4,0, and fewer tiles than ranks leaves several
            # empty). Such a rank must still join every collective below with
            # an empty contribution, otherwise the ranks that do have tiles
            # block in all_gather until the process group times out.
            results = torch.empty(0, device=z.device, dtype=z.dtype)
        del local_results
        # first gather size to pad the results
        local_size = torch.tensor([results.size(0)], device=results.device, dtype=torch.int64)
        all_sizes = [torch.zeros(1, device=results.device, dtype=torch.int64) for _ in range(world_size)]
        dist.all_gather(all_sizes, local_size)
        max_size = max(size.item() for size in all_sizes)
        # Default dtype rather than the tile dtype, so every rank (with or without tiles) gathers the same dtype.
        padded_results = torch.zeros(max_size, device=results.device)
        padded_results[:results.size(0)] = results
        del results

        gathered_dim_metadata = [None] * world_size
        gathered_results = torch.zeros(world_size, max_size, device=padded_results.device)
        # TODO (PY): use fastvideo distributed methods
        dist.all_gather_into_tensor(gathered_results, padded_results)
        dist.all_gather_object(gathered_dim_metadata, local_dim_metadata)

        data: list = [[[[] for _ in range(num_w_tiles)] for _ in range(num_h_tiles)] for _ in range(num_t_tiles)]
        for current_data, global_idx in self._parallel_data_generator(gathered_results, gathered_dim_metadata):
            t_idx, spatial_idx = divmod(global_idx, total_spatial_tiles)
            h_idx, w_idx = divmod(spatial_idx, num_w_tiles)
            data[t_idx][h_idx][w_idx] = current_data
        slices = [
            self._merge_spatial_tiles(tiles, blend_height, blend_width, self.tile_sample_stride_height,
                                      self.tile_sample_stride_width) for tiles in data
        ]
        return self._merge_temporal_tiles(slices, self.blend_num_frames, self.tile_sample_stride_num_frames)

    def _merge_spatial_tiles(self, tiles, blend_height, blend_width, stride_height, stride_width) -> torch.Tensor:
        """Helper function to merge spatial tiles with blending"""
        result_rows = []
        for i, row in enumerate(tiles):
            result_row = []
            for j, tile in enumerate(row):
                if i > 0:
                    tile = self.blend_v(tiles[i - 1][j], tile, blend_height)
                if j > 0:
                    tile = self.blend_h(row[j - 1], tile, blend_width)
                result_row.append(tile[:, :, :, :stride_height, :stride_width])
            result_rows.append(torch.cat(result_row, dim=-1))
        return torch.cat(result_rows, dim=-2)

    def _merge_temporal_tiles(self, tiles, blend_num_frames, stride_num_frames) -> torch.Tensor:
        """Helper function to merge temporal tiles with blending; the first tile keeps its extra causal frame"""
        result = [tiles[0][:, :, :stride_num_frames + 1, :, :]]
        for previous, tile in zip(tiles[:-1], tiles[1:], strict=True):
            result.append(self.blend_t(previous, tile, blend_num_frames)[:, :, :stride_num_frames, :, :])
        return torch.cat(result, dim=2)

    # In the tiled passes below the tiles overlap to avoid seams between them.

    def spatial_tiled_encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a batch of videos using a spatially tiled encoder."""
        _, _, _, height, width = x.shape
        min_height, min_width, _, stride_height, stride_width, _ = self._latent_tile_sizes()
        rows = [[
            self._encode(x[:, :, :, i:i + self.tile_sample_min_height, j:j + self.tile_sample_min_width])
            for j in range(0, width, self.tile_sample_stride_width)
        ] for i in range(0, height, self.tile_sample_stride_height)]
        return self._merge_spatial_tiles(rows, min_height - stride_height, min_width - stride_width, stride_height,
                                         stride_width)

    def spatial_tiled_decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode a batch of latent videos using a spatially tiled decoder."""
        _, _, _, height, width = z.shape
        min_height, min_width, _, stride_height, stride_width, _ = self._latent_tile_sizes()
        rows = [[
            self._decode(z[:, :, :, i:i + min_height, j:j + min_width]) for j in range(0, width, stride_width)
        ] for i in range(0, height, stride_height)]
        return self._merge_spatial_tiles(rows, self.tile_sample_min_height - self.tile_sample_stride_height,
                                         self.tile_sample_min_width - self.tile_sample_stride_width,
                                         self.tile_sample_stride_height, self.tile_sample_stride_width)

    @staticmethod
    def _temporal_tiles(x: torch.Tensor, min_num_frames: int, stride_num_frames: int,
                        fn: Callable[[torch.Tensor], torch.Tensor]) -> list[torch.Tensor]:
        tiles = []
        for i in range(0, x.shape[2], stride_num_frames):
            tile = fn(x[:, :, i:i + min_num_frames + 1, :, :])
            tiles.append(tile[:, :, 1:, :, :] if i > 0 else tile)
        return tiles

    def tiled_encode(self, x: torch.Tensor) -> torch.Tensor:
        _, _, _, height, width = x.shape
        spatial = self.use_tiling and (height > self.tile_sample_min_height or width > self.tile_sample_min_width)
        tiles = self._temporal_tiles(x, self.tile_sample_min_num_frames, self.tile_sample_stride_num_frames,
                                     self.spatial_tiled_encode if spatial else self._encode)
        return self._merge_temporal_tiles(tiles, max(1, self.blend_num_frames // self.temporal_compression_ratio),
                                          self.tile_sample_stride_num_frames // self.temporal_compression_ratio)

    def tiled_decode(self, z: torch.Tensor) -> torch.Tensor:
        _, _, _, height, width = z.shape
        min_height, min_width, min_num_frames, _, _, stride_num_frames = self._latent_tile_sizes()
        spatial = self.use_tiling and (width > min_width or height > min_height)
        tiles = self._temporal_tiles(z, min_num_frames, stride_num_frames,
                                     self.spatial_tiled_decode if spatial else self._decode)
        return self._merge_temporal_tiles(tiles, self.blend_num_frames, self.tile_sample_stride_num_frames)

    def enable_tiling(
        self,
        tile_sample_min_height: int | None = None,
        tile_sample_min_width: int | None = None,
        tile_sample_min_num_frames: int | None = None,
        tile_sample_stride_height: int | None = None,
        tile_sample_stride_width: int | None = None,
        tile_sample_stride_num_frames: int | None = None,
        blend_num_frames: int | None = None,
        use_tiling: bool | None = None,
        use_temporal_tiling: bool | None = None,
        use_parallel_tiling: bool | None = None,
    ) -> None:
        """
        Enable tiled VAE encoding and decoding, which processes the input in several overlapping tiles to save memory.

        The `tile_sample_min_*` values are the tile sizes, and a sample larger than them is split. The
        `tile_sample_stride_*` values are the distances between two consecutive tiles; a stride below the tile size
        makes the tiles overlap, which avoids tiling artifacts. `blend_num_frames` defaults to that temporal overlap.
        Arguments left as None keep their current value.
        """
        self.use_tiling = True
        self.tile_sample_min_height = tile_sample_min_height or self.tile_sample_min_height
        self.tile_sample_min_width = tile_sample_min_width or self.tile_sample_min_width
        self.tile_sample_min_num_frames = tile_sample_min_num_frames or self.tile_sample_min_num_frames
        self.tile_sample_stride_height = tile_sample_stride_height or self.tile_sample_stride_height
        self.tile_sample_stride_width = tile_sample_stride_width or self.tile_sample_stride_width
        self.tile_sample_stride_num_frames = tile_sample_stride_num_frames or self.tile_sample_stride_num_frames
        if blend_num_frames is None:
            blend_num_frames = self.tile_sample_min_num_frames - self.tile_sample_stride_num_frames
        self.blend_num_frames = blend_num_frames
        self.use_tiling = use_tiling or self.use_tiling
        self.use_temporal_tiling = use_temporal_tiling or self.use_temporal_tiling
        self.use_parallel_tiling = use_parallel_tiling or self.use_parallel_tiling

    def disable_tiling(self) -> None:
        """Go back to encoding and decoding in one step."""
        self.use_tiling = False


# adapted from https://github.com/huggingface/diffusers/blob/e7ffeae0a191f710881d1fbde00cd6ff025e81f2/src/diffusers/models/autoencoders/vae.py#L691
class DiagonalGaussianDistribution:

    def __init__(self, parameters: torch.Tensor, deterministic: bool = False):
        self.parameters = parameters
        self.mean, logvar = torch.chunk(parameters, 2, dim=1)
        self.logvar = torch.clamp(logvar, -30.0, 20.0)
        self.deterministic = deterministic
        if deterministic:
            self.var = self.std = torch.zeros_like(self.mean)
        else:
            self.std = torch.exp(0.5 * self.logvar)
            self.var = torch.exp(self.logvar)

    def sample(self, generator: torch.Generator | None = None) -> torch.Tensor:
        # make sure sample is on the same device as the parameters and has same dtype
        sample = randn_tensor(
            self.mean.shape,
            generator=generator,
            device=self.parameters.device,
            dtype=self.parameters.dtype,
        )
        return self.mean + self.std * sample

    def kl(self, other: Optional["DiagonalGaussianDistribution"] = None) -> torch.Tensor:
        if self.deterministic:
            return torch.Tensor([0.0])
        if other is None:
            terms = torch.pow(self.mean, 2) + self.var - 1.0 - self.logvar
        else:
            terms = (torch.pow(self.mean - other.mean, 2) / other.var + self.var / other.var - 1.0 - self.logvar +
                     other.logvar)
        return 0.5 * torch.sum(terms, dim=[1, 2, 3])

    def nll(self, sample: torch.Tensor, dims: tuple[int, ...] = (1, 2, 3)) -> torch.Tensor:
        if self.deterministic:
            return torch.Tensor([0.0])
        logtwopi = np.log(2.0 * np.pi)
        return 0.5 * torch.sum(
            logtwopi + self.logvar + torch.pow(sample - self.mean, 2) / self.var,
            dim=dims,
        )

    def mode(self) -> torch.Tensor:
        return self.mean
