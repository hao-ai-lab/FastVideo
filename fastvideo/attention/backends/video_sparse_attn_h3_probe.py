# SPDX-License-Identifier: Apache-2.0
import os

import torch

import fastvideo.envs as envs

_FRACS = (0.05, 0.10, 0.125, 0.25, 0.50, 0.75)
_SAMPLE_ROWS = 128


def probe_enabled() -> str | None:
    return envs.FASTVIDEO_H3_VSA_PROBE.get() or None


@torch.no_grad()
def record_probe(
    out_dir: str,
    layer: int,
    query: torch.Tensor,
    key: torch.Tensor,
    scores: torch.Tensor,
    attn_metadata,
) -> None:
    # scores: [B, H, n_tiles, n_tiles] scaled pooled logits; query/key: tiled BSHD.
    step = int(attn_metadata.current_timestep)
    num_prefix = attn_metadata.num_prefix_tiles
    num_video = attn_metadata.num_video_tiles

    pooled_probs = torch.softmax(scores.float(), dim=-1)
    vid_rows = pooled_probs[:, :, num_prefix:, :]
    prefix_mass = vid_rows[..., :num_prefix].sum(dim=-1).mean(dim=(0, 2))

    vid_self = vid_rows[..., num_prefix:]
    vid_self = vid_self / vid_self.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    cdf = vid_self.sort(dim=-1, descending=True).values.cumsum(dim=-1)
    topks = [max(1, min(int(round(frac * num_video)), num_video)) for frac in _FRACS]
    recall_mean = torch.stack([cdf[..., k - 1] for k in topks]).mean(dim=(1, 3))

    from fastvideo.attention.backends.video_sparse_attn_h3 import token_tile_and_valid

    tok_tile, tok_valid = token_tile_and_valid(attn_metadata.variable_block_sizes, attn_metadata.tile_elems)
    valid_vid = torch.nonzero((tok_tile >= num_prefix) & tok_valid, as_tuple=False).flatten()
    rng = torch.Generator(device="cpu").manual_seed(step * 1000 + layer)
    chosen = valid_vid[torch.randint(0, valid_vid.numel(), (_SAMPLE_ROWS,), generator=rng).to(query.device)]

    inv_sqrt_d = query.shape[-1] ** -0.5
    logits = torch.einsum("brhd,bshd->bhrs", query[:, chosen].float(), key.float()) * inv_sqrt_d
    logits = logits.masked_fill(~tok_valid.view(1, 1, 1, -1), float("-inf"))
    exact_probs = torch.softmax(logits, dim=-1)

    total_tiles = attn_metadata.variable_block_sizes.numel()
    per_tile = torch.zeros((*exact_probs.shape[:3], total_tiles), device=query.device, dtype=exact_probs.dtype)
    per_tile.index_add_(3, tok_tile, exact_probs)
    vid_tile_mass = per_tile[..., num_prefix:]
    vid_tile_mass = vid_tile_mass / vid_tile_mass.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    pooled_order = scores[:, :, num_prefix:, num_prefix:].argsort(dim=-1, descending=True)
    row_tile_idx = (tok_tile[chosen] - num_prefix).view(1, 1, -1, 1)
    row_order = pooled_order.gather(2, row_tile_idx.expand(pooled_order.shape[0], pooled_order.shape[1], -1, pooled_order.shape[-1]))
    ceiling_cdf = vid_tile_mass.sort(dim=-1, descending=True).values.cumsum(dim=-1)

    true_recall: dict[float, float] = {}
    perfect_recall: dict[float, float] = {}
    for frac, k in zip(_FRACS, topks, strict=True):
        true_recall[frac] = vid_tile_mass.gather(-1, row_order[..., :k]).sum(dim=-1).mean().item()
        perfect_recall[frac] = ceiling_cdf[..., k - 1].mean().item()

    os.makedirs(out_dir, exist_ok=True)
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    out_path = os.path.join(out_dir, f"probe_step{step:03d}_layer{layer:03d}_r{rank}.pt")
    torch.save(
        {
            "step": step,
            "layer": layer,
            "P": num_prefix,
            "V": num_video,
            "fracs": _FRACS,
            "prefix_mass": prefix_mass.cpu(),
            "recall_mean": recall_mean.cpu(),
            "true_recall": true_recall,
            "perfect_recall": perfect_recall,
        },
        out_path,
    )
