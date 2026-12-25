# SPDX-License-Identifier: Apache-2.0
"""LTX2 text encoding stage: under SP only rank 0 runs Gemma, then broadcasts the embeddings."""

from collections.abc import Iterable

import torch

from fastvideo.distributed.parallel_state import get_sp_group
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.text_encoding import TextEncodingStage

logger = init_logger(__name__)


def _pack(d: dict[str, torch.Tensor], prefix: str, tensors: Iterable[torch.Tensor]) -> None:
    for i, tensor in enumerate(tensors):
        d[f"{prefix}_{i}"] = tensor


def _unpack(d: dict[str, torch.Tensor], prefix: str, count: int) -> list[torch.Tensor]:
    return [d[f"{prefix}_{i}"] for i in range(count)]


def _flag(d: dict[str, torch.Tensor], key: str) -> bool:
    return int(d[key].item()) == 1


class LTX2TextEncodingStage(TextEncodingStage):
    """
    LTX2 text encoding stage with sequence parallelism support.

    When SP is enabled (sp_world_size > 1), only rank 0 runs the text encoder
    and broadcasts embeddings to other ranks. This avoids I/O contention from
    all ranks loading the Gemma model simultaneously, which can cause text
    encoding to take 100+ seconds instead of ~5 seconds.
    """

    @torch.no_grad()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        sp_group = get_sp_group()
        sp_rank = sp_group.rank_in_group
        if sp_group.world_size <= 1:
            return super().forward(batch, fastvideo_args)

        if sp_rank == 0:
            logger.info("[LTX2TextEncodingStage] SP rank 0: running text encoding")
            result_batch = super().forward(batch, fastvideo_args)
            broadcast_dict = self._build_broadcast_dict(result_batch)
            logger.info("[LTX2TextEncodingStage] SP rank 0: broadcasting %d tensors", len(broadcast_dict))
            sp_group.broadcast_tensor_dict(broadcast_dict, src=0)
            return result_batch

        logger.info("[LTX2TextEncodingStage] SP rank %d: receiving broadcast", sp_rank)
        self._unpack_broadcast_to_batch(batch, sp_group.broadcast_tensor_dict(None, src=0))
        logger.info("[LTX2TextEncodingStage] SP rank %d: received %d prompt embeds", sp_rank, len(batch.prompt_embeds))
        return batch

    def _build_broadcast_dict(self, batch: ForwardBatch) -> dict[str, torch.Tensor]:
        """Build dict of tensors to broadcast from rank 0 (metadata too: broadcast_tensor_dict expects tensors)."""
        d: dict[str, torch.Tensor] = {}
        device = batch.prompt_embeds[0].device if batch.prompt_embeds else "cuda"

        def put_int(key: str, value: int) -> None:
            d[key] = torch.tensor([value], device=device)

        put_int("_num_prompt_embeds", len(batch.prompt_embeds))
        _pack(d, "prompt_embed", batch.prompt_embeds)

        prompt_masks = batch.prompt_attention_mask
        has_prompt_masks = prompt_masks is not None and len(prompt_masks) > 0
        put_int("_has_prompt_masks", int(has_prompt_masks))
        if has_prompt_masks:
            _pack(d, "prompt_mask", prompt_masks)

        neg_embeds = batch.negative_prompt_embeds
        has_neg_embeds = neg_embeds is not None and len(neg_embeds) > 0
        put_int("_has_neg_embeds", int(has_neg_embeds))
        if has_neg_embeds:
            put_int("_num_neg_embeds", len(neg_embeds))
            _pack(d, "neg_embed", neg_embeds)
            neg_masks = batch.negative_attention_mask
            has_neg_masks = neg_masks is not None and len(neg_masks) > 0
            put_int("_has_neg_masks", int(has_neg_masks))
            if has_neg_masks:
                _pack(d, "neg_mask", neg_masks)

        has_audio_embeds = "ltx2_audio_prompt_embeds" in batch.extra
        put_int("_has_audio_embeds", int(has_audio_embeds))
        if has_audio_embeds:
            audio_embeds = batch.extra["ltx2_audio_prompt_embeds"]
            put_int("_num_audio_embeds", len(audio_embeds))
            _pack(d, "audio_embed", audio_embeds)

        has_audio_neg = "ltx2_audio_negative_embeds" in batch.extra
        put_int("_has_audio_neg", int(has_audio_neg))
        if has_audio_neg:
            _pack(d, "audio_neg_embed", batch.extra["ltx2_audio_negative_embeds"])
        return d

    def _unpack_broadcast_to_batch(self, batch: ForwardBatch, d: dict[str, torch.Tensor]) -> None:
        """Unpack broadcast dict into batch on non-rank-0 processes."""
        num_embeds = int(d["_num_prompt_embeds"].item())
        batch.prompt_embeds.extend(_unpack(d, "prompt_embed", num_embeds))
        if _flag(d, "_has_prompt_masks") and batch.prompt_attention_mask is not None:
            batch.prompt_attention_mask.extend(_unpack(d, "prompt_mask", num_embeds))

        if _flag(d, "_has_neg_embeds"):
            num_neg = int(d["_num_neg_embeds"].item())
            if batch.negative_prompt_embeds is not None:
                batch.negative_prompt_embeds.extend(_unpack(d, "neg_embed", num_neg))
            if "_has_neg_masks" in d and _flag(d, "_has_neg_masks") and batch.negative_attention_mask is not None:
                batch.negative_attention_mask.extend(_unpack(d, "neg_mask", num_neg))

        if _flag(d, "_has_audio_embeds"):
            batch.extra["ltx2_audio_prompt_embeds"] = _unpack(d, "audio_embed", int(d["_num_audio_embeds"].item()))
        if _flag(d, "_has_audio_neg"):
            # Use same count as audio embeds
            batch.extra["ltx2_audio_negative_embeds"] = _unpack(d, "audio_neg_embed",
                                                                int(d["_num_audio_embeds"].item()))
