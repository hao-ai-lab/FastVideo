# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch

from fastvideo.distributed.parallel_state import get_sp_group
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.text_encoding import TextEncodingStage

logger = init_logger(__name__)


def _pack_tensor_list(
    out: dict[str, torch.Tensor],
    prefix: str,
    items: list[torch.Tensor] | None,
    device: torch.device | str,
    *,
    flag_key: str | None = None,
    count_key: str | None = None,
) -> bool:
    present = bool(items)
    if flag_key is not None:
        out[flag_key] = torch.tensor([1 if present else 0], device=device)
    if count_key is not None and (flag_key is None or present):
        out[count_key] = torch.tensor([len(items or ())], device=device)
    if present and items is not None:
        for idx, tensor in enumerate(items):
            out[f"{prefix}_{idx}"] = tensor
    return present


def _read_tensor_list(payload: dict[str, torch.Tensor], prefix: str, count: int) -> list[torch.Tensor]:
    return [payload[f"{prefix}_{idx}"] for idx in range(count)]


class LTX2TextEncodingStage(TextEncodingStage):
    """Encodes prompts on SP rank 0 and broadcasts embeddings to avoid parallel Gemma load contention."""

    @torch.no_grad()
    def forward(
        self,
        batch: ForwardBatch,
        fastvideo_args: FastVideoArgs,
    ) -> ForwardBatch:
        sp = get_sp_group()
        if sp.world_size <= 1:
            return super().forward(batch, fastvideo_args)

        rank = sp.rank_in_group
        if rank == 0:
            logger.info("[LTX2TextEncodingStage] SP rank 0: running text encoding")
            encoded = super().forward(batch, fastvideo_args)
            payload = self._pack_batch(encoded)
            logger.info("[LTX2TextEncodingStage] SP rank 0: broadcasting %d tensors", len(payload))
            sp.broadcast_tensor_dict(payload, src=0)
            return encoded

        logger.info("[LTX2TextEncodingStage] SP rank %d: receiving broadcast", rank)
        payload = sp.broadcast_tensor_dict(None, src=0)
        self._unpack_batch(batch, payload)
        logger.info("[LTX2TextEncodingStage] SP rank %d: received %d prompt embeds", rank, len(batch.prompt_embeds))
        return batch

    @staticmethod
    def _pack_batch(batch: ForwardBatch) -> dict[str, torch.Tensor]:
        dev: torch.device | str = batch.prompt_embeds[0].device if batch.prompt_embeds else "cuda"
        buf: dict[str, torch.Tensor] = {}
        _pack_tensor_list(buf, "prompt_embed", batch.prompt_embeds, dev, count_key="_num_prompt_embeds")
        _pack_tensor_list(buf, "prompt_mask", batch.prompt_attention_mask, dev, flag_key="_has_prompt_masks")
        if _pack_tensor_list(
            buf,
            "neg_embed",
            batch.negative_prompt_embeds,
            dev,
            flag_key="_has_neg_embeds",
            count_key="_num_neg_embeds",
        ):
            _pack_tensor_list(buf, "neg_mask", batch.negative_attention_mask, dev, flag_key="_has_neg_masks")
        _pack_tensor_list(
            buf,
            "audio_embed",
            batch.extra.get("ltx2_audio_prompt_embeds"),
            dev,
            flag_key="_has_audio_embeds",
            count_key="_num_audio_embeds",
        )
        _pack_tensor_list(
            buf,
            "audio_neg_embed",
            batch.extra.get("ltx2_audio_negative_embeds"),
            dev,
            flag_key="_has_audio_neg",
        )
        return buf

    @staticmethod
    def _unpack_batch(batch: ForwardBatch, payload: dict[str, torch.Tensor]) -> None:
        n_pos = int(payload["_num_prompt_embeds"].item())
        batch.prompt_embeds.extend(_read_tensor_list(payload, "prompt_embed", n_pos))
        if int(payload["_has_prompt_masks"].item()) == 1 and batch.prompt_attention_mask is not None:
            batch.prompt_attention_mask.extend(_read_tensor_list(payload, "prompt_mask", n_pos))

        if int(payload["_has_neg_embeds"].item()) == 1:
            n_neg = int(payload["_num_neg_embeds"].item())
            if batch.negative_prompt_embeds is not None:
                batch.negative_prompt_embeds.extend(_read_tensor_list(payload, "neg_embed", n_neg))
            has_neg_m = "_has_neg_masks" in payload and int(payload["_has_neg_masks"].item()) == 1
            if has_neg_m and batch.negative_attention_mask is not None:
                batch.negative_attention_mask.extend(_read_tensor_list(payload, "neg_mask", n_neg))

        if int(payload["_has_audio_embeds"].item()) == 1:
            n_aud = int(payload["_num_audio_embeds"].item())
            batch.extra["ltx2_audio_prompt_embeds"] = _read_tensor_list(payload, "audio_embed", n_aud)
            if int(payload["_has_audio_neg"].item()) == 1:
                batch.extra["ltx2_audio_negative_embeds"] = _read_tensor_list(payload, "audio_neg_embed", n_aud)
