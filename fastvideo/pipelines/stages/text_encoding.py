# SPDX-License-Identifier: Apache-2.0
from collections.abc import Sequence
from typing import Any

import torch
from torch.distributed.tensor import DTensor

from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.forward_context import set_forward_context
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.base import PipelineStage
from fastvideo.pipelines.stages.validators import StageValidators as V
from fastvideo.pipelines.stages.validators import VerificationResult


class TextEncodingStage(PipelineStage):
    performance_component_metric = "text_encoder_time_s"

    def __init__(self, text_encoders, tokenizers) -> None:
        super().__init__()
        self.tokenizers = tokenizers
        self.text_encoders = text_encoders
        self._last_audio_embeds: list[torch.Tensor] | None = None

    @torch.no_grad()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        assert len(self.tokenizers) == len(self.text_encoders)
        assert len(self.text_encoders) == len(fastvideo_args.pipeline_config.text_encoder_configs)

        if batch.prompt_embeds is not None and len(batch.prompt_embeds) > 0:
            return batch

        assert batch.prompt is not None
        all_indices = list(range(len(self.text_encoders)))
        max_len = self._resolve_max_length(batch, fastvideo_args)

        pos_embeds, pos_masks = self.encode_text(
            batch.prompt,
            fastvideo_args,
            encoder_index=all_indices,
            return_attention_mask=True,
            max_length=max_len,
        )
        if self._last_audio_embeds is not None:
            batch.extra["ltx2_audio_prompt_embeds"] = self._last_audio_embeds

        for embed in pos_embeds:
            batch.prompt_embeds.append(embed)
        if batch.prompt_attention_mask is not None:
            batch.prompt_attention_mask.extend(pos_masks)

        if batch.do_classifier_free_guidance:
            assert isinstance(batch.negative_prompt, str)
            neg_embeds, neg_masks = self.encode_text(
                batch.negative_prompt,
                fastvideo_args,
                encoder_index=all_indices,
                return_attention_mask=True,
                max_length=max_len,
            )
            if self._last_audio_embeds is not None:
                batch.extra["ltx2_audio_negative_embeds"] = self._last_audio_embeds

            assert batch.negative_prompt_embeds is not None
            batch.negative_prompt_embeds.extend(neg_embeds)
            if batch.negative_attention_mask is not None:
                batch.negative_attention_mask.extend(neg_masks)

        return batch

    def _resolve_max_length(
        self,
        batch: ForwardBatch,
        fastvideo_args: FastVideoArgs,
    ) -> int | Sequence[int | None] | None:
        """The per-call ``max_length`` for :meth:`encode_text`: one value for every encoder by default.

        A subclass whose encoders need different per-request semantics (e.g. ``Kandinsky6TextEncodingStage``)
        returns one entry per encoder in call order, ``None`` meaning that encoder's own configured default.
        """
        return batch.max_sequence_length

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("prompt", batch.prompt, V.string_or_list_strings)
        result.add_check("do_classifier_free_guidance", batch.do_classifier_free_guidance, V.bool_value)
        result.add_check("prompt_embeds", batch.prompt_embeds, V.is_list)
        result.add_check("negative_prompt_embeds", batch.negative_prompt_embeds, V.none_or_list)
        return result

    @staticmethod
    def _tokenize_inputs(
        tokenizer: Any,
        encoder_config: Any,
        processed_texts: list[Any],
        tok_kwargs: dict[str, Any],
        input_device: torch.device,
    ) -> Any:
        # A multimodal processor (e.g. Qwen2_5_VLProcessor) carries the text-only tokenizer inside.
        inner_tok = getattr(tokenizer, "tokenizer", tokenizer)
        if not encoder_config.is_chat_model:
            return inner_tok(processed_texts, **tok_kwargs).to(input_device)
        if processed_texts and isinstance(processed_texts[0], list):
            # Existing chat models (e.g. HunyuanVideo 1.5 / Qwen2.5-VL) pre-format prompts into message lists
            # upstream and rely on the inner tokenizer + full tokenizer_kwargs (which include
            # add_generation_prompt). Preserve that original path exactly.
            return inner_tok.apply_chat_template(processed_texts, **tok_kwargs).to(input_device)
        # Two-step approach matching Diffusers: format with the chat template, then tokenize the strings.
        formatted = [
            tokenizer.apply_chat_template(
                [{
                    "role": "user",
                    "content": pt
                }],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=encoder_config.chat_template_enable_thinking,
            ) for pt in processed_texts
        ]
        return tokenizer(formatted, **tok_kwargs).to(input_device)

    @torch.no_grad()
    def encode_text(
        self,
        text: str | list[str],
        fastvideo_args: FastVideoArgs,
        encoder_index: int | list[int] | None = None,
        return_attention_mask: bool = False,
        return_type: str = "list",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        max_length: int | Sequence[int | None] | None = None,
        truncation: bool | None = None,
        padding: bool | str | None = None,
    ):
        """Encode text with the selected encoder(s); return a list, an index-keyed dict or a stacked tensor.

        ``max_length`` is one value for every selected encoder, or a sequence with one entry per encoder in
        ``encoder_index`` order where ``None`` falls back to that encoder's own configured default. ``device``
        overrides the local torch device, and ``dtype`` casts the returned embeddings.
        """
        assert len(self.tokenizers) == len(self.text_encoders)
        pipe_cfg = fastvideo_args.pipeline_config
        encoder_cfgs = pipe_cfg.text_encoder_configs
        assert len(self.text_encoders) == len(encoder_cfgs)

        if encoder_index is None:
            indices = [0]
        elif isinstance(encoder_index, int):
            indices = [encoder_index]
        else:
            indices = list(encoder_index)

        num_encoders = len(self.text_encoders)
        for idx in indices:
            if not 0 <= idx < num_encoders:
                raise IndexError(f"encoder index {idx} out of range [0, {num_encoders - 1}]")

        assert isinstance(text, str | list)
        texts = [text] if isinstance(text, str) else text

        preprocess_funcs = pipe_cfg.preprocess_text_funcs
        postprocess_funcs = pipe_cfg.postprocess_text_funcs
        is_ltx2 = getattr(pipe_cfg.dit_config, "prefix", "") == "ltx2"

        if return_type not in ("list", "dict", "stack"):
            raise ValueError(f"Invalid return_type '{return_type}'. Expected one of: 'list', 'dict', 'stack'")

        target_device = device if device is not None else get_local_torch_device()

        embeds_list: list[torch.Tensor] = []
        masks_list: list[torch.Tensor] = []
        audio_list: list[torch.Tensor] = []

        for pos, idx in enumerate(indices):
            tokenizer = self.tokenizers[idx]
            encoder = self.text_encoders[idx]
            enc_cfg = encoder_cfgs[idx]
            preprocess_fn = preprocess_funcs[idx]
            postprocess_fn = postprocess_funcs[idx]
            target_torch_dev = torch.device(target_device)

            # cpu_offload semantics: params rest on CPU between calls but the forward computes on GPU.
            # FSDP2-wrapped encoders (CPUOffloadPolicy; DTensor params) stream themselves per-layer -- leave
            # inputs on the param device and let FSDP's root pre-forward move them. A plain module parked on
            # CPU by text_encoder_cpu_offload is swapped to the target device for the forward and back after.
            first_param = next(encoder.parameters(), None)
            enc_device = first_param.device if first_param is not None else target_torch_dev
            moved = False
            if (first_param is not None and not isinstance(first_param, DTensor)
                    and enc_device.type != target_torch_dev.type):
                encoder = encoder.to(target_device)
                enc_device = target_torch_dev
                moved = True

            # An explicit `device=` wins, then the encoder's real param device. Once it has been moved, an
            # HF-passthrough encoder's _fastvideo_input_device (stamped at load, e.g. "cpu" under
            # text_encoder_cpu_offload) is stale -- honouring it would feed cpu token ids to cuda weights.
            if device is not None:
                input_device = target_torch_dev
            elif moved:
                input_device = enc_device
            else:
                input_device = getattr(encoder, "_fastvideo_input_device", enc_device)

            if isinstance(max_length, Sequence) and not isinstance(max_length, str):
                per_max_len = max_length[pos] if pos < len(max_length) else None
            else:
                per_max_len = max_length

            tok_kwargs = dict(enc_cfg.tokenizer_kwargs)
            if per_max_len is not None:
                tok_kwargs["max_length"] = per_max_len
            elif hasattr(pipe_cfg, "text_encoder_max_lengths"):
                tok_kwargs["max_length"] = pipe_cfg.text_encoder_max_lengths[idx]
            if truncation is not None:
                tok_kwargs["truncation"] = truncation
            if padding is not None:
                tok_kwargs["padding"] = padding

            processed: list[Any] = []
            for raw_prompt in texts:
                cleaned = preprocess_fn(raw_prompt)
                if cleaned is None:
                    # Assuming batch_size = 1, special case for hunyuanvideo1.5 where there is no glyph text
                    assert len(texts) == 1
                    embeds_list.append(torch.zeros((1, 0, enc_cfg.hidden_size), device=target_device))
                    masks_list.append(torch.zeros((1, 0), device=target_device, dtype=torch.int64))
                    return self.return_embeds(embeds_list, masks_list, return_type, return_attention_mask, indices)
                # Guard against empty strings that produce 0 tokens with Qwen2-style tokenizers. Scoped via
                # treat_empty_as_dot so models that legitimately use "" (e.g. negative_prompt="") are not affected.
                if isinstance(cleaned, str) and not cleaned.strip() and getattr(enc_cfg, "treat_empty_as_dot", False):
                    cleaned = "."
                processed.append(cleaned)

            tok_out = self._tokenize_inputs(tokenizer, enc_cfg, processed, tok_kwargs, input_device)
            input_ids = tok_out["input_ids"]
            attn_mask = tok_out["attention_mask"]
            want_hidden = bool(getattr(getattr(enc_cfg, "arch_config", None), "output_hidden_states", False))

            with set_forward_context(current_timestep=0, attn_metadata=None):
                outputs = encoder(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    output_hidden_states=want_hidden,
                )

            try:
                prompt_embeds = postprocess_fn(outputs)
            except Exception:
                prompt_embeds, attn_mask = postprocess_fn(outputs, attn_mask)

            # copy=True: when the text encoder is torch.compile'd with mode="reduce-overhead"/"max-autotune"
            # (CUDAGraphs), its outputs live in the graph's static buffer pool and are overwritten by the next
            # encode call (e.g. the negative prompt). Retaining them past this call then raises "accessing
            # tensor output of CUDAGraphs that has been overwritten by a subsequent run", so copy them out here,
            # at the single point where encoder outputs escape the compiled region.
            if is_ltx2 and getattr(outputs, "hidden_states", None):
                audio_list.append(outputs.hidden_states[0].to(device=target_device, dtype=dtype, copy=True))
            prompt_embeds = prompt_embeds.to(device=target_device, dtype=dtype, copy=True)
            embeds_list.append(prompt_embeds)
            if return_attention_mask:
                masks_list.append(attn_mask.to(device=target_device))
            if moved and fastvideo_args.text_encoder_cpu_offload:
                encoder.to("cpu")

        self._last_audio_embeds = audio_list if is_ltx2 else None
        return self.return_embeds(embeds_list, masks_list, return_type, return_attention_mask, indices)

    def return_embeds(
        self,
        embeds_list: list[torch.Tensor],
        attn_masks_list: list[torch.Tensor],
        return_type: str = "list",
        return_attention_mask: bool = False,
        indices: list[int] | None = None,
    ) -> Any:
        if return_type == "list":
            return (embeds_list, attn_masks_list) if return_attention_mask else embeds_list

        if return_type == "dict":
            keys = [str(i) for i in indices]
            emb_map = dict(zip(keys, embeds_list, strict=False))
            if not return_attention_mask:
                return emb_map
            return emb_map, dict(zip(keys, attn_masks_list, strict=False))

        ref_shape = list(embeds_list[0].shape)
        if any(list(t.shape) != ref_shape for t in embeds_list[1:]):
            raise ValueError(f"Cannot stack embeddings with differing shapes: {[list(t.shape) for t in embeds_list]}")
        stacked = torch.stack(embeds_list, dim=0)
        if not return_attention_mask:
            return stacked

        ref_mask_shape = list(attn_masks_list[0].shape)
        if any(list(m.shape) != ref_mask_shape for m in attn_masks_list[1:]):
            raise ValueError(
                f"Cannot stack attention masks with differing shapes: {[list(m.shape) for m in attn_masks_list]}")
        return stacked, torch.stack(attn_masks_list, dim=0)

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("prompt_embeds", batch.prompt_embeds, V.list_of_tensors_min_dims(2))
        result.add_check(
            "negative_prompt_embeds",
            batch.negative_prompt_embeds,
            lambda x: not batch.do_classifier_free_guidance or V.list_of_tensors_with_min_dims(x, 2),
        )
        return result


class Cosmos25TextEncodingStage(PipelineStage):
    """Cosmos 2.5 uses Reason1 (Qwen2.5-VL) through the encoder's `compute_text_embeddings_online()`."""

    performance_component_metric = "text_encoder_time_s"

    def __init__(self, text_encoder) -> None:
        super().__init__()
        self.text_encoder = text_encoder

    @torch.no_grad()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        assert batch.prompt is not None
        prompts = [batch.prompt] if isinstance(batch.prompt, str) else batch.prompt
        if not hasattr(self.text_encoder, "compute_text_embeddings_online"):
            raise RuntimeError("Cosmos25TextEncodingStage requires text_encoder.compute_text_embeddings_online()")

        with set_forward_context(current_timestep=0, attn_metadata=None):
            prompt_embeds = self.text_encoder.compute_text_embeddings_online({"text": prompts}, "text")
        batch.prompt_embeds = [prompt_embeds]

        if batch.do_classifier_free_guidance:
            neg = batch.negative_prompt
            neg_prompts = [neg] * len(prompts) if isinstance(neg, str) else neg
            with set_forward_context(current_timestep=0, attn_metadata=None):
                neg_embeds = self.text_encoder.compute_text_embeddings_online({"text": neg_prompts}, "text")
            batch.negative_prompt_embeds = [neg_embeds]
        else:
            batch.negative_prompt_embeds = []

        return batch

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("prompt", batch.prompt, V.string_or_list_strings)
        result.add_check(
            "negative_prompt",
            batch.negative_prompt,
            lambda x: (not batch.do_classifier_free_guidance) or isinstance(x, str),
        )
        return result

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("prompt_embeds", batch.prompt_embeds, V.list_of_tensors_min_dims(2))
        result.add_check(
            "negative_prompt_embeds",
            batch.negative_prompt_embeds,
            lambda x: not batch.do_classifier_free_guidance or V.list_not_empty(x),
        )
        return result
