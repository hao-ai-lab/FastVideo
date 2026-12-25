# SPDX-License-Identifier: Apache-2.0
"""Reason1 (Qwen2.5-VL) text encoder."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import torch
from transformers import AutoProcessor

import fastvideo.envs as envs
from fastvideo.configs.models.encoders import BaseEncoderOutput, Reason1Config
from fastvideo.logger import init_logger
from fastvideo.models.encoders.base import TextEncoder
from fastvideo.models.encoders.llama import load_stacked_or_direct_weight
from fastvideo.models.encoders.qwen2_5_vl_custom import (
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGenerationSimple,
    get_rope_index,
)
from fastvideo.platforms import AttentionBackendEnum

logger = init_logger(__name__)

_SYSTEM_PROMPT = "You are a helpful assistant who will provide prompts to an image generator."


def _normalize_chat_template_ids(tokenizer_output) -> list[int]:
    """Normalize `apply_chat_template` output to a flat ``list[int]`` of token ids.

    Depending on the transformers version and tokenizer, `apply_chat_template`
    (with ``tokenize=True``) may return a ``list[int]``, a nested
    ``list[list[int]]`` (batch dim), a tensor, or a mapping carrying an
    ``"input_ids"`` field. transformers returns a ``BatchEncoding``, which is a
    ``Mapping`` but **not** a ``dict``, so match on ``Mapping``.
    """
    input_ids = tokenizer_output
    if isinstance(tokenizer_output, Mapping) and "input_ids" in tokenizer_output:
        input_ids = tokenizer_output["input_ids"]
    if hasattr(input_ids, "tolist"):
        input_ids = input_ids.tolist()
    if isinstance(input_ids, list) and input_ids and isinstance(input_ids[0], list):
        # A nested list is a batch dimension. We tokenize one conversation at a
        # time, so batch size 1 is the only shape we can unambiguously flatten;
        # fail loudly on anything else rather than return a nested list that
        # violates this helper's flat-``list[int]`` contract downstream.
        if len(input_ids) != 1:
            raise RuntimeError(f"Unexpected batched chat_template output: batch={len(input_ids)} "
                               f"type={type(tokenizer_output)}")
        input_ids = input_ids[0]
    if not isinstance(input_ids, list):
        raise RuntimeError(f"Unexpected chat_template output type: {type(tokenizer_output)}")
    return input_ids


@dataclass(frozen=True)
class _WeightsSource:
    """Mimic `TextEncoderLoader.Source` (avoid import cycles)."""

    model_or_path: str
    prefix: str = ""
    fall_back_to_pt: bool = True
    allow_patterns_overrides: list[str] | None = None


class Reason1TextEncoder(TextEncoder):
    """Reason1 (Qwen2.5-VL) text encoder."""

    _supported_attention_backends = (AttentionBackendEnum.FLASH_ATTN, AttentionBackendEnum.TORCH_SDPA)

    def __init__(self, config: Reason1Config, prefix: str = "", checkpoint_path: str | None = None):
        super().__init__(config)
        self.prefix = prefix
        self.quant_config = None  # For future quantization support
        arch = config.arch_config
        self.embedding_concat_strategy = arch.embedding_concat_strategy
        self.n_layers_per_group = arch.n_layers_per_group
        self.num_embedding_padding_tokens = arch.num_embedding_padding_tokens

        config_path = checkpoint_path if checkpoint_path else config.tokenizer_type
        logger.info("Initializing Reason1TextEncoder (Qwen2.5-VL) from %s", config_path)
        try:
            from transformers import AutoConfig as HFAutoConfig
            hf_config = HFAutoConfig.from_pretrained(config_path, trust_remote_code=True)
        except Exception as e:
            logger.warning("Failed to load HF config from %s (%s). Using default Qwen2.5-VL-7B config.", config_path, e)
            hf_config = Qwen2_5_VLConfig(
                hidden_size=3584,
                intermediate_size=18944,
                max_window_layers=28,
                num_attention_heads=28,
                num_hidden_layers=28,
                num_key_value_heads=4,
                tie_word_embeddings=False,
                vocab_size=152064,
            )
        hf_config.output_hidden_states = True
        hf_config._attn_implementation = getattr(arch, "_attn_implementation", None) or "flash_attention_2"
        logger.info("Reason1 attention implementation: %s", getattr(hf_config, "_attn_implementation", None))

        with torch.device("meta"):
            self.model = Qwen2_5_VLForConditionalGenerationSimple(hf_config)
        self.processor = AutoProcessor.from_pretrained(config_path, trust_remote_code=True)

        weights_override = envs.FASTVIDEO_REASON1_WEIGHTS_PATH.get()
        if weights_override:
            self.secondary_weights = (_WeightsSource(model_or_path=weights_override), )
            logger.info("Reason1TextEncoder: overlaying weights from %s", weights_override)
        self._weights_loaded = False

    def forward(self, input_ids, position_ids=None, attention_mask=None, inputs_embeds=None, output_hidden_states=None,
                **kwargs) -> BaseEncoderOutput:
        hidden_states = self.model(
            input_ids=input_ids,
            attention_mask=None,  # Cosmos2.5 alignment: keep attention_mask=None.
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            output_hidden_states=True,
            return_dict=True,
            pixel_values=kwargs.get('pixel_values', None),
            pixel_values_videos=kwargs.get('pixel_values_videos', None),
            image_grid_thw=kwargs.get('image_grid_thw', None),
            video_grid_thw=kwargs.get('video_grid_thw', None),
        ).hidden_states
        return BaseEncoderOutput(
            last_hidden_state=hidden_states[-1],
            hidden_states=hidden_states if output_hidden_states else None,
            attention_mask=None,
        )

    def _prefixed(self, name: str) -> str:
        return f"model.{name}" if self.prefix == "" else f"{self.prefix}.{name}"

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        first_weight = None
        weights_list = []
        for name, weight in weights:
            if first_weight is None:
                first_weight = weight
                self.model = self.model.to_empty(device=weight.device)
                self.model.init_weights(buffer_device=weight.device)
            weights_list.append((name, weight))

        params_dict = dict(self.model.named_parameters())
        loaded_params: set[str] = set()
        for name, loaded_weight in weights_list:
            if any(skipped in name for skipped in ("lm_head", "visual", "decoder")):
                continue
            # Handle stacked params mapping (for quantized models)
            loaded_name = load_stacked_or_direct_weight(params_dict, name, loaded_weight,
                                                        self.config.arch_config.stacked_params_mapping)
            if loaded_name is not None:
                loaded_params.add(self._prefixed(loaded_name))
        if first_weight is not None:
            self.model = self.model.to(first_weight.device)

        # Report every parameter as loaded, including the ones skipped above.
        loaded_params.update(self._prefixed(name) for name in params_dict)
        self._weights_loaded = True
        return loaded_params

    def compute_text_embeddings_online(self, data_batch: dict[str, list[str]], input_caption_key: str) -> torch.Tensor:
        return self.compute_text_embeddings(data_batch[input_caption_key])

    def compute_text_embeddings(self, prompts: list[str], device: str | torch.device = "cuda") -> torch.Tensor:
        """Compute embeddings for a list of prompts."""
        tok = getattr(self.processor, "tokenizer", None)
        if tok is None:
            raise RuntimeError("Reason1TextEncoder requires processor.tokenizer")
        pad_id = getattr(tok, "pad_id", None)
        if pad_id is None:
            pad_id = getattr(tok, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(self.model.config, "pad_token_id", None)
        if pad_id is None:
            pad_id = 0

        max_length = self.num_embedding_padding_tokens
        input_ids_batch = []
        for prompt in prompts:
            conversations = [
                {"role": role, "content": [{"type": "text", "text": text}]}
                for role, text in (("system", _SYSTEM_PROMPT), ("user", prompt))
            ]
            try:
                tokenizer_output = tok.apply_chat_template(conversations, tokenize=True, add_generation_prompt=False,
                                                           add_vision_id=False)
            except TypeError:
                tokenizer_output = tok.apply_chat_template(conversations, tokenize=True, add_generation_prompt=False)
            input_ids = _normalize_chat_template_ids(tokenizer_output)
            input_ids = input_ids[:max_length] + [pad_id] * (max_length - len(input_ids))
            input_ids_batch.append(torch.LongTensor(input_ids).to(device=device))
        input_ids_batch = torch.stack(input_ids_batch, dim=0)

        target_device = input_ids_batch.device
        try:
            embed_device = self.model.model.embed_tokens.weight.device  # type: ignore[attr-defined]
        except Exception:
            embed_device = None
        if embed_device is not None and embed_device != target_device:
            self.model = self.model.to(target_device)

        with torch.no_grad():
            position_ids, _ = get_rope_index(self.model.config, input_ids_batch)
            hidden_states = self.model.model(
                input_ids=input_ids_batch,
                position_ids=position_ids.to(target_device),
                attention_mask=None,  # Cosmos2.5 alignment: keep attention_mask=None.
                output_hidden_states=True,
                return_dict=True,
                use_cache=False,
            ).hidden_states

        normalized = [self._mean_normalize(state) for state in hidden_states[1:]]
        if self.embedding_concat_strategy == "full_concat":
            return torch.cat(normalized, dim=-1)
        if self.embedding_concat_strategy == "mean_pooling":
            return torch.stack(normalized).mean(dim=0)
        if self.embedding_concat_strategy == "pool_every_n_layers_and_concat":
            size = self.n_layers_per_group
            pooled = [torch.stack(normalized[i:i + size]).mean(dim=0) for i in range(0, len(normalized), size)]
            return torch.cat(pooled, dim=-1)
        raise ValueError(f"Unknown embedding_concat_strategy: {self.embedding_concat_strategy}")

    @staticmethod
    def _mean_normalize(tensor: torch.Tensor) -> torch.Tensor:
        return (tensor - tensor.mean(dim=-1, keepdim=True)) / (tensor.std(dim=-1, keepdim=True) + 1e-8)


# Entry point for model registry
EntryClass = Reason1TextEncoder
