# SPDX-License-Identifier: Apache-2.0
"""Provider-agnostic prompt orchestration for the streaming server.

``enhance`` polishes a user prompt, ``auto_extend`` generates a follow-on
prompt for loop generation, and ``rewrite`` rewrites a seed prompt. Each tries
the providers in priority order, falling back to the next on retryable errors.
"""
from __future__ import annotations

import enum
import os
from collections.abc import Sequence
from dataclasses import dataclass, replace

from fastvideo.entrypoints.streaming.prompt.providers.base import (
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMRequest,
    LLMResponse,
)
from fastvideo.logger import init_logger

logger = init_logger(__name__)


class PromptOperation(enum.Enum):
    ENHANCE = "enhance"
    AUTO_EXTEND = "auto_extend"
    REWRITE = "rewrite"


@dataclass
class _SystemPrompts:
    enhance: str
    auto_extend: str
    rewrite: str


_DEFAULT_SYSTEM_PROMPTS = _SystemPrompts(
    enhance=("You are a prompt enhancer for cinematic video generation. Given "
             "a user prompt, produce an enhanced prompt that is more vivid, "
             "specific, and concrete. Keep the subject intact; add lighting, "
             "camera, and motion detail. Reply with just the enhanced prompt."),
    auto_extend=("You are a video continuation assistant. Given the current "
                 "sequence of prompts, produce one new prompt that naturally "
                 "continues the sequence. Reply with just the next prompt."),
    rewrite=("You are a creative prompt rewriter. Given a seed prompt, produce "
             "a set of alternative prompts that explore different angles, "
             "styles, and moods. Reply with one prompt per line."),
)


class PromptEnhancer:

    def __init__(
        self,
        *,
        providers: Sequence[LLMProvider],
        model: str,
        timeout_ms: int = 20000,
        temperature: float = 0.7,
        max_tokens: int | None = 256,
        system_prompt_dir: str | None = None,
    ) -> None:
        if not providers:
            raise ValueError("PromptEnhancer requires at least one LLMProvider")
        self._providers = list(providers)
        self._model = model
        self._timeout_ms = timeout_ms
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._system_prompt_dir = system_prompt_dir
        self._system_prompts = self._load_system_prompts()

    @property
    def providers(self) -> list[LLMProvider]:
        return list(self._providers)

    def register_provider(self, provider: LLMProvider, *, priority: int = -1) -> None:
        """Insert an additional provider. ``priority=0`` makes it primary;
        ``priority=-1`` (default) appends as a fallback."""
        if priority < 0:
            self._providers.append(provider)
        else:
            self._providers.insert(priority, provider)

    def reload_system_prompts(self) -> None:
        """Re-read the system prompt files, so templates can change without restarting workers."""
        self._system_prompts = self._load_system_prompts()
        logger.info("prompt enhancer: reloaded system prompts from %s", self._system_prompt_dir or "defaults")

    async def enhance(self, prompt: str) -> LLMResponse:
        return await self._run(PromptOperation.ENHANCE, prompt)

    async def auto_extend(self, prior_prompts: Sequence[str]) -> LLMResponse:
        return await self._run(PromptOperation.AUTO_EXTEND, "\n".join(prior_prompts))

    async def rewrite(self, seed_prompt: str) -> LLMResponse:
        return await self._run(PromptOperation.REWRITE, seed_prompt)

    async def _run(self, operation: PromptOperation, user: str) -> LLMResponse:
        request = LLMRequest(
            messages=[
                LLMMessage(role="system", content=getattr(self._system_prompts, operation.value)),
                LLMMessage(role="user", content=user),
            ],
            model=self._model,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            timeout_ms=self._timeout_ms,
        )
        last_error: LLMProviderError | None = None
        for idx, provider in enumerate(self._providers):
            try:
                response = await provider.complete(request)
                return replace(response, fallback_used=True) if idx > 0 else response
            except LLMProviderError as exc:
                logger.warning("prompt %s: provider %s failed: %s; trying next", operation.value, provider.name, exc)
                last_error = exc
                if not exc.retryable:
                    break
        assert last_error is not None
        raise last_error

    def _load_system_prompts(self) -> _SystemPrompts:
        if not self._system_prompt_dir:
            return _DEFAULT_SYSTEM_PROMPTS
        return _SystemPrompts(
            **{
                op.value:
                _read_prompt(self._system_prompt_dir, f"{op.value}.txt", getattr(_DEFAULT_SYSTEM_PROMPTS, op.value))
                for op in PromptOperation
            })


def _read_prompt(dirname: str, filename: str, default: str) -> str:
    path = os.path.join(dirname, filename)
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        content = f.read().strip()
    return content or default


__all__ = ["PromptEnhancer", "PromptOperation"]
