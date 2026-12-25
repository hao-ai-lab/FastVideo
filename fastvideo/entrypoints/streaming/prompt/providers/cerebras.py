# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
from dataclasses import dataclass

from fastvideo.entrypoints.streaming.prompt.providers._openai_compat import complete_openai_compatible
from fastvideo.entrypoints.streaming.prompt.providers.base import LLMRequest, LLMResponse

_API_KEY_ENV = "CEREBRAS_API_KEY"


@dataclass
class CerebrasProvider:
    api_key: str | None = None
    base_url: str = "https://api.cerebras.ai/v1"
    name: str = "cerebras"

    def __post_init__(self) -> None:
        if self.api_key is None:
            self.api_key = os.environ.get(_API_KEY_ENV)

    async def complete(self, request: LLMRequest) -> LLMResponse:
        return await complete_openai_compatible(
            api_key=self.api_key,
            api_key_hint=_API_KEY_ENV,
            base_url=self.base_url,
            provider_name=self.name,
            request=request,
        )


__all__ = ["CerebrasProvider"]
