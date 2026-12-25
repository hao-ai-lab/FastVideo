# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass

from fastvideo.configs.pipelines.minimax_h3 import MiniMaxH3PipelineConfig

DRAFT_SIZE_CHOICES = ("768p", "576p")
PROMPT_EMBEDS_POLICIES = ("match", "always", "never")


@dataclass
class OpenH3Regenerate2KPipelineConfig(MiniMaxH3PipelineConfig):
    draft_size: str = "768p"
    refine_start_sigma: float | None = None
    refine_transformer_dir: str | None = None
    draft_latent_path: str | None = None
    draft_bundle_prompt_embeds: str = "match"

    def check_pipeline_config(self) -> None:
        super().check_pipeline_config()
        if self.draft_size not in DRAFT_SIZE_CHOICES:
            raise ValueError(f"draft_size must be one of {DRAFT_SIZE_CHOICES}, got {self.draft_size!r}.")
        sigma = self.refine_start_sigma
        if sigma is not None and not (0.0 < sigma < 1.0):
            raise ValueError(f"refine_start_sigma must be in (0, 1), got {sigma}.")
        if self.draft_bundle_prompt_embeds not in PROMPT_EMBEDS_POLICIES:
            raise ValueError(
                f"draft_bundle_prompt_embeds must be one of {PROMPT_EMBEDS_POLICIES}, "
                f"got {self.draft_bundle_prompt_embeds!r}."
            )
        for attr in ("refine_transformer_dir", "draft_latent_path"):
            if getattr(self, attr) == "":
                raise ValueError(f"{attr} must be a path or None, got an empty string.")
