# SPDX-License-Identifier: Apache-2.0
"""Optional prompt safety filter.

Scores prompts with a fastText classifier. Only loaded when
``ServeConfig.streaming.safety.enabled`` is True and fastText is installed
(``pip install fastvideo[prompt-safety]``).
"""
from __future__ import annotations

import enum
import threading
from dataclasses import dataclass
from typing import Any

from fastvideo.logger import init_logger

logger = init_logger(__name__)


class SafetyDecision(enum.Enum):
    ALLOW = "allow"
    BLOCK = "block"
    UNAVAILABLE = "unavailable"
    """Returned when the classifier can't run (not configured, fastText
    missing). Safety is opt-in; the server treats ``UNAVAILABLE`` as
    ``ALLOW`` but logs it so operators know the filter is off."""


@dataclass
class SafetyResult:
    prompt: str
    decision: SafetyDecision
    score: float = 0.0
    label: str | None = None
    reason: str | None = None


class PromptSafetyFilter:
    """Minimal fastText-backed prompt safety filter; loads the classifier lazily on first use."""

    def __init__(
        self,
        *,
        classifier_path: str | None,
        enabled: bool = True,
        block_threshold: float = 0.5,
    ) -> None:
        self._classifier_path = classifier_path
        self._enabled = enabled
        self._block_threshold = block_threshold
        self._model: Any | None = None
        self._load_attempted = False
        self._load_lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self._enabled and self._classifier_path is not None

    def classify(self, prompt: str) -> SafetyResult:
        if not self.enabled:
            return SafetyResult(prompt, SafetyDecision.UNAVAILABLE, reason="safety filter not enabled")
        model = self._ensure_loaded()
        if model is None:
            return SafetyResult(prompt, SafetyDecision.UNAVAILABLE, reason="fastText model unavailable")
        try:
            labels, probs = model.predict(prompt.replace("\n", " "), k=1)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("safety: classifier failed: %s", exc)
            return SafetyResult(prompt, SafetyDecision.UNAVAILABLE, reason=f"classifier error: {exc}")
        label = labels[0].removeprefix("__label__") if labels else None
        score = float(probs[0]) if len(probs) else 0.0
        blocked = label == "unsafe" and score >= self._block_threshold
        return SafetyResult(prompt, SafetyDecision.BLOCK if blocked else SafetyDecision.ALLOW, score, label)

    def _ensure_loaded(self) -> Any | None:
        if self._model is not None:
            return self._model
        if self._load_attempted:
            return None
        with self._load_lock:
            if self._model is not None or self._load_attempted:
                return self._model
            self._load_attempted = True
            if self._classifier_path is None:
                return None
            try:
                import fasttext  # type: ignore[import-not-found]
            except ImportError:
                logger.warning("safety: fasttext not installed; safety filter disabled. "
                               "Install fastvideo[prompt-safety] to enable.")
                return None
            try:
                self._model = fasttext.load_model(self._classifier_path)
            except Exception as exc:  # pragma: no cover - requires real model
                logger.warning("safety: failed to load %s: %s", self._classifier_path, exc)
                return None
            return self._model


def first_blocked(filter_: PromptSafetyFilter, prompts: list[str]) -> SafetyResult | None:
    """Return the first prompt the filter blocks, or ``None``."""
    for prompt in prompts:
        result = filter_.classify(prompt)
        if result.decision is SafetyDecision.BLOCK:
            return result
    return None


__all__ = ["PromptSafetyFilter", "SafetyDecision", "SafetyResult", "first_blocked"]
