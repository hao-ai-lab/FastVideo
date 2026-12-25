# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastvideo.logger import init_logger

logger = init_logger(__name__)

DEFAULT_ENHANCE_SYSTEM_PROMPT = (
    "You are a prompt enhancer for cinematic video generation. Given "
    "a user prompt, produce an enhanced prompt that is more vivid, "
    "specific, and concrete. Keep the subject intact; add lighting, "
    "camera, and motion detail. Reply with just the enhanced prompt."
)
DEFAULT_MLX_LM_MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"

_CAMERA_WORDS = (
    "cinematic", "camera", "lens", "shot", "bokeh", "dolly",
    "tracking", "close-up", "wide shot", "handheld", "steadicam",
)
_LIGHT_WORDS = (
    "light", "lighting", "sun", "golden hour", "neon", "rim light",
    "softbox", "overcast", "moonlight", "volumetric",
)
_MOTION_WORDS = (
    "moving", "motion", "walk", "run", "flies", "flying",
    "drifts", "sails", "flows", "pan", "tilt", "zoom",
)
_TEMPLATE_ADDONS = (
    (_CAMERA_WORDS, "shot on a 35mm anamorphic lens, gentle handheld micro-movement, shallow depth of field"),
    (_LIGHT_WORDS, "natural cinematic lighting with soft volumetric haze and subtle rim light separating subject from background"),
    (_MOTION_WORDS, "smooth continuous motion with grounded physics"),
)
_PREAMBLES = (
    "enhanced prompt:",
    "here's the enhanced prompt:",
    "here is the enhanced prompt:",
    "sure:",
    "sure,",
)
_VALID_BACKENDS = frozenset({"auto", "mlx-lm", "template"})


@dataclass(frozen=True)
class EnhanceResult:
    original: str
    enhanced: str
    backend: str
    elapsed_s: float
    model: str | None = None

    @property
    def changed(self) -> bool:
        return self.enhanced.strip() != self.original.strip()


def _clean_input(prompt: str) -> str:
    cleaned = " ".join(prompt.strip().split())
    if not cleaned:
        raise ValueError("prompt must be non-empty")
    return cleaned


def _has_cue(lower_text: str, cues: tuple[str, ...]) -> bool:
    return any(token in lower_text for token in cues)


def _strip_llm_preamble(raw: str, original: str) -> str:
    body = raw.strip()
    for lead in _PREAMBLES:
        if body.lower().startswith(lead):
            body = body[len(lead):].strip()
    first_block = " ".join(body.split("\n\n", 1)[0].split())
    return original if len(first_block) < max(12, len(original) // 4) else first_block


def enhance_prompt_template(prompt: str) -> str:
    base = _clean_input(prompt)
    lowered = base.lower()
    if len(base) >= 160 and _has_cue(lowered, _CAMERA_WORDS) and _has_cue(lowered, _LIGHT_WORDS):
        return base

    clauses = [base.rstrip(".")]
    for cues, phrase in _TEMPLATE_ADDONS:
        if not _has_cue(lowered, cues):
            clauses.append(phrase)
    clauses.append("highly detailed, coherent temporal continuity, film grain, color graded like a contemporary drama")
    merged = re.sub(r"\s+", " ", ", ".join(clauses)).strip()
    return merged if merged.endswith(".") else f"{merged}."


def enhance_prompt_mlx_lm(
    prompt: str,
    *,
    model: str = DEFAULT_MLX_LM_MODEL,
    system_prompt: str = DEFAULT_ENHANCE_SYSTEM_PROMPT,
    max_tokens: int = 128,
    temp: float = 0.6,
) -> str:
    try:
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler
    except ImportError as exc:
        raise RuntimeError(
            "mlx-lm is not installed. `uv pip install mlx-lm` or use --enhance-prompt-backend template."
        ) from exc

    cleaned = _clean_input(prompt)
    logger.info("[MLX enhance] loading %s", model)
    llm, tokenizer = load(model)
    conversation = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": cleaned},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        formatted = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    else:
        formatted = f"{system_prompt}\n\nUser: {cleaned}\nAssistant:"

    output = generate(
        llm,
        tokenizer,
        prompt=formatted,
        max_tokens=max_tokens,
        sampler=make_sampler(temp=temp),
        verbose=False,
    )
    refined = _strip_llm_preamble(output, cleaned)
    if not refined:
        raise RuntimeError("mlx-lm returned an empty enhance result")
    return refined


def enhance_prompt(
    prompt: str,
    *,
    backend: str = "auto",
    model: str | None = None,
    system_prompt: str = DEFAULT_ENHANCE_SYSTEM_PROMPT,
    max_tokens: int = 128,
) -> EnhanceResult:
    cleaned = _clean_input(prompt)
    mode = (backend or "auto").lower()
    if mode not in _VALID_BACKENDS:
        raise ValueError(f"Unknown enhance backend: {backend}")

    t0 = time.perf_counter()
    if mode in {"auto", "mlx-lm"}:
        chosen_model = model or DEFAULT_MLX_LM_MODEL
        try:
            refined = enhance_prompt_mlx_lm(
                cleaned,
                model=chosen_model,
                system_prompt=system_prompt,
                max_tokens=max_tokens,
            )
            return EnhanceResult(
                original=cleaned,
                enhanced=refined,
                backend="mlx-lm",
                elapsed_s=time.perf_counter() - t0,
                model=chosen_model,
            )
        except Exception as exc:
            if mode == "mlx-lm":
                raise
            logger.info("[MLX enhance] mlx-lm unavailable (%s); using template backend", exc)

    return EnhanceResult(
        original=cleaned,
        enhanced=enhance_prompt_template(cleaned),
        backend="template",
        elapsed_s=time.perf_counter() - t0,
        model=None,
    )


def enhance_cache_path(
    prompt: str,
    *,
    backend: str,
    model: str | None,
    cache_dir: Path | None = None,
) -> Path:
    base_dir = cache_dir or (Path.home() / ".cache" / "fastvideo" / "enhanced_prompts")
    digest = hashlib.sha256("\0".join((prompt, backend, model or "")).encode("utf-8")).hexdigest()[:24]
    return base_dir / f"{digest}.json"


def load_or_enhance_prompt(
    prompt: str,
    *,
    backend: str = "auto",
    model: str | None = None,
    system_prompt: str = DEFAULT_ENHANCE_SYSTEM_PROMPT,
    max_tokens: int = 128,
    cache: bool = True,
    cache_dir: Path | None = None,
) -> EnhanceResult:
    cleaned = _clean_input(prompt)
    entry = enhance_cache_path(cleaned, backend=backend, model=model, cache_dir=cache_dir)
    if cache and entry.is_file():
        try:
            data = json.loads(entry.read_text())
            return EnhanceResult(
                original=str(data.get("original", cleaned)),
                enhanced=str(data["enhanced"]),
                backend="cache",
                elapsed_s=0.0,
                model=data.get("model"),
            )
        except (OSError, KeyError, json.JSONDecodeError):
            pass

    outcome = enhance_prompt(
        cleaned,
        backend=backend,
        model=model,
        system_prompt=system_prompt,
        max_tokens=max_tokens,
    )
    if cache:
        try:
            entry.parent.mkdir(parents=True, exist_ok=True)
            entry.write_text(
                json.dumps(
                    {
                        "original": outcome.original,
                        "enhanced": outcome.enhanced,
                        "backend": outcome.backend,
                        "model": outcome.model,
                    },
                    indent=2,
                )
            )
        except OSError as exc:
            logger.info("[MLX enhance] cache write skipped: %s", exc)
    return outcome


def enhance_result_as_metrics(result: EnhanceResult | None) -> dict[str, Any]:
    if result is None:
        return {
            "enhance_prompt": False,
            "enhance_backend": None,
            "enhance_model": None,
            "enhance_elapsed_s": None,
            "prompt_original": None,
            "prompt_enhanced": None,
        }
    return {
        "enhance_prompt": True,
        "enhance_backend": result.backend,
        "enhance_model": result.model,
        "enhance_elapsed_s": result.elapsed_s,
        "prompt_original": result.original,
        "prompt_enhanced": result.enhanced,
    }


__all__ = [
    "DEFAULT_ENHANCE_SYSTEM_PROMPT",
    "DEFAULT_MLX_LM_MODEL",
    "EnhanceResult",
    "enhance_cache_path",
    "enhance_prompt",
    "enhance_prompt_mlx_lm",
    "enhance_prompt_template",
    "enhance_result_as_metrics",
    "load_or_enhance_prompt",
]
