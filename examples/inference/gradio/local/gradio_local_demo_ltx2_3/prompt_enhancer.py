from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from cerebras.cloud.sdk import Cerebras
except ImportError:  # pragma: no cover - optional dependency
    Cerebras = None  # type: ignore[assignment]

LOCAL_DEMO_DIR = Path(__file__).resolve().parent
DEFAULT_SYSTEM_PROMPT_PATH = LOCAL_DEMO_DIR / "prompts" / "prompt_extension_system_prompt.md"
DEFAULT_PROVIDER = "cerebras"
DEFAULT_MODEL = "gpt-oss-120b"
DEFAULT_TEMPERATURE = 1.0


def _enhance_print(level: str, message: str) -> None:
    print(f"[ENHANCE][{level}] {message}", flush=True)


@dataclass
class EnhanceResult:
    prompt: str
    fallback_used: bool
    error: str | None
    provider: str
    model: str
    latency_ms: float


def _env_value(*names: str) -> str | None:
    return next((value for name in names if (value := os.getenv(name, "").strip())), None)


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _preview_text(text: str, *, limit: int = 160) -> str:
    normalized = text.replace("\n", "\\n")
    return normalized if len(normalized) <= limit else normalized[:limit] + "..."


def _load_prompt_required(path: str, prompt_name: str) -> str:
    prompt_path = Path(path)
    candidate_paths = [prompt_path]
    if alternate := {".txt": ".md", ".md": ".txt"}.get(prompt_path.suffix):
        candidate_paths.append(prompt_path.with_suffix(alternate))

    for candidate in candidate_paths:
        if not candidate.is_file():
            continue
        try:
            text = candidate.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise RuntimeError(f"Failed to read {prompt_name} system prompt: {candidate}") from exc
        if not text:
            raise RuntimeError(f"{prompt_name} system prompt file is empty: {candidate}")
        return text

    tried = ", ".join(map(str, candidate_paths))
    raise RuntimeError(f"{prompt_name} system prompt file not found. Tried: {tried}")


def _extract_assistant_content(response_json: dict[str, Any]) -> str:
    choices = response_json.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("Missing choices in chat completion response.")

    message = choices[0].get("message", {})
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            text = item.get("text")
            if isinstance(text, dict):
                text = text.get("value")
            if not isinstance(text, str):
                text = item.get("output_text")
            if isinstance(text, str):
                chunks.append(text)
        if chunks:
            return "".join(chunks)

    raise ValueError("Missing assistant content in chat completion response. "
                     f"finish_reason={choices[0].get('finish_reason')!r}, refusal={message.get('refusal')!r}")


def _dump_response_json(response: Any) -> dict[str, Any]:
    if hasattr(response, "model_dump"):
        payload = response.model_dump(mode="json")
    elif isinstance(response, dict):
        payload = response
    elif hasattr(response, "dict"):
        payload = response.dict()
    else:
        raise TypeError(f"Unsupported chat completion response type. type={type(response)!r}")
    if not isinstance(payload, dict):
        raise TypeError("Chat completion response did not serialize to a JSON object.")
    return payload


def _parse_json_response(content: str) -> dict[str, Any]:
    text = content.strip()
    if not text:
        raise ValueError("Assistant response is empty.")

    # The whole reply first, then every fenced block, then any embedded object.
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    for block in (text, *fenced):
        try:
            parsed = json.loads(block.strip())
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed

    decoder = json.JSONDecoder()
    for idx, char in enumerate(text):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("No JSON object found in assistant response.")


class PromptEnhancer:

    def __init__(self) -> None:
        self.provider = DEFAULT_PROVIDER
        self.provider_label = DEFAULT_PROVIDER
        self.api_key = _env_value("FASTVIDEO_PROMPT_API_KEY", "CEREBRAS_API_KEY")
        self.model = _env_value("LTX2_PROMPT_MODEL") or DEFAULT_MODEL
        self.temperature = _env_float("LTX2_PROMPT_TEMPERATURE", DEFAULT_TEMPERATURE)
        self.system_prompt_path = _env_value("LTX2_PROMPT_EXTENSION_SYSTEM_PROMPT_PATH") or str(
            DEFAULT_SYSTEM_PROMPT_PATH)
        self.client: Any | None = None
        self.system_prompt: str | None = None
        self.unavailable_reason: str | None = None

        try:
            self.client = self._build_client()
            self.system_prompt = _load_prompt_required(self.system_prompt_path, "prompt-extension")
        except Exception as exc:
            self.unavailable_reason = str(exc)
            _enhance_print("WARN", f"Prompt enhancement unavailable: {self.unavailable_reason}")

    def _build_client(self) -> Any:
        if Cerebras is None:
            raise RuntimeError("Cerebras SDK is not installed. Install 'cerebras-cloud-sdk' to use prompt enhancement.")
        if not self.api_key:
            raise RuntimeError("Missing FASTVIDEO_PROMPT_API_KEY or CEREBRAS_API_KEY.")
        return Cerebras(api_key=self.api_key)

    def _request_content(self, *, system_prompt: str, user_prompt: str) -> str:
        if self.client is None:
            raise RuntimeError(self.unavailable_reason or "Prompt enhancement client is not initialized.")

        user_payload = {
            "request": ("Expand the user prompt into one detailed prompt for a "
                        "single 5-second LTX-2.3 video. Respond with valid JSON "
                        'only as {"prompt": "..."}.'),
            "user_prompt": user_prompt,
        }
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            temperature=self.temperature,
        )
        return _extract_assistant_content(_dump_response_json(response))

    def _require_prompt_field(self, parsed: dict[str, Any], field_name: str) -> str:
        value = parsed.get(field_name)
        if not isinstance(value, str):
            raise ValueError(f"Missing {field_name} string.")
        prompt = value.strip()
        if not prompt:
            raise ValueError(f"{field_name} is empty.")
        return prompt

    def _result(self, prompt: str, error: str | None, latency_ms: float) -> EnhanceResult:
        return EnhanceResult(prompt=prompt,
                             fallback_used=error is not None,
                             error=error,
                             provider=self.provider_label,
                             model=self.model,
                             latency_ms=latency_ms)

    def enhance_prompt(self, prompt: str) -> EnhanceResult:
        cleaned = prompt.strip() if isinstance(prompt, str) else ""
        if not cleaned:
            return self._result("", "No valid prompt provided.", 0.0)
        if self.system_prompt is None:
            return self._result("", self.unavailable_reason or "Prompt enhancement system prompt is unavailable.", 0.0)

        t0 = time.perf_counter()
        response_content: str | None = None
        enhanced_prompt, error_detail = "", None
        try:
            _enhance_print("INFO", f"Enhancing prompt: {cleaned}")
            response_content = self._request_content(system_prompt=self.system_prompt, user_prompt=cleaned)
            enhanced_prompt = self._require_prompt_field(_parse_json_response(response_content), "prompt")
        except Exception as exc:
            error_detail = str(exc)
            if isinstance(response_content, str) and response_content.strip():
                error_detail += f" | assistant_response={_preview_text(response_content, limit=240)}"
        return self._result(enhanced_prompt, error_detail, (time.perf_counter() - t0) * 1000.0)
