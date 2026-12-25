from functools import lru_cache

from .prompt_enhancer import PromptEnhancer


@lru_cache(maxsize=1)
def get_prompt_enhancer() -> PromptEnhancer:
    return PromptEnhancer()


def maybe_enhance_prompt(prompt: str, curated_prompts: set[str]) -> str:
    clean = prompt.strip()
    if not clean:
        return clean
    if clean in curated_prompts:
        print("[ENHANCE][INFO] Skipping prompt enhancement for curated prompt.")
        return clean

    enh = get_prompt_enhancer()
    if not enh.api_key:
        raise RuntimeError(
            "Prompt enhancement is enabled for custom prompts, but "
            "FASTVIDEO_PROMPT_API_KEY or CEREBRAS_API_KEY is not set."
        )

    res = enh.enhance_prompt(clean)
    if res.fallback_used or not res.prompt.strip():
        print(f"[ENHANCE][WARN] Falling back to raw prompt error={res.error}")
        return clean

    print(f"[ENHANCE][INFO] Prompt enhanced latency={res.latency_ms:.2f}ms model={res.model}")
    return res.prompt.strip()
