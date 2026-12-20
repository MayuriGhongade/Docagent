"""LLM access through any OpenAI-compatible /chat/completions endpoint.
With no API key it falls back to a simple extractive answer so the app still runs offline."""
import re

import httpx

from . import config


def llm_available() -> bool:
    return bool(config.LLM_API_KEY)


def chat(messages: list[dict], temperature: float = 0.1, max_tokens: int = 500) -> str:
    resp = httpx.post(
        f"{config.LLM_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {config.LLM_API_KEY}"},
        json={"model": config.LLM_MODEL, "messages": messages,
              "temperature": temperature, "max_tokens": max_tokens},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


_STOP = set("a an the is are was were of to in on for and or what which who how when where "
            "does do did can i my me you it this that with about tell give".split())


def keywords(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in _STOP and len(w) > 2]


def extractive_answer(question: str, contexts: list[str], n: int = 2) -> str:
    """Offline fallback: return the context sentences that best overlap the question."""
    q = set(keywords(question))
    sents = [s.strip() for c in contexts for s in re.split(r"(?<=[.!?])\s+", c)
             if s.strip() and not s.strip().startswith("#")]
    ranked = sorted(sents, key=lambda s: -len(q & set(keywords(s))))
    return " ".join(ranked[:n]) if ranked else ""
