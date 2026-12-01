"""Thin LLM wrapper: Anthropic, OpenAI, or an offline extractive fake for tests."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Protocol

from .config import Settings, get_settings


class LLM(Protocol):
    model: str

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str: ...


class AnthropicLLM:
    def __init__(self, model: str, api_key: str | None, max_tokens: int, temperature: float):
        import anthropic

        self.client = anthropic.Anthropic(api_key=api_key or None)  # falls back to ANTHROPIC_API_KEY
        self.model, self.max_tokens, self.temperature = model, max_tokens, temperature

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens or self.max_tokens,
            # anthropic SDK 2.x removed `temperature`; passing it raises TypeError
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()


class OpenAILLM:
    def __init__(self, model: str, api_key: str | None, max_tokens: int, temperature: float):
        import openai

        self.client = openai.OpenAI(api_key=api_key or None)
        self.model, self.max_tokens, self.temperature = model, max_tokens, temperature

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str:
        r = self.client.chat.completions.create(
            model=self.model,
            max_completion_tokens=max_tokens or self.max_tokens,
            temperature=self.temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return (r.choices[0].message.content or "").strip()


class FakeLLM:
    """Extractive stand-in: returns the context sentence that best overlaps the question."""

    model = "fake-extractive"

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str:
        q = set(re.findall(r"[a-z0-9]+", user.split("Question:")[-1].lower()))
        best, best_n, best_score = "", 1, -1.0
        for m in re.finditer(r"\[(\d+)\][^\n]*\n(.*?)(?=\n\[\d+\]|\nQuestion:|\Z)", user, re.S):
            for sent in re.split(r"(?<=[.!?])\s+", m.group(2)):
                toks = set(re.findall(r"[a-z0-9]+", sent.lower()))
                sc = len(q & toks) / (len(toks) ** 0.5 + 1)
                if sc > best_score:
                    best, best_n, best_score = sent.strip(), int(m.group(1)), sc
        if not best:
            return "The provided papers do not contain enough information to answer this."
        return f"{best} [{best_n}]"


@lru_cache
def _llm(provider: str, model: str, akey: str | None, okey: str | None, mt: int, temp: float) -> LLM:
    if provider == "fake":
        return FakeLLM()
    if provider == "openai":
        return OpenAILLM(model, okey, mt, temp)
    return AnthropicLLM(model, akey, mt, temp)


def get_llm(settings: Settings | None = None) -> LLM:
    s = settings or get_settings()
    return _llm(s.llm_provider, s.llm_model, s.anthropic_api_key, s.openai_api_key,
                s.llm_max_tokens, s.llm_temperature)
