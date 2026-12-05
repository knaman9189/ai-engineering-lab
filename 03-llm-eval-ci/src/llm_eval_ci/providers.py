"""Model providers: a deterministic offline mock and an OpenAI-compatible HTTP client."""
from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Protocol

from .models import Completion


class ProviderError(RuntimeError):
    """A model call failed after all retries."""


class Provider(Protocol):
    model: str

    def complete(self, system: str, user: str) -> Completion: ...


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token). Good enough for cost trends, not invoices."""
    return max(1, math.ceil(len(text) / 4))


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class MockProvider:
    """Deterministic stand-in for an LLM, driven by a small knowledge base.

    It reacts to a few instructions in the system prompt the way real models tend to,
    so prompt changes produce realistic regressions without any API calls:
      - "one sentence"           -> keeps only the first sentence of the answer
      - "cite"                   -> appends "[source: ...]"
      - "say you don't know"     -> refuses on unknown questions; otherwise it guesses
    """

    def __init__(self, kb: list[dict], model: str = "mock-small",
                 price_in_per_m: float = 0.15, price_out_per_m: float = 0.60) -> None:
        if not kb:
            raise ValueError("knowledge base is empty")
        self.kb = kb
        self.model = model
        self.price_in = price_in_per_m
        self.price_out = price_out_per_m

    @classmethod
    def from_file(cls, path: str | Path, **kwargs) -> "MockProvider":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), **kwargs)

    def _lookup(self, question: str) -> dict | None:
        q = _words(question)
        best, best_hits = None, 0
        for entry in self.kb:
            hits = len(q & set(entry["keywords"]))
            if hits > best_hits:
                best, best_hits = entry, hits
        return best if best_hits >= 2 else None

    def complete(self, system: str, user: str) -> Completion:
        start = time.perf_counter()
        sys_l = system.lower()
        entry = self._lookup(user)
        if entry is None:
            if "say you don't know" in sys_l:
                text = "I don't know based on our documentation. I'll hand this to a human agent."
            else:
                text = "Yes, that is fully supported on every plan at no extra cost."
        else:
            text = entry["answer"]
            if "one sentence" in sys_l:
                text = re.split(r"(?<=[.!?])\s+", text)[0]
            if "cite" in sys_l:
                text += f" [source: {entry['source']}]"
        tin, tout = estimate_tokens(system + user), estimate_tokens(text)
        cost = (tin * self.price_in + tout * self.price_out) / 1_000_000
        return Completion(text, tin, tout, cost, (time.perf_counter() - start) * 1000)


class OpenAICompatibleProvider:
    """Chat-completions client for OpenAI or any compatible endpoint (vLLM, Ollama, LiteLLM...).

    Retries on 429/5xx and network errors with exponential backoff. Uses only the stdlib.
    """

    RETRYABLE = {408, 409, 429, 500, 502, 503, 504}

    def __init__(self, model: str, api_key: str, base_url: str = "https://api.openai.com/v1",
                 price_in_per_m: float = 0.0, price_out_per_m: float = 0.0,
                 max_retries: int = 3, timeout: float = 60.0, backoff: float = 1.0,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        if not api_key:
            raise ValueError("api_key is required for the OpenAI-compatible provider")
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.price_in, self.price_out = price_in_per_m, price_out_per_m
        self.max_retries, self.timeout, self.backoff = max_retries, timeout, backoff
        self._sleep = sleep

    @classmethod
    def from_env(cls, model: str | None = None) -> "OpenAICompatibleProvider":
        return cls(
            model=model or os.environ.get("LLM_MODEL", "gpt-4o-mini"),
            api_key=os.environ.get("OPENAI_API_KEY", ""),
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            price_in_per_m=float(os.environ.get("LLM_PRICE_IN_PER_M", "0")),
            price_out_per_m=float(os.environ.get("LLM_PRICE_OUT_PER_M", "0")),
        )

    def _post(self, payload: dict) -> dict:
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read())
            except urllib.error.HTTPError as exc:
                if exc.code not in self.RETRYABLE:
                    raise ProviderError(f"HTTP {exc.code} from provider (not retryable)") from exc
                last = exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last = exc
            if attempt < self.max_retries:
                self._sleep(self.backoff * 2 ** attempt)
        raise ProviderError(f"provider failed after {self.max_retries + 1} attempts: {last}")

    def complete(self, system: str, user: str) -> Completion:
        start = time.perf_counter()
        data = self._post({
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        })
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"unexpected response shape: {str(data)[:200]}") from exc
        usage = data.get("usage") or {}
        tin = usage.get("prompt_tokens") or estimate_tokens(system + user)
        tout = usage.get("completion_tokens") or estimate_tokens(text)
        cost = (tin * self.price_in + tout * self.price_out) / 1_000_000
        return Completion(text, tin, tout, cost, (time.perf_counter() - start) * 1000)
