"""Embedding providers.

- `HashingEmbedder`: deterministic, offline, no keys. Feature-hashes word stems and
  character trigrams, so it tolerates typos and word forms ("pasword", "invoicing")
  but knows nothing about synonyms. It stands in for a real model in tests and demos.
- `OpenAICompatibleEmbedder`: any `/v1/embeddings` endpoint (OpenAI, Azure, Together,
  Ollama, vLLM, LM Studio...). Batches, retries with backoff, validates the response.
- `CachedEmbedder`: content-addressed cache + usage accounting, so re-indexing
  unchanged text costs nothing and you can see what indexing did cost.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.request
from typing import Callable, Protocol

from .text import char_ngrams, tokenize

Vector = list[float]


class EmbeddingError(RuntimeError):
    pass


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> list[Vector]: ...


def normalize(vec: Vector) -> Vector:
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm else vec


def cosine(a: Vector, b: Vector) -> float:
    """Vectors are stored normalised, so cosine is a dot product."""
    return sum(x * y for x, y in zip(a, b))


class HashingEmbedder:
    def __init__(self, dim: int = 512):
        if dim < 16:
            raise ValueError("dim must be >= 16")
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "big")
        return h % self.dim, (1.0 if (h >> 63) & 1 else -1.0)

    def embed(self, texts: list[str]) -> list[Vector]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for tok in tokenize(text):
                idx, sign = self._bucket("w:" + tok)
                vec[idx] += 2.0 * sign
                for gram in char_ngrams(tok):
                    idx, sign = self._bucket("c:" + gram)
                    vec[idx] += 0.5 * sign
            out.append(normalize(vec))
        return out


class OpenAICompatibleEmbedder:
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        dim: int = 0,
        batch_size: int = 64,
        max_retries: int = 4,
        timeout: float = 30.0,
        sleep: Callable[[float], None] = time.sleep,
        opener: Callable[..., object] = urllib.request.urlopen,
    ):
        self.model, self.base_url = model, base_url.rstrip("/")
        self.api_key, self.dim, self.batch_size = api_key, dim, batch_size
        self.max_retries, self.timeout = max_retries, timeout
        self._sleep, self._open = sleep, opener
        self.name = f"openai:{model}"

    def _post(self, payload: dict) -> dict:
        body = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(f"{self.base_url}/embeddings", body, headers, method="POST")
            try:
                with self._open(req, timeout=self.timeout) as resp:  # type: ignore[attr-defined]
                    return json.loads(resp.read())
            except urllib.error.HTTPError as exc:
                last = exc
                if exc.code not in (408, 409, 429) and exc.code < 500:
                    raise EmbeddingError(f"embeddings request rejected: HTTP {exc.code}") from exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last = exc
            if attempt < self.max_retries:
                self._sleep(min(8.0, 0.5 * 2**attempt))
        raise EmbeddingError(f"embeddings failed after {self.max_retries + 1} attempts: {last}")

    def embed(self, texts: list[str]) -> list[Vector]:
        vectors: list[Vector] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            data = self._post({"model": self.model, "input": batch}).get("data")
            if not isinstance(data, list) or len(data) != len(batch):
                raise EmbeddingError("embeddings response has the wrong number of vectors")
            for item in sorted(data, key=lambda d: d.get("index", 0)):
                vec = item.get("embedding")
                if not isinstance(vec, list) or not vec:
                    raise EmbeddingError("embeddings response item has no vector")
                if self.dim and len(vec) != self.dim:
                    raise EmbeddingError(f"expected dim {self.dim}, got {len(vec)}")
                self.dim = self.dim or len(vec)
                vectors.append(normalize([float(x) for x in vec]))
        return vectors


class CachedEmbedder:
    """Wraps any embedder with a content-addressed cache and token accounting."""

    def __init__(self, inner: Embedder, price_per_1m_tokens: float = 0.0):
        self.inner = inner
        self.price_per_1m_tokens = price_per_1m_tokens
        self._cache: dict[str, Vector] = {}
        self.stats = {"requests": 0, "cache_hits": 0, "embedded_texts": 0, "est_tokens": 0}

    @property
    def name(self) -> str:
        return self.inner.name

    @property
    def dim(self) -> int:
        return self.inner.dim

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.inner.name}\x1f{text}".encode()).hexdigest()

    def embed(self, texts: list[str]) -> list[Vector]:
        self.stats["requests"] += 1
        keys = [self._key(t) for t in texts]
        missing = [t for t, k in dict(zip(texts, keys)).items() if k not in self._cache]
        self.stats["cache_hits"] += len(texts) - len(missing)
        if missing:
            for text, vec in zip(missing, self.inner.embed(missing)):
                self._cache[self._key(text)] = vec
            self.stats["embedded_texts"] += len(missing)
            self.stats["est_tokens"] += sum(max(1, len(t) // 4) for t in missing)
        return [self._cache[k] for k in keys]

    @property
    def est_cost_usd(self) -> float:
        return self.stats["est_tokens"] / 1_000_000 * self.price_per_1m_tokens


def embedder_from_env(env: dict[str, str] | None = None) -> CachedEmbedder:
    """`EMBEDDINGS_PROVIDER=openai` switches to a real model; anything else stays offline."""
    env = dict(os.environ) if env is None else env
    if env.get("EMBEDDINGS_PROVIDER", "hashing").lower() == "openai":
        inner: Embedder = OpenAICompatibleEmbedder(
            model=env.get("EMBEDDINGS_MODEL", "text-embedding-3-small"),
            base_url=env.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            api_key=env.get("OPENAI_API_KEY"),
        )
        price = float(env.get("EMBEDDINGS_PRICE_PER_1M", "0.02"))
    else:
        inner, price = HashingEmbedder(int(env.get("HASHING_DIM", "512"))), 0.0
    return CachedEmbedder(inner, price_per_1m_tokens=price)
