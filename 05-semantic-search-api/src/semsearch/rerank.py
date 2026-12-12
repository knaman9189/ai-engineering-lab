"""Second-stage rerankers. They only see the fused top-N candidates, so they can afford
to be slower and smarter than first-stage retrieval.

- `HeuristicReranker`: offline. Rewards query-term coverage, title matches and
  terms appearing close together, then blends with the first-stage score.
- `HTTPReranker`: any Cohere/Jina/Voyage-style `/rerank` endpoint
  ({"query", "documents"} -> {"results": [{"index", "relevance_score"}]}).
  If the call fails it falls back to first-stage order instead of failing the search.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from typing import Callable, Protocol

from .models import Document
from .text import tokenize

log = logging.getLogger(__name__)


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, candidates: list[tuple[Document, float]]) -> list[tuple[Document, float]]: ...


def _min_max(scores: list[float]) -> list[float]:
    lo, hi = min(scores), max(scores)
    return [1.0 if hi == lo else (s - lo) / (hi - lo) for s in scores]


class HeuristicReranker:
    name = "heuristic"

    def __init__(self, first_stage_weight: float = 0.4):
        self.w = first_stage_weight

    def _score(self, q_terms: list[str], doc: Document) -> float:
        if not q_terms:
            return 0.0
        body = tokenize(doc.text)
        title = set(tokenize(doc.title))
        body_set = set(body)
        uniq = set(q_terms)
        coverage = len(uniq & (body_set | title)) / len(uniq)
        title_hit = len(uniq & title) / len(uniq)
        # proximity: smallest window of body tokens containing >= 2 distinct query terms
        positions = [(i, t) for i, t in enumerate(body) if t in uniq]
        best = None
        for a in range(len(positions)):
            seen = {positions[a][1]}
            for b in range(a + 1, len(positions)):
                seen.add(positions[b][1])
                if len(seen) >= min(2, len(uniq)):
                    span = positions[b][0] - positions[a][0] + 1
                    best = span if best is None else min(best, span)
                    break
        proximity = 0.0 if best is None else 1.0 / (1.0 + (best - 2) / 4)
        return 0.55 * coverage + 0.30 * title_hit + 0.15 * proximity

    def rerank(self, query, candidates):
        if not candidates:
            return []
        q_terms = tokenize(query)
        first = _min_max([s for _, s in candidates])
        second = [self._score(q_terms, d) for d, _ in candidates]
        blended = [self.w * f + (1 - self.w) * s for f, s in zip(first, second)]
        ranked = sorted(zip(candidates, blended), key=lambda x: -x[1])
        return [(doc, score) for (doc, _), score in ranked]


class HTTPReranker:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 10.0,
        opener: Callable[..., object] = urllib.request.urlopen,
    ):
        self.url, self.model, self.api_key = base_url.rstrip("/") + "/rerank", model, api_key
        self.timeout, self._open = timeout, opener
        self.name = f"http:{model}"
        self.failures = 0

    def rerank(self, query, candidates):
        if not candidates:
            return []
        payload = {
            "model": self.model,
            "query": query,
            "documents": [f"{d.title}\n{d.text}" for d, _ in candidates],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.url, json.dumps(payload).encode(), headers, method="POST")
        try:
            with self._open(req, timeout=self.timeout) as resp:  # type: ignore[attr-defined]
                results = json.loads(resp.read())["results"]
            scored = [(candidates[r["index"]][0], float(r["relevance_score"])) for r in results]
            if len(scored) != len(candidates):
                raise ValueError("reranker dropped candidates")
            return sorted(scored, key=lambda x: -x[1])
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, TypeError, ValueError) as exc:
            # Degrade, don't fail: first-stage order is still a reasonable answer.
            self.failures += 1
            log.warning("reranker failed (%s); keeping first-stage order", exc)
            return list(candidates)
