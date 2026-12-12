"""The search engine: BM25 keyword index + vector index, fused with Reciprocal Rank Fusion.

Query flow:
    filters -> allowed doc ids
    keyword (BM25) top-N  ┐
                          ├─ RRF fusion -> top-N candidates -> reranker -> top_k
    vector (cosine) top-N ┘

Filters are applied *before* ranking (pre-filtering), so a narrow filter never
returns fewer than top_k results just because the matches ranked low globally.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

from .embeddings import CachedEmbedder, Vector, cosine
from .models import Document, SearchHit, SearchRequest
from .rerank import Reranker
from .text import snippet, tokenize

RRF_K = 60


class BM25:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf: dict[str, Counter] = {}
        self.df: Counter = Counter()
        self.postings: dict[str, set[str]] = defaultdict(set)
        self.lengths: dict[str, int] = {}

    def add(self, doc_id: str, tokens: list[str]) -> None:
        self.remove(doc_id)
        tf = Counter(tokens)
        self.tf[doc_id], self.lengths[doc_id] = tf, len(tokens)
        for term in tf:
            self.df[term] += 1
            self.postings[term].add(doc_id)

    def remove(self, doc_id: str) -> None:
        tf = self.tf.pop(doc_id, None)
        if tf is None:
            return
        self.lengths.pop(doc_id, None)
        for term in tf:
            self.df[term] -= 1
            self.postings[term].discard(doc_id)
            if self.df[term] <= 0:
                del self.df[term]
                del self.postings[term]

    def search(self, terms: list[str], allowed: set[str] | None, limit: int) -> list[tuple[str, float]]:
        n = len(self.tf)
        if not n:
            return []
        avg_len = sum(self.lengths.values()) / n
        scores: dict[str, float] = defaultdict(float)
        for term in set(terms):
            df = self.df.get(term, 0)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for doc_id in self.postings[term]:
                if allowed is not None and doc_id not in allowed:
                    continue
                f = self.tf[doc_id][term]
                norm = self.k1 * (1 - self.b + self.b * self.lengths[doc_id] / avg_len)
                scores[doc_id] += idf * f * (self.k1 + 1) / (f + norm)
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:limit]


def rrf(rankings: list[list[tuple[str, float]]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: uses ranks only, so BM25 and cosine scores never need calibrating."""
    fused: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            fused[doc_id] += 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))


class SearchEngine:
    def __init__(self, embedder: CachedEmbedder, reranker: Reranker | None = None, candidate_pool: int = 30):
        self.embedder, self.reranker, self.candidate_pool = embedder, reranker, candidate_pool
        self.docs: dict[str, Document] = {}
        self.hashes: dict[str, str] = {}
        self.vectors: dict[str, Vector] = {}
        self.bm25 = BM25()
        self._lock = threading.RLock()

    def __len__(self) -> int:
        return len(self.docs)

    # ---- writes -------------------------------------------------------------------
    def upsert(self, docs: list[Document]) -> dict[str, int]:
        """Idempotent: unchanged documents (same content hash) are skipped, not re-embedded."""
        seen: dict[str, Document] = {d.id: d for d in docs}  # last write wins within a batch
        changed = [d for d in seen.values() if self.hashes.get(d.id) != d.content_hash]
        vectors = self.embedder.embed([f"{d.title}\n{d.text}" for d in changed]) if changed else []
        with self._lock:
            created = 0
            for doc, vec in zip(changed, vectors):
                created += doc.id not in self.docs
                self.docs[doc.id], self.hashes[doc.id], self.vectors[doc.id] = doc, doc.content_hash, vec
                self.bm25.add(doc.id, tokenize(doc.title) * 2 + tokenize(doc.text))  # title counts double
        return {"created": created, "updated": len(changed) - created, "unchanged": len(seen) - len(changed)}

    def delete(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id not in self.docs:
                return False
            for store in (self.docs, self.hashes, self.vectors):
                store.pop(doc_id, None)
            self.bm25.remove(doc_id)
            return True

    # ---- reads --------------------------------------------------------------------
    def _allowed(self, req: SearchRequest) -> set[str] | None:
        if not req.filters:
            return None
        return {i for i, d in self.docs.items() if all(f.matches(d.metadata) for f in req.filters)}

    def _vector_search(self, query: str, allowed: set[str] | None, limit: int) -> list[tuple[str, float]]:
        qvec = self.embedder.embed([query])[0]
        ids = self.vectors.keys() if allowed is None else allowed
        scored = [(i, cosine(qvec, self.vectors[i])) for i in ids]
        return sorted(scored, key=lambda x: (-x[1], x[0]))[:limit]

    def search(self, req: SearchRequest) -> dict:
        t0 = time.perf_counter()
        with self._lock:
            allowed = self._allowed(req)
            pool = max(self.candidate_pool, req.top_k)
            terms = tokenize(req.query)
            keyword = self.bm25.search(terms, allowed, pool) if req.mode != "vector" else []
            vector = self._vector_search(req.query, allowed, pool) if req.mode != "keyword" else []
            if req.mode == "hybrid":
                fused = rrf([keyword, vector])[:pool]
            else:
                fused = keyword or vector
            candidates = [(self.docs[i], s) for i, s in fused]
            kw_rank = {i: r for r, (i, _) in enumerate(keyword, 1)}
            vec_rank = {i: r for r, (i, _) in enumerate(vector, 1)}
        reranked = False
        if req.rerank and self.reranker and len(candidates) > 1:
            candidates = self.reranker.rerank(req.query, candidates)
            reranked = True
        hits = [
            SearchHit(
                id=d.id,
                title=d.title,
                score=s,
                snippet=snippet(d.text, set(terms)),
                metadata=d.metadata,
                debug={"keyword_rank": kw_rank.get(d.id), "vector_rank": vec_rank.get(d.id)},
            )
            for d, s in candidates[: req.top_k]
        ]
        return {
            "query": req.query,
            "mode": req.mode,
            "reranked": reranked,
            "filtered_pool": None if allowed is None else len(allowed),
            "took_ms": round((time.perf_counter() - t0) * 1000, 2),
            "hits": [h.to_dict() for h in hits],
        }

    # ---- persistence --------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        """Snapshot docs + vectors so a restart doesn't pay to re-embed. Atomic replace."""
        path = Path(path)
        with self._lock:
            data = {
                "embedder": self.embedder.name,
                "docs": [
                    {"id": d.id, "title": d.title, "text": d.text, "metadata": d.metadata, "vector": self.vectors[d.id]}
                    for d in self.docs.values()
                ],
            }
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(path)

    def load(self, path: str | Path) -> int:
        data = json.loads(Path(path).read_text())
        if data.get("embedder") != self.embedder.name:
            raise ValueError(
                f"snapshot was built with {data.get('embedder')!r}, engine uses {self.embedder.name!r}; re-index instead"
            )
        with self._lock:
            for raw in data["docs"]:
                doc = Document.from_dict(raw)
                self.docs[doc.id], self.hashes[doc.id] = doc, doc.content_hash
                self.vectors[doc.id] = raw["vector"]
                self.bm25.add(doc.id, tokenize(doc.title) * 2 + tokenize(doc.text))
        return len(data["docs"])
