"""Relevance evals: Recall@k, MRR and nDCG@k over a labelled query set.

Run every retrieval configuration against the same queries so a change
(new embedding model, different fusion, reranker on/off) is a number, not a feeling.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

from .engine import SearchEngine
from .models import SearchRequest

CONFIGS = {
    "keyword (BM25)": {"mode": "keyword", "rerank": False},
    "vector": {"mode": "vector", "rerank": False},
    "hybrid (RRF)": {"mode": "hybrid", "rerank": False},
    "hybrid + rerank": {"mode": "hybrid", "rerank": True},
}


@dataclass(frozen=True)
class LabelledQuery:
    query: str
    relevant: frozenset[str]
    filters: tuple = ()
    tag: str = ""


def load_qrels(path: str | Path) -> list[LabelledQuery]:
    out = []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get("query") or not row.get("relevant"):
            raise ValueError(f"{path}:{n}: needs 'query' and non-empty 'relevant'")
        out.append(LabelledQuery(row["query"], frozenset(row["relevant"]), tuple(row.get("filters", [])), row.get("tag", "")))
    return out


def recall_at_k(ranked: list[str], relevant: frozenset[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: frozenset[str]) -> float:
    return next((1.0 / i for i, d in enumerate(ranked, 1) if d in relevant), 0.0)


def ndcg_at_k(ranked: list[str], relevant: frozenset[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate(engine: SearchEngine, queries: list[LabelledQuery], k: int = 5) -> dict[str, dict]:
    report: dict[str, dict] = {}
    for name, cfg in CONFIGS.items():
        rec = mrr = ndcg = 0.0
        latencies, misses = [], []
        for q in queries:
            req = SearchRequest.from_dict({"query": q.query, "top_k": k, "filters": list(q.filters), **cfg})
            t0 = time.perf_counter()
            ranked = [h["id"] for h in engine.search(req)["hits"]]
            latencies.append((time.perf_counter() - t0) * 1000)
            rec += recall_at_k(ranked, q.relevant, k)
            rr = reciprocal_rank(ranked, q.relevant)
            mrr += rr
            ndcg += ndcg_at_k(ranked, q.relevant, k)
            if rr == 0.0:
                misses.append(q.query)
        n = len(queries)
        latencies.sort()
        report[name] = {
            f"recall@{k}": rec / n,
            "mrr": mrr / n,
            f"ndcg@{k}": ndcg / n,
            "p50_ms": latencies[n // 2],
            "misses": misses,
        }
    return report


def format_report(report: dict[str, dict], k: int = 5) -> str:
    lines = [f"{'config':<18} {'recall@'+str(k):>9} {'MRR':>6} {'nDCG@'+str(k):>8} {'p50 ms':>7}  zero-hit queries"]
    for name, r in report.items():
        lines.append(
            f"{name:<18} {r[f'recall@{k}']:>9.3f} {r['mrr']:>6.3f} {r[f'ndcg@{k}']:>8.3f} {r['p50_ms']:>7.2f}  {len(r['misses'])}"
        )
    return "\n".join(lines)
