"""Offline demo: index a help centre, run a few searches, show idempotent re-indexing and evals.

    python scripts/demo.py
"""

from __future__ import annotations

from pathlib import Path

from semsearch.cli import build_engine, load_corpus
from semsearch.evals import evaluate, format_report, load_qrels
from semsearch.models import SearchRequest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def show(engine, **req):
    res = engine.search(SearchRequest.from_dict(req))
    flt = f"  filters={req['filters']}" if req.get("filters") else ""
    print(f"\n> {req['query']!r}  mode={res['mode']} rerank={res['reranked']}{flt}")
    for h in res["hits"]:
        d = h["debug"]
        print(f"  {h['id']}  {h['score']:.3f}  {h['title']:<38} (bm25 #{d['keyword_rank']}, vector #{d['vector_rank']})")
    if not res["hits"]:
        print("  (no results)")


def main() -> None:
    engine = build_engine(env={})
    docs = load_corpus(EXAMPLES / "corpus.jsonl")
    print("index      :", engine.upsert(docs))
    print("re-index   :", engine.upsert(docs), "<- unchanged docs are not re-embedded")
    print("embeddings :", engine.embedder.stats)

    show(engine, query="E-4012", top_k=3)
    show(engine, query="reconcilation suggestions", top_k=3, mode="keyword", rerank=False)
    show(engine, query="reconcilation suggestions", top_k=3)
    show(engine, query="recent changes", top_k=3, filters=[
        {"field": "product", "op": "eq", "value": "banking"},
        {"field": "updated", "op": "gte", "value": "2026-06-01"},
    ])

    queries = load_qrels(EXAMPLES / "qrels.jsonl")
    print(f"\nRelevance eval: {len(queries)} labelled queries, {len(docs)} docs\n")
    report = evaluate(engine, queries)
    print(format_report(report))
    print("\nqueries every config missed:", sorted(set.intersection(*(set(r["misses"]) for r in report.values()))))


if __name__ == "__main__":
    main()
