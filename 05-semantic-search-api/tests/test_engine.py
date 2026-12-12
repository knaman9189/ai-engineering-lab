import pytest

from semsearch.cli import build_engine, load_corpus
from semsearch.embeddings import cosine, HashingEmbedder
from semsearch.engine import rrf
from semsearch.evals import evaluate, load_qrels, ndcg_at_k, recall_at_k, reciprocal_rank
from semsearch.models import Document, SearchRequest


def search(engine, **kw):
    return engine.search(SearchRequest.from_dict(kw))


def ids(result):
    return [h["id"] for h in result["hits"]]


def test_exact_error_code_is_top_hit(engine):
    assert ids(search(engine, query="E-4012"))[0] == "kb-004"


def test_typo_is_rescued_by_vector_side(engine):
    assert ids(search(engine, query="reconcilation suggestions", mode="keyword")) == []
    assert ids(search(engine, query="reconcilation suggestions"))[0] == "kb-016"


def test_hashing_embedder_is_deterministic_and_typo_tolerant():
    e = HashingEmbedder(256)
    a, b, c = e.embed(["password reset", "pasword reset", "webhook signature"])
    assert e.embed(["password reset"])[0] == a
    assert cosine(a, b) > cosine(a, c)


def test_filters_are_applied_before_ranking(engine):
    res = search(engine, query="export", filters=[{"field": "product", "op": "eq", "value": "billing"}], top_k=10)
    assert res["filtered_pool"] == 6
    assert all(h["metadata"]["product"] == "billing" for h in res["hits"])


def test_date_range_filter(engine):
    res = search(engine, query="bank", filters=[{"field": "updated", "op": "gte", "value": "2026-07-01"}], top_k=10)
    assert ids(res) and all(h["metadata"]["updated"] >= "2026-07-01" for h in res["hits"])


def test_filter_with_no_matches_returns_empty_not_error(engine):
    res = search(engine, query="invoice", filters=[{"field": "product", "op": "eq", "value": "nope"}])
    assert res["hits"] == [] and res["filtered_pool"] == 0


def test_upsert_is_idempotent_and_skips_reembedding(examples):
    eng = build_engine(env={})
    docs = load_corpus(examples / "corpus.jsonl")
    assert eng.upsert(docs) == {"created": 28, "updated": 0, "unchanged": 0}
    embedded = eng.embedder.stats["embedded_texts"]
    assert eng.upsert(docs) == {"created": 0, "updated": 0, "unchanged": 28}
    assert eng.embedder.stats["embedded_texts"] == embedded
    changed = Document.from_dict({"id": "kb-001", "title": "Reset your password", "text": "New text about passkeys."})
    assert eng.upsert([changed]) == {"created": 0, "updated": 1, "unchanged": 0}
    assert ids(search(eng, query="passkeys"))[0] == "kb-001"


def test_delete_removes_from_both_indexes(engine):
    assert engine.delete("kb-004")
    assert "kb-004" not in ids(search(engine, query="E-4012 SAML assertion", top_k=10))
    assert "kb-004" not in ids(search(engine, query="E-4012", mode="keyword", top_k=10))
    assert not engine.delete("kb-004")


def test_snapshot_round_trip(engine, tmp_path):
    path = tmp_path / "index.json"
    engine.save(path)
    fresh = build_engine(env={})
    assert fresh.load(path) == 28
    assert fresh.embedder.stats["embedded_texts"] == 0  # loaded vectors, didn't re-embed
    assert ids(search(fresh, query="webhook signature")) == ids(search(engine, query="webhook signature"))


def test_snapshot_from_other_embedder_is_refused(engine, tmp_path):
    path = tmp_path / "index.json"
    engine.save(path)
    other = build_engine(env={"HASHING_DIM": "128"})
    with pytest.raises(ValueError, match="re-index"):
        other.load(path)


def test_rrf_rewards_agreement():
    fused = dict(rrf([[("a", 9), ("b", 5)], [("b", 0.9), ("c", 0.1)]]))
    assert fused["b"] > fused["a"] > fused["c"]


def test_metrics():
    rel = frozenset({"a", "b"})
    assert recall_at_k(["x", "a", "b"], rel, 2) == 0.5
    assert reciprocal_rank(["x", "a"], rel) == 0.5
    assert ndcg_at_k(["a", "b"], rel, 5) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "y"], rel, 5) == 0.0


def test_eval_quality_floor(engine, examples):
    """Regression gate: CI fails if a change makes retrieval worse than today's numbers."""
    report = evaluate(engine, load_qrels(examples / "qrels.jsonl"))
    assert report["hybrid + rerank"]["recall@5"] >= 0.95
    assert report["hybrid + rerank"]["mrr"] >= 0.95
    assert report["hybrid (RRF)"]["recall@5"] >= report["keyword (BM25)"]["recall@5"]
