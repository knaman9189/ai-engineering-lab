import pytest

from semsearch.models import Document, Filter, SearchRequest, ValidationError
from semsearch.text import tokenize


def test_document_validation_reports_every_problem():
    with pytest.raises(ValidationError) as exc:
        Document.from_dict({"id": "bad id!", "text": "  ", "metadata": {"x": {"nested": 1}}})
    assert len(exc.value.errors) == 3


def test_document_too_long_asks_for_chunking():
    with pytest.raises(ValidationError, match="chunk"):
        Document.from_dict({"id": "a", "text": "x" * 20_001})


def test_content_hash_changes_only_with_content():
    a = Document.from_dict({"id": "a", "title": "T", "text": "hello", "metadata": {"k": 1}})
    b = Document.from_dict({"id": "a", "title": "T", "text": "hello", "metadata": {"k": 1}})
    c = Document.from_dict({"id": "a", "title": "T", "text": "hello!", "metadata": {"k": 1}})
    assert a.content_hash == b.content_hash != c.content_hash


@pytest.mark.parametrize(
    "raw",
    [
        {"query": ""},
        {"query": "x" * 513},
        {"query": "ok", "top_k": 0},
        {"query": "ok", "top_k": True},
        {"query": "ok", "mode": "magic"},
        {"query": "ok", "rerank": "yes"},
        {"query": "ok", "filters": [{"field": "a", "op": "like", "value": 1}]},
        {"query": "ok", "filters": [{"field": "a", "op": "in", "value": "notalist"}]},
        {"query": "ok", "filters": "product=billing"},
        ["not", "an", "object"],
    ],
)
def test_search_request_rejects_bad_input(raw):
    with pytest.raises(ValidationError):
        SearchRequest.from_dict(raw)


def test_search_request_defaults():
    req = SearchRequest.from_dict({"query": "  invoices "})
    assert (req.query, req.top_k, req.mode, req.rerank, req.filters) == ("invoices", 5, "hybrid", True, ())


def test_filters_handle_lists_ranges_and_type_mismatch():
    meta = {"plans": ["pro", "enterprise"], "updated": "2026-06-01", "seats": 5}
    assert Filter("plans", "eq", "pro").matches(meta)
    assert Filter("plans", "in", ["free", "enterprise"]).matches(meta)
    assert not Filter("plans", "eq", "free").matches(meta)
    assert Filter("updated", "gte", "2026-05-01").matches(meta)
    assert not Filter("updated", "lte", "2026-05-01").matches(meta)
    assert not Filter("seats", "gte", "abc").matches(meta)  # mismatch -> no match, no crash
    assert not Filter("missing", "eq", 1).matches(meta)


def test_tokenize_keeps_codes_and_splits_compounds():
    toks = tokenize("Error E-4012 with two-factor invoices")
    assert "e-4012" in toks and "4012" in toks
    assert {"two-factor", "two", "factor", "invoice", "error"} <= set(toks)
    assert "with" not in toks
