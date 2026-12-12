import io
import json
import threading
import urllib.error
import urllib.request

import pytest

from semsearch.api import handle, make_server
from semsearch.embeddings import CachedEmbedder, EmbeddingError, OpenAICompatibleEmbedder, embedder_from_env
from semsearch.engine import SearchEngine
from semsearch.models import Document
from semsearch.rerank import HTTPReranker


def call(engine, method, path, payload=None):
    body = b"" if payload is None else (payload if isinstance(payload, bytes) else json.dumps(payload).encode())
    return handle(engine, method, path, body)


def test_search_endpoint(engine):
    status, body = call(engine, "POST", "/search", {"query": "download invoices pdf", "top_k": 3})
    assert status == 200 and body["hits"][0]["id"] == "kb-006" and len(body["hits"]) == 3
    assert {"keyword_rank", "vector_rank"} <= body["hits"][0]["debug"].keys()


def test_validation_errors_are_400_with_details(engine):
    status, body = call(engine, "POST", "/search", {"query": "", "top_k": 99})
    assert status == 400 and len(body["details"]) == 2
    assert call(engine, "POST", "/search", b"{not json")[0] == 400
    assert call(engine, "GET", "/nope")[0] == 404


def test_document_batch_is_all_or_nothing(engine):
    before = len(engine)
    status, body = call(engine, "POST", "/documents", {"documents": [{"id": "ok-1", "text": "fine"}, {"id": "", "text": ""}]})
    assert status == 400 and any("documents[1]" in d for d in body["details"])
    assert len(engine) == before


def test_document_upsert_and_delete(engine):
    status, body = call(engine, "POST", "/documents", {"documents": [{"id": "new-1", "title": "Payroll", "text": "Run payroll monthly."}]})
    assert (status, body["created"]) == (200, 1)
    assert call(engine, "DELETE", "/documents/new-1") == (204, None)
    assert call(engine, "DELETE", "/documents/new-1")[0] == 404


def test_healthz_reports_cost_stats(engine):
    status, body = call(engine, "GET", "/healthz")
    assert status == 200 and body["documents"] == 28 and body["embedding_stats"]["embedded_texts"] >= 28


class FlakyEmbedder:
    name, dim = "flaky", 4

    def embed(self, texts):
        raise EmbeddingError("upstream down")


def test_embedding_outage_is_503_not_500():
    eng = SearchEngine(CachedEmbedder(FlakyEmbedder()))
    status, body = call(eng, "POST", "/documents", {"documents": [{"id": "a", "text": "x"}]})
    assert status == 503 and "retry" in body["error"]


def test_real_http_server_round_trip(engine):
    server = make_server(engine, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/search"
        req = urllib.request.Request(url, json.dumps({"query": "E-2201"}).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert json.loads(resp.read())["hits"][0]["id"] == "kb-005"
    finally:
        server.shutdown()


# ---- provider plumbing (no network: fake `urlopen`) -------------------------------------
class FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def scripted_opener(script):
    calls = []

    def opener(req, timeout):
        calls.append(json.loads(req.data))
        step = script.pop(0)
        if isinstance(step, Exception):
            raise step
        return FakeResp(json.dumps(step).encode())

    opener.calls = calls
    return opener


def http_error(code):
    return urllib.error.HTTPError("u", code, "err", {}, None)


def test_openai_embedder_retries_then_succeeds():
    ok = {"data": [{"index": 1, "embedding": [0.0, 2.0]}, {"index": 0, "embedding": [3.0, 0.0]}]}
    opener = scripted_opener([http_error(429), http_error(503), ok])
    sleeps = []
    emb = OpenAICompatibleEmbedder("m", "http://x/v1", opener=opener, sleep=sleeps.append)
    assert emb.embed(["a", "b"]) == [[1.0, 0.0], [0.0, 1.0]]  # re-ordered by index, normalised
    assert sleeps == [0.5, 1.0] and len(opener.calls) == 3


def test_openai_embedder_does_not_retry_auth_errors():
    opener = scripted_opener([http_error(401)])
    emb = OpenAICompatibleEmbedder("m", "http://x/v1", opener=opener, sleep=lambda s: None)
    with pytest.raises(EmbeddingError, match="401"):
        emb.embed(["a"])
    assert len(opener.calls) == 1


def test_openai_embedder_rejects_malformed_response():
    opener = scripted_opener([{"data": [{"index": 0, "embedding": [1.0]}]}])
    with pytest.raises(EmbeddingError, match="wrong number"):
        OpenAICompatibleEmbedder("m", "http://x", opener=opener).embed(["a", "b"])


def test_embedder_from_env_switch():
    assert embedder_from_env({}).name.startswith("hashing")
    real = embedder_from_env({"EMBEDDINGS_PROVIDER": "openai", "EMBEDDINGS_MODEL": "nomic-embed-text"})
    assert real.name == "openai:nomic-embed-text" and real.price_per_1m_tokens == 0.02


def test_http_reranker_uses_scores_and_degrades_on_failure():
    docs = [(Document("a", "A", "alpha"), 0.9), (Document("b", "B", "beta"), 0.5)]
    good = HTTPReranker("http://x", "r", opener=scripted_opener([{"results": [{"index": 1, "relevance_score": 0.8}, {"index": 0, "relevance_score": 0.1}]}]))
    assert [d.id for d, _ in good.rerank("q", docs)] == ["b", "a"]
    bad = HTTPReranker("http://x", "r", opener=scripted_opener([urllib.error.URLError("down")]))
    assert [d.id for d, _ in bad.rerank("q", docs)] == ["a", "b"] and bad.failures == 1
