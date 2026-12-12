# 05 - Semantic Search API

**Search that finds the right help article, product or document even when users type "reconcilation" or paste an error code, with filters that actually filter and a relevance score you can track in CI.**

## The problem

Most "AI search" projects start as "embed everything and do cosine similarity". It demos well, then real users show up:

- Someone searches `E-4012` and the vector search returns three *other* error-code articles that look similar.
- Someone misspells a word and keyword search returns nothing at all.
- A filter like "Enterprise plan, updated this quarter" is applied *after* the top 10 are picked, so the page comes back with two results, or none.
- Nobody can say whether last week's change to the embedding model made search better or worse.

This project is a small, dependency-free hybrid search service that handles those cases, and measures itself:

- **Keyword (BM25) + vector retrieval**, fused with **Reciprocal Rank Fusion** (no score calibration needed).
- **Metadata pre-filtering** (`eq`, `in`, `gte`, `lte`, list fields, date ranges) before ranking, the way pgvector `WHERE` clauses work.
- **Second-stage reranker** on the top candidates: offline heuristic, or any Cohere/Jina/Voyage-style `/rerank` endpoint. If the reranker fails, search still answers in first-stage order.
- **Idempotent ingestion**: each document has a content hash; re-sending unchanged documents costs zero embedding calls. Embedding usage and estimated cost are on `/healthz`.
- **Relevance evals** (Recall@5, MRR, nDCG@5, latency) across every configuration, with a test that fails CI if quality drops below today's numbers.
- A **JSON HTTP API** with strict validation, all-or-nothing batch writes, and 503s (not 500s) when the embedding provider is down.

## How it works

```
                      POST /documents (batch, validated, all-or-nothing)
                                   │
                         content hash changed? ──no──▶ skip (no embedding cost)
                                   │ yes
                  ┌────────────────┴─────────────────┐
                  ▼                                  ▼
            BM25 inverted index              embeddings (cached by text hash)
          (title weighted x2, codes            hashing (offline) | OpenAI-compatible
           kept whole + split)                         │
                  │                                    ▼
                  │                             vector store (cosine)
 POST /search     │                                    │
   │              │                                    │
   ├─ validate ───┤                                    │
   ├─ metadata filters ──▶ allowed doc ids ────────────┤
   │              ▼                                    ▼
   │        BM25 top-30                         vector top-30
   │              └──────────── RRF fusion ────────────┘
   │                                 │
   │                       reranker on top-30 (heuristic | HTTP /rerank, falls back on failure)
   │                                 │
   └──────────────────────────▶ top_k hits + snippet + per-hit debug ranks + took_ms
```

```
src/semsearch/
  models.py      Document / SearchRequest validation, filter semantics
  text.py        tokeniser (stopwords, light stemming, compound/code handling), snippets
  embeddings.py  HashingEmbedder (offline), OpenAI-compatible client with retries, cache + cost stats
  engine.py      BM25, vector search, RRF, pre-filtering, idempotent upsert, delete, snapshots
  rerank.py      HeuristicReranker, HTTPReranker with graceful fallback
  api.py         stdlib HTTP server; pure `handle()` function for tests
  evals.py       Recall@k, MRR, nDCG@k, per-config report
  cli.py         `semsearch serve` / `semsearch eval`
```

## Quick start

Python 3.10+. No API keys, no database, no dependencies.

```bash
cd 05-semantic-search-api
pip install -e ".[dev]"
pytest -q                     # 41 tests
python scripts/demo.py        # searches + relevance eval

semsearch serve --corpus examples/corpus.jsonl --snapshot index.json
curl -s localhost:8080/search -d '{"query": "card declined", "top_k": 3,
  "filters": [{"field": "plans", "op": "eq", "value": "pro"}]}'
```

`examples/corpus.jsonl` is a 28-article help centre for a fictional accounting app; `examples/qrels.jsonl` is 35 labelled queries (plain questions, typos, error codes, paraphrases, filtered queries).

### Switching to real providers

```bash
export EMBEDDINGS_PROVIDER=openai                       # default: hashing (offline)
export OPENAI_BASE_URL=https://api.openai.com/v1        # or Ollama/vLLM/Together/Azure, any /v1/embeddings
export OPENAI_API_KEY=sk-...
export EMBEDDINGS_MODEL=text-embedding-3-small
export EMBEDDINGS_PRICE_PER_1M=0.02                     # for the cost estimate on /healthz

export RERANK_PROVIDER=http                             # default: heuristic
export RERANK_BASE_URL=https://api.cohere.com/v2        # any {query, documents} -> {results:[{index, relevance_score}]}
export RERANK_API_KEY=...
export RERANK_MODEL=rerank-v3.5
```

The embedding client batches requests, retries 408/409/429/5xx and network errors with exponential backoff, does not retry 4xx auth errors, and checks the vector count and dimension of every response. A snapshot built with one embedding model refuses to load into an engine using another.

## Sample output

Real output of `python scripts/demo.py` (latency depends on the machine):

```
index      : {'created': 28, 'updated': 0, 'unchanged': 0}
re-index   : {'created': 0, 'updated': 0, 'unchanged': 28} <- unchanged docs are not re-embedded
embeddings : {'requests': 1, 'cache_hits': 0, 'embedded_texts': 28, 'est_tokens': 1240}

> 'E-4012'  mode=hybrid rerank=True
  kb-004  1.000  Error E-4012: SAML assertion expired   (bm25 #1, vector #1)
  kb-005  0.555  Error E-2201: card declined            (bm25 #3, vector #2)
  kb-017  0.555  Error E-3307: duplicate transaction    (bm25 #2, vector #3)

> 'reconcilation suggestions'  mode=keyword rerank=False
  (no results)

> 'reconcilation suggestions'  mode=hybrid rerank=True
  kb-016  0.400  Reconcile transactions                 (bm25 #None, vector #1)
  kb-015  0.379  Bank feed stopped syncing              (bm25 #None, vector #2)
  kb-022  0.359  Webhooks                               (bm25 #None, vector #3)

> 'recent changes'  mode=hybrid rerank=True  filters=[{'field': 'product', 'op': 'eq', 'value': 'banking'}, {'field': 'updated', 'op': 'gte', 'value': '2026-06-01'}]
  kb-015  0.400  Bank feed stopped syncing              (bm25 #None, vector #1)
  kb-017  0.000  Error E-3307: duplicate transaction    (bm25 #None, vector #2)

Relevance eval: 35 labelled queries, 28 docs

config              recall@5    MRR   nDCG@5  p50 ms  zero-hit queries
keyword (BM25)         0.914  0.943    0.918    0.02  2
vector                 0.957  0.971    0.955    0.47  1
hybrid (RRF)           0.957  0.971    0.956    0.42  1
hybrid + rerank        0.957  0.971    0.956    1.18  1

queries every config missed: ['stop paying for pro']
```

How to read it:

- Keyword search alone returns **nothing** for a misspelled query; hybrid puts the right article first. That is the difference between 0.914 and 0.957 recall here.
- The error code is the top hit in both indexes, and the debug ranks show *why* each hit is there, which is what you need when a client asks "why did this come up?".
- The filtered query only ever considers the 2 documents that pass the filter.
- Scores are relative within one result list (the reranker blends min-max normalised scores), not a global confidence.

## Honest trade-offs and limitations

- **The offline embedder is not semantic.** It hashes words and character trigrams, so it handles typos and word forms but has no idea that "stop paying" means "cancel". That is the one query every config misses. A real embedding model fixes this class of query; the eval tells you by how much.
- **On this small corpus the reranker adds nothing measurable** (same numbers with and without it) and costs latency. I left the numbers as they are. On a real corpus with a real cross-encoder it is usually the biggest single gain, and the eval table is how you check that before paying for it.
- **Hybrid matches vector-only here** because the hashing embedder also matches exact codes well. With a real semantic model, exact identifiers (SKUs, error codes, names) are where vector-only search tends to slip and BM25 earns its place.
- **In-memory, brute-force vector search.** Fine to tens of thousands of documents. Beyond that, use pgvector (HNSW) or a vector database; the engine's interface stays the same.
- **35 labelled queries is a smoke test, not a benchmark.** For a client I'd build the set from real search logs (zero-result and low-click queries first).
- No auth, no rate limiting, no chunking of long documents (they are rejected with a "chunk it first" error rather than silently truncated).

## What I'd add for production

- Postgres + pgvector storage (HNSW index, `tsvector` for BM25-style ranking) so filters, keyword and vector search run in one SQL query.
- Chunking with overlap and per-chunk metadata, and collapsing chunk hits back to one result per document.
- A real embedding model and cross-encoder reranker, chosen by running this eval on the client's own queries.
- Search analytics: log queries, zero-result rate and clicks, and turn them into new labelled queries every week.
- Query understanding: synonyms per domain, spell correction, and extracting filters from natural language ("enterprise invoices from June").
- API keys, per-tenant indexes and rate limits; tracing of embedding and rerank latency.

## Need this for your product?

I build search and RAG retrieval that users actually find things with, and evals that prove it.

**→ [namankaushik.me](https://namankaushik.me)**
