# AI Engineering Lab

Small applied-AI projects, each readable in about 15 minutes and built the way I'd build it for a client:
- tested
- documented
- honest about trade-offs
- runnable offline without API keys

## Projects

| # | Project | What it shows |
|---|---|---|
| 03 | [llm-eval-ci](03-llm-eval-ci) | Regression tests for prompts and models: golden sets, rubric judge, cost tracking and a CI gate that blocks a PR when answers get worse |
| 05 | [semantic-search-api](05-semantic-search-api) | Hybrid keyword + vector search API with metadata filters, reranking, idempotent indexing and relevance evals (Recall@5, MRR, nDCG) gated in CI |
| 06 | [agent-guardrails](06-agent-guardrails) | Tool-using agent with a policy engine, human approvals, budgets, idempotent writes, a hash-chained audit log and prompt-injection defences, plus a red-team eval (harmful attacks 6/6 → 1/6) |

## Flagship projects

| Repo | What it does |
|---|---|
| [llm-cost-router](https://github.com/knaman9189/llm-cost-router) | Cuts LLM API spend with a cheap-to-premium model cascade, quality gates, caching and fallback |
| [production-rag-kit](https://github.com/knaman9189/production-rag-kit) | RAG that cites its sources, refuses when it doesn't know, and comes with an eval harness |
| [openapi-mcp-bridge](https://github.com/knaman9189/openapi-mcp-bridge) | Turns any OpenAPI spec into an MCP server so AI agents can use your API safely |
| [ai-document-extractor](https://github.com/knaman9189/ai-document-extractor) | Turns invoices into validated data, with accounting checks, a hallucination guard and a review queue |
| [ai-support-agent](https://github.com/knaman9189/ai-support-agent) | Support agent with triage, cited help-centre answers, guarded refund tools, PII redaction and human handoff |
| [lead-enrichment-pipeline](https://github.com/knaman9189/lead-enrichment-pipeline) | Dedupes and enriches lead lists with a cost-tiered cascade: free website data first, paid providers only for gaps |

## About

I'm Naman Kaushik, a backend and applied-AI engineer with 15 years of experience. I work on production RAG, LLM cost optimisation, AI agents and MCP integrations.

**→ [namankaushik.me](https://namankaushik.me)**
