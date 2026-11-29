# Roadmap

Projects are built roughly in this order, chosen for client demand. Tick each one when it ships.

- [ ] 01 - ai-document-extractor: invoices/receipts/contracts (PDF or text) -> schema-validated JSON with per-field confidence and a human-review queue
- [ ] 02 - company-enrichment-agent: research a company from its domain with a cost-tiered multi-provider cascade, LLM-as-judge dedup and caching
- [ ] 03 - llm-eval-ci: prompt/model regression tests that run in CI (golden sets, LLM-as-judge rubric, diff report on PRs)
- [ ] 04 - support-triage-agent: classify, prioritise and route support tickets, then draft grounded replies from a help centre
- [ ] 05 - semantic-search-api: pgvector-style hybrid search API with reranking, filters and relevance evals
- [ ] 06 - agent-guardrails: tool-using agent with human-in-the-loop approvals, budgets, audit log and prompt-injection defences
- [ ] 07 - llm-observability-lite: tracing, cost and latency dashboards for LLM calls with zero infrastructure
- [ ] 08 - web-to-structured-data: crawl pages and extract structured records with LLMs, validation and dedup
- [ ] 09 - multi-tenant-rag: per-tenant and per-permission document access in RAG
- [ ] 10 - meeting-notes-to-actions: transcript -> decisions, action items and owners, with evals
