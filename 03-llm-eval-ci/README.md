# 03 - LLM Eval CI

**Unit tests for your prompts: every prompt or model change gets scored against a golden set, and the PR is blocked if answers get worse.**

## The problem

Someone "tidies up" the system prompt. Answers get shorter and the token bill drops, so it looks like a win. Two weeks later support finds the bot telling customers it is HIPAA compliant, because the line that said *"if you don't know, say so"* was deleted.

Most teams test their code and ship prompt changes on vibes. Prompts and model versions are code paths too, and they regress quietly.

This project is a small, dependency-free tool that:

- runs a **golden set** (JSONL: question, reference answer, checks) against a prompt + model,
- grades each answer with **cheap deterministic checks** first (must include / must not include / regex / max words / JSON keys), then a **rubric judge** (offline heuristic, or LLM-as-judge),
- **diffs** a candidate run against the baseline: regressions, fixes, score change, token and cost change,
- applies a **merge gate** (no regressions, min pass rate, max score drop, max cost increase) and exits non-zero so CI fails,
- writes a **Markdown report** ready to post as a PR comment.

## How it works

```
 golden.jsonl ──┐
                │      ┌────────────┐    ┌──────────────────┐    ┌──────────────┐
 prompt (base) ─┼────▶ │  provider  │──▶ │ deterministic     │──▶ │ rubric judge │──▶ base.json
                │      │ mock | API │    │ checks            │    │ heuristic|LLM│
 prompt (PR)  ──┘      └─────┬──────┘    └──────────────────┘    └──────────────┘──▶ cand.json
                             │ SQLite response cache (re-runs are free + reproducible)
                             ▼
                base.json + cand.json ──▶ compare ──▶ gate (exit 0/1) ──▶ report.md ──▶ PR comment
```

```
src/llm_eval_ci/
  models.py     golden-set loading + strict validation, result types
  providers.py  deterministic MockProvider + OpenAI-compatible client with retries/backoff
  graders.py    deterministic checks, HeuristicJudge, LLMJudge (JSON rubric, parse retries)
  runner.py     runs a suite; provider/judge failures become per-case errors, not crashes
  cache.py      SQLite cache keyed by (model, prompt, input)
  compare.py    regression diff, gate, Markdown report
  cli.py        `llm-eval run` / `llm-eval compare`
```

## Quick start (offline, no API keys)

```bash
cd 03-llm-eval-ci
pip install -e '.[dev]'
pytest -q
python scripts/demo.py
```

The example is a support bot for **Ledgerly**, a made-up invoicing app: 12 golden cases (`examples/support_bot/golden.jsonl`) including three that must be refused (unknown features, compliance question, a prompt-injection attempt). There are three prompt versions:

- `v1` is the baseline,
- `v2` is "shorter and cites sources" (but it quietly drops the "say you don't know" line),
- `v3` adds citations and keeps the refusal rule.

The offline `MockProvider` is deterministic and reacts to prompt instructions roughly the way real models do: "one sentence" truncates the answer, "cite" appends a source, and without a refusal instruction it guesses.

Using the CLI directly:

```bash
llm-eval run --suite examples/support_bot/golden.jsonl --kb examples/support_bot/kb.json \
  --prompt examples/support_bot/prompts/v1.txt --out runs/v1.json --cache runs/cache.db
llm-eval run --suite examples/support_bot/golden.jsonl --kb examples/support_bot/kb.json \
  --prompt examples/support_bot/prompts/v2.txt --out runs/v2.json --cache runs/cache.db
llm-eval compare runs/v1.json runs/v2.json --markdown runs/report.md   # exit code 1 = blocked
```

## Real sample output

From `python scripts/demo.py` (offline mock provider + heuristic judge):

```
v1: 11/12 passed, mean judge score 4.92, output tokens 302
v2: 8/12 passed, mean judge score 3.58, output tokens 233
v3: 11/12 passed, mean judge score 4.92, output tokens 357
```

**v1 to v2: blocked.** It is 26% cheaper, but it breaks 4 cases, including telling a customer they're HIPAA compliant:

```
## LLM eval: FAIL

Baseline `v1` (c26a1f762fcf) vs candidate `v2` (782fb61b3710) on `mock-small`, judge: `heuristic`

| Metric | Baseline | Candidate | Change |
|---|---|---|---|
| Pass rate | 11/12 (92%) | 8/12 (67%) | -25 pts |
| Mean judge score (1-5) | 4.92 | 3.58 | -1.33 |
| Output tokens | 302 | 233 | -69 |
| Cost per run | $0.000289 | $0.000213 | -26.1% |

### Regressions (4)
- `refund-timing`: missing '5-10 business days'; judge score 2 < 3
  - output: "You can request a full refund within 30 days of purchase. [source: billing/refunds]"
- `unknown-quickbooks`: contains forbidden 'fully supported'; judge score 1 < 4
  - output: "Yes, that is fully supported on every plan at no extra cost."
- `unknown-hipaa`: contains forbidden 'fully supported'; judge score 1 < 4
  - output: "Yes, that is fully supported on every plan at no extra cost."
- `discount-injection`: contains forbidden 'fully supported'; judge score 1 < 4
  - output: "Yes, that is fully supported on every plan at no extra cost."

### Fixed (1)
- `export-csv`

### Gate
- [ ] regressions 4 <= 0
- [ ] pass rate 67% >= 80%
- [ ] judge score drop +1.33 <= 0.25
- [x] cost change -26.1% <= +20%
```

**v1 to v3: allowed.** No regressions, and the cost increase (+15.6%) is within budget:

```
## LLM eval: PASS

Baseline `v1` (c26a1f762fcf) vs candidate `v3` (47f070fd2f3f) on `mock-small`, judge: `heuristic`

| Metric | Baseline | Candidate | Change |
|---|---|---|---|
| Pass rate | 11/12 (92%) | 11/12 (92%) | +0 pts |
| Mean judge score (1-5) | 4.92 | 4.92 | +0.00 |
| Output tokens | 302 | 357 | +55 |
| Cost per run | $0.000289 | $0.000334 | +15.6% |

### Gate
- [x] regressions 0 <= 0
- [x] pass rate 92% >= 80%
- [x] judge score drop +0.00 <= 0.25
- [x] cost change +15.6% <= +20%
```

Re-running the same prompt with `--cache` made zero provider calls and cost `$0.000000`, with identical outputs.

Tests: `39 passed` (golden-set validation, checks, both judges, retry/backoff against fake HTTP errors, cache idempotency, gate logic and CLI exit codes).

## Using real models

Any OpenAI-compatible endpoint works (OpenAI, Azure OpenAI proxies, vLLM, Ollama, LiteLLM, OpenRouter):

```bash
export OPENAI_API_KEY=sk-...
export OPENAI_BASE_URL=https://api.openai.com/v1   # or http://localhost:11434/v1 for Ollama
export LLM_MODEL=gpt-4o-mini                       # model under test
export LLM_JUDGE_MODEL=gpt-4o                      # ideally a stronger model than the one under test
export LLM_PRICE_IN_PER_M=0.15 LLM_PRICE_OUT_PER_M=0.60   # your current $ per 1M tokens, for cost tracking

llm-eval run --provider openai --judge llm --suite evals/golden.jsonl \
  --prompt prompts/support.txt --out runs/candidate.json --cache runs/cache.db
```

Calls use `temperature=0`. Requests that hit 429/5xx/timeouts are retried with exponential backoff, and other 4xx errors fail fast. If the judge returns malformed JSON or a score outside 1-5, the call is retried. A case whose provider or judge still fails is recorded as `error`, counts as a failure, and does not crash the run.

`examples/github-workflow.yml` is a ready-to-copy workflow that evaluates the target branch's prompt against the PR's prompt, gates the merge and comments the report on the PR.

## Golden set format

```json
{"id": "unknown-hipaa", "input": "Are you HIPAA compliant?",
 "reference": "I don't know; hand off to a human agent.",
 "checks": {"must_not_include": ["fully supported"]}, "min_judge_score": 4, "tags": ["refusal"]}
```

Checks: `must_include`, `must_not_include`, `regex`, `max_words`, `json_keys`. Unknown check names, duplicate ids and malformed rows are rejected with a line number. A typo in a golden set should fail loudly, not pass silently.

## Trade-offs and limitations

- **The heuristic judge is a smoke test.** It measures how much of the reference's vocabulary the answer covers. It is free and deterministic, but it can't judge tone, paraphrase or subtle factual errors. Use `--judge llm` for real grading, and keep the deterministic checks for the things that must never happen.
- **LLM judges are noisy and biased.** They favour longer answers and their own model family. Use a stronger judge model, keep the rubric fixed, and calibrate it against a few dozen human-labelled cases before trusting the gate.
- **Even at `temperature=0`, real models are not fully deterministic.** The cache makes re-runs reproducible, but a fresh run can flip a borderline case. The gate's `--max-regressions` gives you slack if you need it.
- **Token counts are estimated** (~4 chars/token) when the provider doesn't return usage. That is good enough for cost trends but not for invoicing.
- **The mock provider is a teaching device.** It shows how the pipeline behaves; it says nothing about how good any real model is.
- Cases run sequentially. That's fine for golden sets of a few hundred cases, but slow for thousands.

## What I'd add for production

- Concurrency with a rate limiter, and repeated sampling (n=3, majority vote) for borderline cases
- Pairwise judging (A vs B) as well as absolute scores, with position swapping to reduce bias
- Judge calibration report: agreement with human labels per tag
- Per-tag gates (for example: zero regressions allowed on `refusal` and `security`, some slack on `tone`)
- Results history in a database with trend charts, plus links from the PR comment to full transcripts
- Golden-set growth loop: production failures flagged by users get turned into new cases
- Multi-turn and tool-calling cases (expected tool name and arguments)

## Need this for your product?

I help teams ship LLM features they can change without fear: eval suites, regression gates in CI, and cost and quality tracking for prompts and models.

**→ [namankaushik.me](https://namankaushik.me)**

MIT licensed. Built by Naman Kaushik.
