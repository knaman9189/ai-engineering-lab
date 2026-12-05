"""Command line: `llm-eval run` and `llm-eval compare`.

Exit codes: 0 = ok / gate passed, 1 = gate failed, 2 = bad input or configuration.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .cache import ResponseCache
from .compare import Gate, compare, render_markdown
from .graders import HeuristicJudge, Judge, LLMJudge
from .models import RunResult, SuiteError, load_suite
from .providers import MockProvider, OpenAICompatibleProvider, Provider
from .runner import load_prompt, run_suite


def build_provider(args: argparse.Namespace) -> Provider:
    if args.provider == "mock":
        if not args.kb:
            raise ValueError("--kb is required with --provider mock")
        return MockProvider.from_file(args.kb)
    return OpenAICompatibleProvider.from_env(args.model)


def build_judge(name: str) -> Judge:
    if name == "heuristic":
        return HeuristicJudge()
    return LLMJudge(OpenAICompatibleProvider.from_env(os.environ.get("LLM_JUDGE_MODEL")))


def cmd_run(args: argparse.Namespace) -> int:
    cases = load_suite(args.suite)
    name, system = load_prompt(args.prompt)
    cache = ResponseCache(args.cache) if args.cache else None
    try:
        result = run_suite(cases, name, system, build_provider(args), build_judge(args.judge), cache)
    finally:
        if cache:
            cache.close()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(result.to_json(), encoding="utf-8")
    print(f"{name}: {result.passed}/{len(result.cases)} passed, mean score {result.mean_score:.2f}, "
          f"cost ${result.total_cost:.6f} -> {args.out}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    base = RunResult.from_json(Path(args.baseline).read_text(encoding="utf-8"))
    cand = RunResult.from_json(Path(args.candidate).read_text(encoding="utf-8"))
    gate = Gate(args.max_regressions, args.min_pass_rate, args.max_score_drop, args.max_cost_increase)
    cmp = compare(base, cand, gate)
    report = render_markdown(cmp)
    if args.markdown:
        Path(args.markdown).write_text(report, encoding="utf-8")
    print(report)
    return 0 if cmp.passed else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llm-eval", description="Prompt/model regression tests for CI")
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a golden set against one prompt")
    run.add_argument("--suite", required=True, help="golden set (.jsonl)")
    run.add_argument("--prompt", required=True, help="system prompt file")
    run.add_argument("--out", required=True, help="where to write results JSON")
    run.add_argument("--provider", choices=["mock", "openai"], default="mock")
    run.add_argument("--kb", help="knowledge base for the mock provider")
    run.add_argument("--model", help="model name for --provider openai (default $LLM_MODEL)")
    run.add_argument("--judge", choices=["heuristic", "llm"], default="heuristic")
    run.add_argument("--cache", help="SQLite response cache path (re-runs cost nothing)")
    run.set_defaults(func=cmd_run)

    cmp = sub.add_parser("compare", help="diff candidate vs baseline and apply the gate")
    cmp.add_argument("baseline")
    cmp.add_argument("candidate")
    cmp.add_argument("--markdown", help="also write the report to this file (for PR comments)")
    cmp.add_argument("--max-regressions", type=int, default=0)
    cmp.add_argument("--min-pass-rate", type=float, default=0.8)
    cmp.add_argument("--max-score-drop", type=float, default=0.25)
    cmp.add_argument("--max-cost-increase", type=float, default=20.0, help="percent")
    cmp.set_defaults(func=cmd_compare)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (SuiteError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
