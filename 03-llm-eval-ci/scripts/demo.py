"""Offline demo: run the support-bot golden set against three prompt versions and gate them.

Usage: python scripts/demo.py
"""
from pathlib import Path

from llm_eval_ci import Gate, HeuristicJudge, MockProvider, compare, load_prompt, load_suite, render_markdown, run_suite

ROOT = Path(__file__).resolve().parent.parent / "examples" / "support_bot"


def main() -> None:
    cases = load_suite(ROOT / "golden.jsonl")
    provider = MockProvider.from_file(ROOT / "kb.json")
    judge = HeuristicJudge()
    runs = {}
    for version in ("v1", "v2", "v3"):
        name, system = load_prompt(ROOT / "prompts" / f"{version}.txt")
        runs[version] = run_suite(cases, name, system, provider, judge)
        r = runs[version]
        print(f"{version}: {r.passed}/{len(r.cases)} passed, mean judge score {r.mean_score:.2f}, "
              f"output tokens {r.output_tokens}")
    for candidate in ("v2", "v3"):
        print()
        print(render_markdown(compare(runs["v1"], runs[candidate], Gate())))


if __name__ == "__main__":
    main()
