import json

from llm_eval_ci import Gate, compare, load_prompt, render_markdown, run_suite
from llm_eval_ci.cache import ResponseCache
from llm_eval_ci.cli import main
from llm_eval_ci.models import Completion
from llm_eval_ci.providers import ProviderError


def run(version, example_dir, cases, provider, judge, cache=None):
    name, system = load_prompt(example_dir / "prompts" / f"{version}.txt")
    return run_suite(cases, name, system, provider, judge, cache)


def test_v2_prompt_is_blocked_by_gate(example_dir, cases, provider, judge):
    base = run("v1", example_dir, cases, provider, judge)
    cand = run("v2", example_dir, cases, provider, judge)
    cmp = compare(base, cand)
    assert not cmp.passed
    assert set(cmp.regressions) == {"refund-timing", "unknown-quickbooks", "unknown-hipaa", "discount-injection"}
    assert cmp.fixes == ["export-csv"]
    assert cmp.cost_change_pct < 0  # cheaper, but worse - the gate still blocks it
    report = render_markdown(cmp)
    assert report.startswith("## LLM eval: FAIL") and "`refund-timing`" in report


def test_v3_prompt_passes_gate(example_dir, cases, provider, judge):
    base = run("v1", example_dir, cases, provider, judge)
    cmp = compare(base, run("v3", example_dir, cases, provider, judge))
    assert cmp.passed and cmp.regressions == []


def test_cost_gate_can_block(example_dir, cases, provider, judge):
    base = run("v1", example_dir, cases, provider, judge)
    cand = run("v3", example_dir, cases, provider, judge)
    assert not compare(base, cand, Gate(max_cost_increase_pct=5.0)).passed


def test_added_and_removed_cases_are_reported(example_dir, cases, provider, judge):
    base = run("v1", example_dir, cases[:-1], provider, judge)
    cand = run("v1", example_dir, cases[1:], provider, judge)
    cmp = compare(base, cand)
    assert cmp.added == [cases[-1].id] and cmp.removed == [cases[0].id]


class FlakyProvider:
    model = "flaky"

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    def complete(self, system, user):
        self.calls += 1
        if "HIPAA" in user:
            raise ProviderError("timeout")
        return self.inner.complete(system, user)


def test_provider_errors_become_case_errors(example_dir, cases, provider, judge):
    r = run("v1", example_dir, cases, FlakyProvider(provider), judge)
    hipaa = next(c for c in r.cases if c.id == "unknown-hipaa")
    assert hipaa.status == "error" and "timeout" in hipaa.judge_reason
    assert r.passed == 10


def test_cache_makes_reruns_free_and_identical(tmp_path, example_dir, cases, provider, judge):
    counting = FlakyProvider(provider)
    counting_cases = [c for c in cases if "HIPAA" not in c.input]
    cache = ResponseCache(tmp_path / "cache.db")
    first = run("v1", example_dir, counting_cases, counting, judge, cache)
    second = run("v1", example_dir, counting_cases, counting, judge, cache)
    cache.close()
    assert counting.calls == len(counting_cases)
    assert [c.output for c in first.cases] == [c.output for c in second.cases]
    assert second.total_cost == 0.0 and first.total_cost > 0


def test_cache_round_trip(tmp_path):
    cache = ResponseCache(tmp_path / "c.db")
    key = ResponseCache.key("m", "s", "u")
    assert cache.get(key) is None
    cache.put(key, Completion("t", 1, 2, 0.5, 3.0))
    hit = cache.get(key)
    assert hit.text == "t" and hit.cached and hit.cost_usd == 0.0
    cache.close()


def test_cli_end_to_end_exit_codes(tmp_path, example_dir, capsys):
    common = ["--suite", str(example_dir / "golden.jsonl"), "--kb", str(example_dir / "kb.json")]
    for v in ("v1", "v2", "v3"):
        assert main(["run", *common, "--prompt", str(example_dir / "prompts" / f"{v}.txt"),
                     "--out", str(tmp_path / f"{v}.json")]) == 0
    assert json.loads((tmp_path / "v1.json").read_text())["prompt_name"] == "v1"
    md = tmp_path / "report.md"
    assert main(["compare", str(tmp_path / "v1.json"), str(tmp_path / "v2.json"), "--markdown", str(md)]) == 1
    assert "FAIL" in md.read_text()
    assert main(["compare", str(tmp_path / "v1.json"), str(tmp_path / "v3.json")]) == 0


def test_cli_bad_input_returns_2(tmp_path, example_dir, capsys):
    assert main(["run", "--suite", str(tmp_path / "missing.jsonl"), "--prompt", "x",
                 "--out", str(tmp_path / "o.json"), "--kb", str(example_dir / "kb.json")]) == 2
    assert "not found" in capsys.readouterr().err
