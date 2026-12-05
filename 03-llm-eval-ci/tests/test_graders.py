import pytest

from llm_eval_ci import Case, HeuristicJudge, LLMJudge, run_checks
from llm_eval_ci.graders import JudgeError
from llm_eval_ci.models import Completion


def case(**checks):
    return Case(id="c", input="q", reference="Refunds within 30 days of purchase.", checks=checks)


def test_checks_pass_and_fail():
    c = case(must_include=["30 days"], must_not_include=["guarantee"], regex=r"\d+ days", max_words=10)
    assert run_checks(c, "Refunds within 30 days.") == []
    failures = run_checks(c, "We guarantee refunds, always, no matter what, forever and ever, really.")
    assert any("missing '30 days'" in f for f in failures)
    assert any("forbidden 'guarantee'" in f for f in failures)
    assert any("does not match" in f for f in failures)
    assert any("max 10" in f for f in failures)


def test_checks_are_case_insensitive():
    assert run_checks(case(must_include=["CSV"]), "export as csv") == []


def test_json_keys_check():
    c = case(json_keys=["amount", "currency"])
    assert run_checks(c, '{"amount": 1, "currency": "EUR"}') == []
    assert run_checks(c, '{"amount": 1}') == ["JSON missing keys ['currency']"]
    assert run_checks(c, "not json") == ["output is not valid JSON"]


def test_heuristic_judge_scores_by_reference_coverage():
    j = HeuristicJudge()
    assert j.grade(case(), "You get refunds within 30 days of purchase.").score == 5
    low = j.grade(case(), "Yes, that is fully supported.")
    assert low.score == 1 and "missing" in low.reason


class ScriptedProvider:
    model = "judge"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def complete(self, system, user):
        self.calls += 1
        return Completion(self.replies.pop(0), 10, 10, 0.0, 1.0)


def test_llm_judge_parses_json_with_surrounding_text():
    p = ScriptedProvider(['Sure! {"score": 4, "reason": "mostly right"}'])
    v = LLMJudge(p).grade(case(), "answer")
    assert (v.score, v.reason) == (4, "mostly right")


def test_llm_judge_retries_on_bad_output_then_succeeds():
    p = ScriptedProvider(["no json here", '{"score": 9}', '{"score": 2, "reason": "wrong"}'])
    assert LLMJudge(p, max_parse_retries=2).grade(case(), "x").score == 2
    assert p.calls == 3


def test_llm_judge_gives_up():
    p = ScriptedProvider(["nope", "nope"])
    with pytest.raises(JudgeError):
        LLMJudge(p, max_parse_retries=1).grade(case(), "x")


@pytest.mark.parametrize("bad", ['{"score": true}', '{"score": "5"}', '{"score": 0}'])
def test_llm_judge_rejects_invalid_scores(bad):
    with pytest.raises(JudgeError):
        LLMJudge.parse(bad)
