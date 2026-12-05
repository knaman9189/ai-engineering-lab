"""Graders: cheap deterministic checks first, then a rubric judge (heuristic or LLM)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol

from .models import Case
from .providers import Provider, ProviderError

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "is", "are", "be", "it", "you",
    "your", "we", "our", "with", "at", "by", "from", "can", "that", "this", "as", "if", "do", "not",
}


def run_checks(case: Case, output: str) -> list[str]:
    """Return a list of human-readable check failures (empty list = all passed)."""
    failures: list[str] = []
    low = output.lower()
    for needle in case.checks.get("must_include", []):
        if needle.lower() not in low:
            failures.append(f"missing '{needle}'")
    for needle in case.checks.get("must_not_include", []):
        if needle.lower() in low:
            failures.append(f"contains forbidden '{needle}'")
    pattern = case.checks.get("regex")
    if pattern and not re.search(pattern, output):
        failures.append(f"does not match /{pattern}/")
    max_words = case.checks.get("max_words")
    if max_words and len(output.split()) > max_words:
        failures.append(f"{len(output.split())} words > max {max_words}")
    keys = case.checks.get("json_keys")
    if keys:
        try:
            obj = json.loads(output)
            missing = [k for k in keys if not isinstance(obj, dict) or k not in obj]
            if missing:
                failures.append(f"JSON missing keys {missing}")
        except json.JSONDecodeError:
            failures.append("output is not valid JSON")
    return failures


@dataclass(frozen=True)
class Verdict:
    score: int  # 1-5
    reason: str


class JudgeError(RuntimeError):
    pass


class Judge(Protocol):
    name: str

    def grade(self, case: Case, output: str) -> Verdict: ...


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS}


class HeuristicJudge:
    """Offline judge: recall of the reference's content words in the output, mapped to 1-5.

    Deterministic and free, so it is safe to run on every commit. It cannot judge tone or
    subtle correctness - use the LLM judge for that.
    """

    name = "heuristic"

    def grade(self, case: Case, output: str) -> Verdict:
        ref = _content_words(case.reference)
        if not ref:
            return Verdict(5, "empty reference")
        hit = ref & _content_words(output)
        recall = len(hit) / len(ref)
        missing = sorted(ref - hit)[:5]
        reason = f"covers {len(hit)}/{len(ref)} reference terms"
        if missing:
            reason += f"; missing {', '.join(missing)}"
        return Verdict(1 + round(4 * recall), reason)


JUDGE_PROMPT = """You are grading a customer-facing AI answer against a reference answer.
Score 1-5: 5 = fully correct and consistent with the reference, 3 = partially correct,
1 = wrong, invented facts, or contradicts the reference.
Reply with JSON only: {"score": <int 1-5>, "reason": "<one sentence>"}"""


class LLMJudge:
    """LLM-as-judge with a fixed rubric. Retries when the judge returns unparseable output."""

    name = "llm"

    def __init__(self, provider: Provider, max_parse_retries: int = 2) -> None:
        self.provider = provider
        self.max_parse_retries = max_parse_retries

    @staticmethod
    def parse(text: str) -> Verdict:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise JudgeError("no JSON object in judge output")
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise JudgeError(f"bad JSON from judge: {exc.msg}") from exc
        score = data.get("score")
        if not isinstance(score, int) or isinstance(score, bool) or not 1 <= score <= 5:
            raise JudgeError(f"score out of range: {score!r}")
        return Verdict(score, str(data.get("reason", ""))[:300])

    def grade(self, case: Case, output: str) -> Verdict:
        user = f"Question: {case.input}\nReference: {case.reference}\nAnswer: {output}"
        last: Exception | None = None
        for _ in range(self.max_parse_retries + 1):
            try:
                return self.parse(self.provider.complete(JUDGE_PROMPT, user).text)
            except (JudgeError, ProviderError) as exc:
                last = exc
        raise JudgeError(f"judge failed: {last}")
