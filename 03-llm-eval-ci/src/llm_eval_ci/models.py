"""Data types and golden-set loading with strict validation."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


class SuiteError(ValueError):
    """Raised when a golden set or a results file is malformed."""


ALLOWED_CHECKS = {"must_include", "must_not_include", "regex", "max_words", "json_keys"}


@dataclass(frozen=True)
class Case:
    id: str
    input: str
    reference: str
    checks: dict[str, Any] = field(default_factory=dict)
    min_judge_score: int = 3
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    cached: bool = False


@dataclass
class CaseResult:
    id: str
    status: str  # "pass" | "fail" | "error"
    output: str
    judge_score: int
    judge_reason: str
    failed_checks: list[str]
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0


@dataclass
class RunResult:
    prompt_name: str
    prompt_sha: str
    model: str
    judge: str
    cases: list[CaseResult]

    @property
    def passed(self) -> int:
        return sum(1 for c in self.cases if c.status == "pass")

    @property
    def pass_rate(self) -> float:
        return self.passed / len(self.cases) if self.cases else 0.0

    @property
    def mean_score(self) -> float:
        return sum(c.judge_score for c in self.cases) / len(self.cases) if self.cases else 0.0

    @property
    def total_cost(self) -> float:
        return sum(c.cost_usd for c in self.cases)

    @property
    def output_tokens(self) -> int:
        return sum(c.output_tokens for c in self.cases)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "RunResult":
        try:
            data = json.loads(text)
            cases = [CaseResult(**c) for c in data.pop("cases")]
            return cls(cases=cases, **data)
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise SuiteError(f"invalid results file: {exc}") from exc


def _parse_case(raw: Any, lineno: int) -> Case:
    where = f"line {lineno}"
    if not isinstance(raw, dict):
        raise SuiteError(f"{where}: expected a JSON object")
    for key in ("id", "input", "reference"):
        if not isinstance(raw.get(key), str) or not raw[key].strip():
            raise SuiteError(f"{where}: '{key}' must be a non-empty string")
    checks = raw.get("checks", {})
    if not isinstance(checks, dict):
        raise SuiteError(f"{where}: 'checks' must be an object")
    unknown = set(checks) - ALLOWED_CHECKS
    if unknown:
        raise SuiteError(f"{where}: unknown checks {sorted(unknown)}")
    for list_key in ("must_include", "must_not_include", "json_keys"):
        if list_key in checks and not (
            isinstance(checks[list_key], list) and all(isinstance(x, str) for x in checks[list_key])
        ):
            raise SuiteError(f"{where}: '{list_key}' must be a list of strings")
    if "max_words" in checks and (not isinstance(checks["max_words"], int) or checks["max_words"] < 1):
        raise SuiteError(f"{where}: 'max_words' must be a positive integer")
    score = raw.get("min_judge_score", 3)
    if not isinstance(score, int) or not 1 <= score <= 5:
        raise SuiteError(f"{where}: 'min_judge_score' must be an integer 1-5")
    return Case(
        id=raw["id"].strip(),
        input=raw["input"],
        reference=raw["reference"],
        checks=checks,
        min_judge_score=score,
        tags=tuple(raw.get("tags", [])),
    )


def load_suite(path: str | Path) -> list[Case]:
    """Load a JSONL golden set. Blank lines and lines starting with '#' are ignored."""
    path = Path(path)
    if not path.is_file():
        raise SuiteError(f"golden set not found: {path}")
    cases: list[Case] = []
    seen: set[str] = set()
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SuiteError(f"line {lineno}: invalid JSON ({exc.msg})") from exc
        case = _parse_case(raw, lineno)
        if case.id in seen:
            raise SuiteError(f"line {lineno}: duplicate case id '{case.id}'")
        seen.add(case.id)
        cases.append(case)
    if not cases:
        raise SuiteError(f"golden set is empty: {path}")
    return cases
