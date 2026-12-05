"""Run a golden set against one prompt version and collect per-case results."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .cache import ResponseCache
from .graders import Judge, JudgeError, run_checks
from .models import Case, CaseResult, RunResult
from .providers import Provider, ProviderError


def load_prompt(path: str | Path) -> tuple[str, str]:
    """Return (name, text) for a system-prompt file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"prompt file not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"prompt file is empty: {path}")
    return path.stem, text


def run_case(case: Case, system: str, provider: Provider, judge: Judge,
             cache: ResponseCache | None = None) -> CaseResult:
    try:
        key = ResponseCache.key(provider.model, system, case.input)
        completion = cache.get(key) if cache else None
        if completion is None:
            completion = provider.complete(system, case.input)
            if cache:
                cache.put(key, completion)
    except ProviderError as exc:
        return CaseResult(case.id, "error", "", 0, f"provider error: {exc}", ["provider error"])

    output = completion.text.strip()
    failed = run_checks(case, output)
    try:
        verdict = judge.grade(case, output)
        score, reason = verdict.score, verdict.reason
    except JudgeError as exc:
        score, reason = 0, f"judge error: {exc}"
        failed.append("judge error")
    if score and score < case.min_judge_score:
        failed.append(f"judge score {score} < {case.min_judge_score}")
    return CaseResult(
        id=case.id,
        status="pass" if not failed else "fail",
        output=output,
        judge_score=score,
        judge_reason=reason,
        failed_checks=failed,
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
        cost_usd=round(completion.cost_usd, 8),
        latency_ms=round(completion.latency_ms, 2),
    )


def run_suite(cases: list[Case], prompt_name: str, system: str, provider: Provider,
              judge: Judge, cache: ResponseCache | None = None) -> RunResult:
    return RunResult(
        prompt_name=prompt_name,
        prompt_sha=hashlib.sha256(system.encode()).hexdigest()[:12],
        model=provider.model,
        judge=judge.name,
        cases=[run_case(c, system, provider, judge, cache) for c in cases],
    )
