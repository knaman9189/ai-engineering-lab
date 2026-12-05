"""Diff a candidate run against a baseline, apply the CI gate and render a PR report."""
from __future__ import annotations

from dataclasses import dataclass, field

from .models import RunResult


@dataclass(frozen=True)
class Gate:
    max_regressions: int = 0          # cases that went pass -> fail/error
    min_pass_rate: float = 0.8        # absolute floor for the candidate
    max_score_drop: float = 0.25      # mean judge score may not drop more than this
    max_cost_increase_pct: float = 20.0


@dataclass
class Comparison:
    baseline: RunResult
    candidate: RunResult
    regressions: list[str] = field(default_factory=list)
    fixes: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    gate_results: list[tuple[str, bool]] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(ok for _, ok in self.gate_results)

    @property
    def cost_change_pct(self) -> float:
        base = self.baseline.total_cost
        return 0.0 if base == 0 else (self.candidate.total_cost - base) / base * 100


def compare(baseline: RunResult, candidate: RunResult, gate: Gate | None = None) -> Comparison:
    gate = gate or Gate()
    base = {c.id: c for c in baseline.cases}
    cand = {c.id: c for c in candidate.cases}
    cmp = Comparison(baseline, candidate)
    for cid in cand:
        if cid not in base:
            cmp.added.append(cid)
        elif base[cid].status == "pass" and cand[cid].status != "pass":
            cmp.regressions.append(cid)
        elif base[cid].status != "pass" and cand[cid].status == "pass":
            cmp.fixes.append(cid)
    cmp.removed = [cid for cid in base if cid not in cand]

    score_drop = baseline.mean_score - candidate.mean_score
    cmp.gate_results = [
        (f"regressions {len(cmp.regressions)} <= {gate.max_regressions}",
         len(cmp.regressions) <= gate.max_regressions),
        (f"pass rate {candidate.pass_rate:.0%} >= {gate.min_pass_rate:.0%}",
         candidate.pass_rate >= gate.min_pass_rate),
        (f"judge score drop {score_drop:+.2f} <= {gate.max_score_drop:.2f}",
         score_drop <= gate.max_score_drop),
        (f"cost change {cmp.cost_change_pct:+.1f}% <= +{gate.max_cost_increase_pct:.0f}%",
         cmp.cost_change_pct <= gate.max_cost_increase_pct),
    ]
    return cmp


def _fmt_usd(x: float) -> str:
    return f"${x:.6f}"


def render_markdown(cmp: Comparison) -> str:
    b, c = cmp.baseline, cmp.candidate
    verdict = "PASS" if cmp.passed else "FAIL"
    lines = [
        f"## LLM eval: {verdict}",
        "",
        f"Baseline `{b.prompt_name}` ({b.prompt_sha}) vs candidate `{c.prompt_name}` ({c.prompt_sha}) "
        f"on `{c.model}`, judge: `{c.judge}`",
        "",
        "| Metric | Baseline | Candidate | Change |",
        "|---|---|---|---|",
        f"| Pass rate | {b.passed}/{len(b.cases)} ({b.pass_rate:.0%}) | "
        f"{c.passed}/{len(c.cases)} ({c.pass_rate:.0%}) | {(c.pass_rate - b.pass_rate) * 100:+.0f} pts |",
        f"| Mean judge score (1-5) | {b.mean_score:.2f} | {c.mean_score:.2f} | "
        f"{c.mean_score - b.mean_score:+.2f} |",
        f"| Output tokens | {b.output_tokens} | {c.output_tokens} | {c.output_tokens - b.output_tokens:+d} |",
        f"| Cost per run | {_fmt_usd(b.total_cost)} | {_fmt_usd(c.total_cost)} | {cmp.cost_change_pct:+.1f}% |",
        "",
    ]
    cand = {x.id: x for x in c.cases}
    if cmp.regressions:
        lines.append(f"### Regressions ({len(cmp.regressions)})")
        for cid in cmp.regressions:
            r = cand[cid]
            lines.append(f"- `{cid}`: {'; '.join(r.failed_checks)}")
            lines.append(f"  - output: \"{r.output[:160]}\"")
        lines.append("")
    if cmp.fixes:
        lines.append(f"### Fixed ({len(cmp.fixes)})")
        lines += [f"- `{cid}`" for cid in cmp.fixes] + [""]
    if cmp.added or cmp.removed:
        lines.append(f"New cases: {len(cmp.added)}, removed cases: {len(cmp.removed)}")
        lines.append("")
    lines.append("### Gate")
    lines += [f"- [{'x' if ok else ' '}] {label}" for label, ok in cmp.gate_results]
    return "\n".join(lines) + "\n"
