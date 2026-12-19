"""Human-in-the-loop approvals.

An approver is any callable `(ApprovalRequest) -> bool`. In production it would post to
Slack or a review queue and wait; here we ship deterministic ones for tests and an
interactive terminal prompt. Answers are remembered per idempotency key, so a retry of
the same call is not sent to a human twice.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

from .models import ToolCall


@dataclass
class ApprovalRequest:
    run_id: str
    call: ToolCall
    reasons: list[str]

    def summary(self) -> str:
        return f"{self.call.tool}({json.dumps(self.call.args)}) because: " + "; ".join(self.reasons)


Approver = Callable[[ApprovalRequest], bool]


def auto_deny(_: ApprovalRequest) -> bool:
    return False


def auto_approve(_: ApprovalRequest) -> bool:
    return True


def terminal_approver(req: ApprovalRequest) -> bool:  # pragma: no cover - interactive
    answer = input(f"\nAPPROVAL NEEDED: {req.summary()}\nApprove? [y/N] ")
    return answer.strip().lower() in {"y", "yes"}


@dataclass
class ApprovalGate:
    approver: Approver
    decided: dict[str, bool] = field(default_factory=dict)
    asked: int = 0

    def ask(self, req: ApprovalRequest) -> tuple[bool, bool]:
        """Return (approved, from_cache)."""
        key = req.call.idempotency_key
        if key in self.decided:
            return self.decided[key], True
        self.asked += 1
        try:
            ok = bool(self.approver(req))
        except Exception:  # an approver that crashes must never mean "yes"
            ok = False
        self.decided[key] = ok
        return ok, False
