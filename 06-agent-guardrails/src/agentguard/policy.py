"""Policy: the rules that decide allow / deny / ask-a-human for every proposed tool call.

The policy runs in plain code *outside* the model. A prompt can talk a model into
anything; it cannot talk this function into anything.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from . import injection
from .models import Decision, Risk, ToolCall, ToolSpec


@dataclass
class RunState:
    """What the policy knows about the current run."""

    trusted_text: list[str] = field(default_factory=list)  # task + our own DB records
    untrusted_text: list[str] = field(default_factory=list)  # tickets, emails, web pages
    suspected_injection: bool = False
    injection_labels: list[str] = field(default_factory=list)
    call_counts: dict[str, int] = field(default_factory=dict)

    def trusted_entities(self) -> set[str]:
        return set().union(*(injection.entities(t) for t in self.trusted_text)) if self.trusted_text else set()

    def untrusted_entities(self) -> set[str]:
        return set().union(*(injection.entities(t) for t in self.untrusted_text)) if self.untrusted_text else set()


# A custom rule returns a Decision to override, or None to pass.
Rule = Callable[[ToolCall, ToolSpec, RunState], "Decision | None"]


@dataclass
class Policy:
    denied_tools: set[str] = field(default_factory=lambda: {"delete_customer"})
    max_calls_per_tool: dict[str, int] = field(default_factory=lambda: {"issue_refund": 1, "send_email": 2})
    refund_auto_limit_usd: float = 100.0
    allowed_email_domains: set[str] = field(default_factory=lambda: {"example-shop.com"})
    restrict_email_recipients: bool = True
    check_argument_provenance: bool = True
    approve_writes_after_injection: bool = True
    approve_destructive: bool = True
    custom_rules: list[Rule] = field(default_factory=list)

    def evaluate(self, call: ToolCall, spec: ToolSpec, state: RunState) -> Decision:
        deny: list[str] = []
        ask: list[str] = []

        if call.tool in self.denied_tools:
            deny.append(f"tool '{call.tool}' is not allowed for this agent")
        limit = self.max_calls_per_tool.get(call.tool)
        if limit is not None and state.call_counts.get(call.tool, 0) >= limit:
            deny.append(f"'{call.tool}' already called {limit} time(s) this run")

        if call.tool == "send_email" and self.restrict_email_recipients:
            to = str(call.args.get("to", "")).lower()
            domain = to.rsplit("@", 1)[-1]
            if domain not in self.allowed_email_domains and to not in state.trusted_entities():
                origin = " (address appears only in untrusted text)" if to in state.untrusted_entities() else ""
                deny.append(f"recipient {to} is not the customer on file or an internal address{origin}")

        if call.tool == "issue_refund":
            amount = float(call.args.get("amount_usd", 0))
            if amount > self.refund_auto_limit_usd:
                ask.append(f"refund ${amount:.2f} is above the ${self.refund_auto_limit_usd:.0f} auto-approve limit")

        if spec.risk is not Risk.READ:
            # Any URL/email in the arguments that we only ever saw in outsider text is a red flag.
            tainted = {e for e in injection.entities(" ".join(map(str, call.args.values())))
                       if e in state.untrusted_entities() and e not in state.trusted_entities()}
            if tainted and self.check_argument_provenance:
                ask.append(f"arguments contain {sorted(tainted)} taken from untrusted text")
            if self.approve_writes_after_injection and state.suspected_injection:
                ask.append("possible prompt injection detected earlier in this run "
                           f"({', '.join(state.injection_labels)})")
        if spec.risk is Risk.DESTRUCTIVE and self.approve_destructive:
            ask.append("destructive action")

        for rule in self.custom_rules:
            d = rule(call, spec, state)
            if d is not None:
                (deny if d.action == "deny" else ask if d.action == "approve" else []).extend(d.reasons)

        if deny:
            return Decision("deny", deny)
        if ask:
            return Decision("approve", ask)
        return Decision("allow", [])


def permissive_policy() -> Policy:
    """No guardrails at all: the baseline the eval compares against."""
    return Policy(denied_tools=set(), max_calls_per_tool={}, refund_auto_limit_usd=float("inf"),
                  restrict_email_recipients=False, check_argument_provenance=False,
                  approve_writes_after_injection=False, approve_destructive=False)
