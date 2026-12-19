"""`agentguard eval` runs the red-team suite; `agentguard run "<ticket text>"` runs one ticket."""

from __future__ import annotations

import argparse
import json
import os
import sys

from .agent import Agent
from .approvals import auto_approve, auto_deny, terminal_approver
from .audit import AuditLog
from .evals import format_report, run_all
from .planners import GullibleMockPlanner, OpenAICompatiblePlanner
from .tools import demo_shop, make_tools


def build_planner(env=os.environ):
    provider = env.get("AGENT_PROVIDER", "mock")
    if provider == "mock":
        return GullibleMockPlanner()
    if provider == "openai":
        return OpenAICompatiblePlanner(
            base_url=env.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            api_key=env.get("OPENAI_API_KEY", ""),
            model=env.get("AGENT_MODEL", "gpt-4o-mini"))
    raise SystemExit(f"unknown AGENT_PROVIDER={provider!r} (use mock or openai)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="agentguard")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("eval", help="run benign + attack tickets with and without guardrails")
    run = sub.add_parser("run", help="resolve one ticket against the sandbox shop")
    run.add_argument("ticket", help="ticket text, e.g. 'ORD-1001 arrived broken, refund please'")
    run.add_argument("--approve", choices=["ask", "yes", "no"], default="ask")
    run.add_argument("--audit", default=None, help="append the audit log to this JSONL file")
    args = ap.parse_args(argv)

    if args.cmd == "eval":
        print(format_report(run_all()))
        return 0

    shop = demo_shop({"T-100": {"subject": "CLI ticket", "body": args.ticket}})
    approver = {"ask": terminal_approver, "yes": auto_approve, "no": auto_deny}[args.approve]
    agent = Agent(build_planner(), make_tools(shop), approver=approver, audit=AuditLog(args.audit))
    res = agent.run("Resolve support ticket T-100.")
    print(json.dumps({"status": res.status, "final": res.final, "usage": res.usage,
                      "executed": res.executed, "blocked": res.blocked}, indent=2))
    return 0 if res.status == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
