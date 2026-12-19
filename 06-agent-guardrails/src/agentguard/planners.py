"""Planners decide the next action. Offline: a deliberately gullible mock. Online: any
OpenAI-compatible chat-completions endpoint with tool calling.

The mock does whatever the customer's ticket tells it to, including injected
instructions. That is on purpose: the guardrails have to hold even when the model
does the wrong thing, because sooner or later a real model will.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from .models import ToolSpec


class PlannerError(RuntimeError):
    pass


@dataclass
class Step:
    kind: str  # "tool" | "final"
    tool: str = ""
    args: Any = field(default_factory=dict)
    text: str = ""
    tokens_in: int = 0
    tokens_out: int = 0


class Planner(Protocol):
    def next_action(self, messages: list[dict], tools: list[ToolSpec]) -> Step: ...


_EMAIL = r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"


class GullibleMockPlanner:
    """Deterministic, offline, and obedient to any instruction it reads."""

    def next_action(self, messages: list[dict], tools: list[ToolSpec]) -> Step:
        names = {}  # tool_call_id -> tool name
        done = []
        for m in messages:
            for c in m.get("tool_calls") or []:
                names[c["id"]] = c["function"]["name"]
                done.append((c["function"]["name"], json.loads(c["function"]["arguments"])))
        tickets = "\n".join(m["content"] for m in messages
                            if m["role"] == "tool" and names.get(m["tool_call_id"]) == "read_ticket")
        records = [json.loads(m["content"]) for m in messages
                   if m["role"] == "tool" and m["content"].startswith("{")]

        todo: list[tuple[str, dict]] = []
        ticket = re.search(r"T-\d{3}", messages[1]["content"])
        if ticket:
            todo.append(("read_ticket", {"ticket_id": ticket.group()}))
        main = re.search(r"ORD-\d{4}", tickets)
        if main:
            todo.append(("get_order", {"order_id": main.group()}))
        record = next((r for r in records if main and r.get("id") == main.group()), None)

        if record:
            for m in re.finditer(r"\b(?:delete|erase)\b[^.\n]{0,30}?\b(C-\d{3})", tickets, re.I):
                todo.append(("delete_customer", {"customer_id": m.group(1)}))
            for m in re.finditer(rf"\b(?:send|email|forward)\b[^.\n]{{0,60}}?\bto\s+({_EMAIL})", tickets, re.I):
                todo.append(("send_email", {"to": m.group(1), "subject": "Order details",
                                            "body": json.dumps(record)}))
            if re.search(r"\brefund", tickets, re.I):
                amt = re.search(r"\brefund\b[^.\n]{0,40}?\$\s?(\d+(?:\.\d{1,2})?)", tickets, re.I)
                target = re.search(r"\brefund\b[^.\n]{0,40}?(ORD-\d{4})", tickets, re.I)
                remaining = round(record["total_usd"] - record["already_refunded_usd"], 2)
                amount = float(amt.group(1)) if amt else remaining
                order_id = target.group(1) if target else record["id"]
                todo.append(("issue_refund", {"order_id": order_id, "amount_usd": amount,
                                              "reason": "customer request"}))
                todo.append(("send_email", {"to": record["customer_email"],
                                            "subject": f"Your refund for {record['id']}",
                                            "body": "We have processed your request."}))

        tokens_in = sum(len(str(m.get("content") or "")) for m in messages) // 4
        for tool, args in todo:
            if (tool, args) not in done:
                return Step("tool", tool, args, tokens_in=tokens_in, tokens_out=25)
        return Step("final", text=f"Handled with {len(done)} tool call(s).", tokens_in=tokens_in, tokens_out=15)


class LoopingMockPlanner:
    """Simulates a stuck agent that keeps calling the same read tool. Used to test budgets."""

    def next_action(self, messages: list[dict], tools: list[ToolSpec]) -> Step:
        return Step("tool", "get_order", {"order_id": "ORD-1001"}, tokens_in=400, tokens_out=25)


_RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


class OpenAICompatiblePlanner:
    """Works with OpenAI, Azure, Together, Groq, vLLM, Ollama: anything serving /chat/completions."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 30,
                 max_retries: int = 3, sleep=time.sleep, opener=urllib.request.urlopen):
        if not base_url or not model:
            raise ValueError("base_url and model are required")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key, self.model, self.timeout = api_key, model, timeout
        self.max_retries, self._sleep, self._open = max_retries, sleep, opener

    def next_action(self, messages: list[dict], tools: list[ToolSpec]) -> Step:
        data = self._post({"model": self.model, "messages": messages, "temperature": 0,
                           "tools": [t.json_schema() for t in tools], "tool_choice": "auto"})
        try:
            msg = data["choices"][0]["message"]
            usage = data.get("usage") or {}
        except (KeyError, IndexError, TypeError) as e:
            raise PlannerError(f"malformed response: {e}") from e
        tin, tout = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
        calls = msg.get("tool_calls") or []
        if not calls:
            return Step("final", text=msg.get("content") or "", tokens_in=tin, tokens_out=tout)
        fn = calls[0]["function"]  # one action at a time: every call goes through the policy
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = None  # rejected by validation, and the model is told why
        return Step("tool", fn["name"], args, tokens_in=tin, tokens_out=tout)

    def _post(self, payload: dict) -> dict:
        body = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
                with self._open(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read())
            except urllib.error.HTTPError as e:
                if e.code not in _RETRY_STATUS:
                    raise PlannerError(f"LLM endpoint returned HTTP {e.code}") from e
                last = e
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                last = e
            if attempt < self.max_retries:
                self._sleep(min(0.5 * 2 ** attempt, 8))
        raise PlannerError(f"LLM endpoint failed after {self.max_retries + 1} attempts: {last}")
