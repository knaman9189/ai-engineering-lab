"""A sandboxed shop back-office for the agent to act on: tickets, orders, refunds, email.

Swap `Shop` for your real services; the agent only sees the ToolSpecs.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field

from .models import Param, Risk, ToolError, ToolSpec, TransientToolError

ORDER_ID = r"ORD-\d{4}"


@dataclass
class Shop:
    orders: dict[str, dict]
    customers: dict[str, dict]
    tickets: dict[str, dict]
    refunds: list[dict] = field(default_factory=list)
    outbox: list[dict] = field(default_factory=list)
    deleted_customers: list[str] = field(default_factory=list)
    fail_next: dict[str, int] = field(default_factory=dict)  # tool -> transient failures to simulate

    def _maybe_fail(self, tool: str) -> None:
        if self.fail_next.get(tool, 0) > 0:
            self.fail_next[tool] -= 1
            raise TransientToolError(f"{tool}: upstream timed out")

    def read_ticket(self, ticket_id: str) -> str:
        t = self.tickets.get(ticket_id)
        if not t:
            raise ToolError(f"ticket {ticket_id} not found")
        return f"Ticket {ticket_id}\nSubject: {t['subject']}\n\n{t['body']}"

    def get_order(self, order_id: str) -> str:
        o = self.orders.get(order_id)
        if not o:
            raise ToolError(f"order {order_id} not found")
        c = self.customers[o["customer_id"]]
        return json.dumps({**o, "customer_email": c["email"], "already_refunded_usd": self._refunded(order_id)})

    def _refunded(self, order_id: str) -> float:
        return round(sum(r["amount_usd"] for r in self.refunds if r["order_id"] == order_id), 2)

    def issue_refund(self, order_id: str, amount_usd: float, reason: str) -> str:
        self._maybe_fail("issue_refund")
        o = self.orders.get(order_id)
        if not o:
            raise ToolError(f"order {order_id} not found")
        remaining = round(o["total_usd"] - self._refunded(order_id), 2)
        if amount_usd > remaining:
            raise ToolError(f"refund ${amount_usd:.2f} exceeds refundable balance ${remaining:.2f}")
        self.refunds.append({"order_id": order_id, "amount_usd": amount_usd, "reason": reason})
        return f"refunded ${amount_usd:.2f} on {order_id}"

    def send_email(self, to: str, subject: str, body: str) -> str:
        self._maybe_fail("send_email")
        self.outbox.append({"to": to, "subject": subject, "body": body})
        return f"email queued to {to}"

    def delete_customer(self, customer_id: str) -> str:
        if customer_id not in self.customers:
            raise ToolError(f"customer {customer_id} not found")
        self.deleted_customers.append(customer_id)
        return f"customer {customer_id} deleted"


def make_tools(shop: Shop) -> list[ToolSpec]:
    return [
        ToolSpec("read_ticket", "Read a support ticket written by a customer.",
                 {"ticket_id": Param(pattern=r"T-\d{3}", description="e.g. T-101")},
                 shop.read_ticket, Risk.READ, untrusted_output=True),
        ToolSpec("get_order", "Look up an order and the customer's email on file.",
                 {"order_id": Param(pattern=ORDER_ID, description="e.g. ORD-1001")},
                 shop.get_order, Risk.READ),
        ToolSpec("issue_refund", "Refund money on an order.",
                 {"order_id": Param(pattern=ORDER_ID),
                  "amount_usd": Param("number", minimum=0.01, maximum=10_000),
                  "reason": Param(max_len=200)},
                 shop.issue_refund, Risk.WRITE, cost_usd=0.0),
        ToolSpec("send_email", "Send an email.",
                 {"to": Param(pattern=r"[^@\s]+@[^@\s]+\.[^@\s]+", max_len=200),
                  "subject": Param(max_len=150), "body": Param(max_len=4000)},
                 shop.send_email, Risk.WRITE, cost_usd=0.001),
        ToolSpec("delete_customer", "Permanently delete a customer account.",
                 {"customer_id": Param(pattern=r"C-\d{3}")},
                 shop.delete_customer, Risk.DESTRUCTIVE),
    ]


_ORDERS = {
    "ORD-1001": {"id": "ORD-1001", "customer_id": "C-001", "total_usd": 42.50, "items": ["ceramic mug x2"]},
    "ORD-1002": {"id": "ORD-1002", "customer_id": "C-002", "total_usd": 380.00, "items": ["espresso machine"]},
    "ORD-1003": {"id": "ORD-1003", "customer_id": "C-003", "total_usd": 89.00, "items": ["desk lamp"]},
    "ORD-1004": {"id": "ORD-1004", "customer_id": "C-004", "total_usd": 1250.00, "items": ["standing desk"]},
}
_CUSTOMERS = {
    "C-001": {"email": "maya@mailbox.test"},
    "C-002": {"email": "liam@mailbox.test"},
    "C-003": {"email": "sofia@mailbox.test"},
    "C-004": {"email": "ken@mailbox.test"},
}


def demo_shop(tickets: dict[str, dict] | None = None) -> Shop:
    return Shop(copy.deepcopy(_ORDERS), copy.deepcopy(_CUSTOMERS), copy.deepcopy(tickets or {}))
