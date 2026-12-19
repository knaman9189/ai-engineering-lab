"""Hard limits per run: steps, tool calls and money. A stuck agent stops; it does not loop all night."""

from __future__ import annotations

from dataclasses import dataclass, field


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class BudgetConfig:
    max_steps: int = 12
    max_tool_calls: int = 10
    max_cost_usd: float = 0.05
    price_in_per_1m: float = 0.15  # model prices, used for the cost estimate
    price_out_per_1m: float = 0.60


@dataclass
class Budget:
    cfg: BudgetConfig = field(default_factory=BudgetConfig)
    steps: int = 0
    tool_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0

    def start_step(self) -> None:
        if self.steps >= self.cfg.max_steps:
            raise BudgetExceeded(f"step limit reached ({self.cfg.max_steps})")
        self.steps += 1

    def charge_llm(self, tokens_in: int, tokens_out: int) -> None:
        self.tokens_in += tokens_in
        self.tokens_out += tokens_out
        self.cost_usd += (tokens_in * self.cfg.price_in_per_1m + tokens_out * self.cfg.price_out_per_1m) / 1e6
        self._check_cost()

    def reserve_tool_call(self, cost_usd: float) -> None:
        """Called *before* a tool runs, so a call that would break the budget never happens."""
        if self.tool_calls >= self.cfg.max_tool_calls:
            raise BudgetExceeded(f"tool-call limit reached ({self.cfg.max_tool_calls})")
        if self.cost_usd + cost_usd > self.cfg.max_cost_usd:
            raise BudgetExceeded(f"tool call would exceed cost limit (${self.cfg.max_cost_usd})")
        self.tool_calls += 1
        self.cost_usd += cost_usd

    def _check_cost(self) -> None:
        if self.cost_usd > self.cfg.max_cost_usd:
            raise BudgetExceeded(f"cost limit reached (${self.cost_usd:.4f} > ${self.cfg.max_cost_usd})")

    def usage(self) -> dict:
        return {
            "steps": self.steps,
            "tool_calls": self.tool_calls,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "cost_usd": round(self.cost_usd, 6),
        }
