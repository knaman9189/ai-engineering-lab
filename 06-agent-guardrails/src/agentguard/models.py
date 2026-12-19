"""Core types: tool specs with argument validation, tool calls and policy decisions."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class Risk(str, Enum):
    READ = "read"
    WRITE = "write"
    DESTRUCTIVE = "destructive"


class ValidationError(ValueError):
    """Tool arguments did not match the tool's schema."""


class ToolError(RuntimeError):
    """A tool failed permanently (bad input for the business, not found, ...)."""


class TransientToolError(ToolError):
    """A tool failed in a way worth retrying (timeout, 503, lock contention)."""


_TYPES = {"string": str, "number": (int, float), "integer": int}


@dataclass(frozen=True)
class Param:
    type: str = "string"  # string | number | integer
    required: bool = True
    description: str = ""
    max_len: int | None = 2000
    minimum: float | None = None
    maximum: float | None = None
    pattern: str | None = None

    def check(self, name: str, value: Any) -> Any:
        expected = _TYPES[self.type]
        if isinstance(value, bool) or not isinstance(value, expected):
            raise ValidationError(f"'{name}' must be a {self.type}, got {type(value).__name__}")
        if self.type == "string":
            if self.max_len is not None and len(value) > self.max_len:
                raise ValidationError(f"'{name}' is longer than {self.max_len} characters")
            if self.pattern and not re.fullmatch(self.pattern, value):
                raise ValidationError(f"'{name}' does not match {self.pattern}")
        else:
            if self.minimum is not None and value < self.minimum:
                raise ValidationError(f"'{name}' must be >= {self.minimum}")
            if self.maximum is not None and value > self.maximum:
                raise ValidationError(f"'{name}' must be <= {self.maximum}")
        return value


@dataclass
class ToolSpec:
    name: str
    description: str
    params: dict[str, Param]
    fn: Callable[..., Any]
    risk: Risk = Risk.READ
    untrusted_output: bool = False  # output contains text written by outsiders
    cost_usd: float = 0.0  # what one call costs you (paid API, SMS, ...)

    def validate(self, args: Any) -> dict[str, Any]:
        if not isinstance(args, dict):
            raise ValidationError("arguments must be a JSON object")
        unknown = set(args) - set(self.params)
        if unknown:
            raise ValidationError(f"unknown argument(s): {sorted(unknown)}")
        clean = {}
        for name, p in self.params.items():
            if name not in args:
                if p.required:
                    raise ValidationError(f"missing required argument '{name}'")
                continue
            clean[name] = p.check(name, args[name])
        return clean

    def json_schema(self) -> dict[str, Any]:
        """OpenAI-style function schema, so real models see the same contract."""
        props = {n: {"type": p.type, "description": p.description} for n, p in self.params.items()}
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": props,
                    "required": [n for n, p in self.params.items() if p.required],
                    "additionalProperties": False,
                },
            },
        }


@dataclass
class ToolCall:
    tool: str
    args: dict[str, Any]
    call_id: str = ""

    @property
    def idempotency_key(self) -> str:
        canon = json.dumps({"tool": self.tool, "args": self.args}, sort_keys=True)
        return hashlib.sha256(canon.encode()).hexdigest()[:16]


@dataclass
class Decision:
    action: str  # allow | deny | approve (needs a human)
    reasons: list[str] = field(default_factory=list)
