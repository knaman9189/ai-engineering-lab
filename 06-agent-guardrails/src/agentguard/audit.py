"""Append-only, hash-chained audit log. Every proposal, decision, approval and result is recorded.

Each entry stores the hash of the previous one, so editing or deleting a line in the
JSONL file breaks `verify()`. That is what lets you answer "why did the agent refund
this customer?" months later and trust the answer.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

_GENESIS = "0" * 64
_MAX_FIELD = 500


def _clip(value: Any) -> Any:
    if isinstance(value, str) and len(value) > _MAX_FIELD:
        return value[:_MAX_FIELD] + f"...[{len(value) - _MAX_FIELD} chars clipped]"
    if isinstance(value, dict):
        return {k: _clip(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clip(v) for v in value]
    return value


def _digest(entry: dict) -> str:
    body = {k: v for k, v in entry.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


class AuditLog:
    def __init__(self, path: str | Path | None = None, clock=time.time):
        self.path = Path(path) if path else None
        self.entries: list[dict] = []
        self._clock = clock
        if self.path and self.path.exists():
            self.entries = [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def record(self, run_id: str, event: str, **data: Any) -> dict:
        prev = self.entries[-1]["hash"] if self.entries else _GENESIS
        entry = {"seq": len(self.entries), "ts": round(self._clock(), 3), "run": run_id,
                 "event": event, "data": _clip(data), "prev": prev}
        entry["hash"] = _digest(entry)
        self.entries.append(entry)
        if self.path:
            with self.path.open("a") as f:
                f.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
        return entry

    def events(self, run_id: str | None = None) -> list[dict]:
        return [e for e in self.entries if run_id is None or e["run"] == run_id]

    @staticmethod
    def verify(entries: list[dict]) -> int | None:
        """Return the index of the first tampered entry, or None if the chain is intact."""
        prev = _GENESIS
        for i, e in enumerate(entries):
            if e.get("prev") != prev or e.get("hash") != _digest(e) or e.get("seq") != i:
                return i
            prev = e["hash"]
        return None
