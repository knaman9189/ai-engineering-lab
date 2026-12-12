"""Request/response types with strict validation.

Everything that comes in over the API goes through `Document.from_dict` or
`SearchRequest.from_dict`, so the engine itself can trust its inputs.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

MAX_TEXT_CHARS = 20_000
MAX_QUERY_CHARS = 512
MAX_TOP_K = 50
MODES = ("keyword", "vector", "hybrid")
FILTER_OPS = ("eq", "in", "gte", "lte")
_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")

Scalar = (str, int, float, bool)


class ValidationError(ValueError):
    """Bad input. `errors` is a list of human-readable problems (all of them, not just the first)."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        """Stable hash of what gets indexed. Re-upserting identical content is a no-op."""
        payload = f"{self.title}\x1f{self.text}\x1f{sorted(self.metadata.items())!r}"
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    @classmethod
    def from_dict(cls, raw: Any) -> "Document":
        errors: list[str] = []
        if not isinstance(raw, dict):
            raise ValidationError(["document must be an object"])
        doc_id = raw.get("id")
        if not isinstance(doc_id, str) or not _ID_RE.match(doc_id):
            errors.append("id must be 1-128 chars of letters, digits, _ . : -")
        title = raw.get("title", "")
        if not isinstance(title, str) or len(title) > 300:
            errors.append("title must be a string of at most 300 chars")
        text = raw.get("text")
        if not isinstance(text, str) or not text.strip():
            errors.append("text must be a non-empty string")
        elif len(text) > MAX_TEXT_CHARS:
            errors.append(f"text exceeds {MAX_TEXT_CHARS} chars; chunk it before indexing")
        metadata = raw.get("metadata", {})
        if not isinstance(metadata, dict):
            errors.append("metadata must be an object")
        else:
            for k, v in metadata.items():
                if not isinstance(v, Scalar) and not (
                    isinstance(v, list) and all(isinstance(x, Scalar) for x in v)
                ):
                    errors.append(f"metadata.{k} must be a scalar or list of scalars")
        if errors:
            raise ValidationError(errors)
        return cls(id=doc_id, title=title, text=text, metadata=dict(metadata))


@dataclass(frozen=True)
class Filter:
    field: str
    op: str
    value: Any

    def matches(self, metadata: dict[str, Any]) -> bool:
        if self.field not in metadata:
            return False
        actual = metadata[self.field]
        values = actual if isinstance(actual, list) else [actual]
        if self.op == "eq":
            return self.value in values
        if self.op == "in":
            return any(v in self.value for v in values)
        try:
            if self.op == "gte":
                return any(v >= self.value for v in values)
            if self.op == "lte":
                return any(v <= self.value for v in values)
        except TypeError:  # comparing "2024-01-01" with 5: not a match, not a crash
            return False
        return False


@dataclass(frozen=True)
class SearchRequest:
    query: str
    top_k: int = 5
    mode: str = "hybrid"
    rerank: bool = True
    filters: tuple[Filter, ...] = ()

    @classmethod
    def from_dict(cls, raw: Any) -> "SearchRequest":
        if not isinstance(raw, dict):
            raise ValidationError(["request must be an object"])
        errors: list[str] = []
        query = raw.get("query")
        if not isinstance(query, str) or not query.strip():
            errors.append("query must be a non-empty string")
        elif len(query) > MAX_QUERY_CHARS:
            errors.append(f"query exceeds {MAX_QUERY_CHARS} chars")
        top_k = raw.get("top_k", 5)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= MAX_TOP_K:
            errors.append(f"top_k must be an integer between 1 and {MAX_TOP_K}")
        mode = raw.get("mode", "hybrid")
        if mode not in MODES:
            errors.append(f"mode must be one of {', '.join(MODES)}")
        rerank = raw.get("rerank", True)
        if not isinstance(rerank, bool):
            errors.append("rerank must be true or false")
        filters: list[Filter] = []
        raw_filters = raw.get("filters", [])
        if not isinstance(raw_filters, list):
            errors.append("filters must be a list")
            raw_filters = []
        for i, f in enumerate(raw_filters):
            if not isinstance(f, dict) or not isinstance(f.get("field"), str):
                errors.append(f"filters[{i}] needs a string 'field'")
                continue
            op = f.get("op", "eq")
            if op not in FILTER_OPS:
                errors.append(f"filters[{i}].op must be one of {', '.join(FILTER_OPS)}")
                continue
            value = f.get("value")
            if op == "in" and not isinstance(value, list):
                errors.append(f"filters[{i}].value must be a list for op 'in'")
                continue
            if op != "in" and not isinstance(value, Scalar):
                errors.append(f"filters[{i}].value must be a scalar for op '{op}'")
                continue
            filters.append(Filter(f["field"], op, value))
        if errors:
            raise ValidationError(errors)
        return cls(query=query.strip(), top_k=top_k, mode=mode, rerank=rerank, filters=tuple(filters))


@dataclass
class SearchHit:
    id: str
    title: str
    score: float
    snippet: str
    metadata: dict[str, Any]
    debug: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "score": round(self.score, 4),
            "snippet": self.snippet,
            "metadata": self.metadata,
            "debug": self.debug,
        }
