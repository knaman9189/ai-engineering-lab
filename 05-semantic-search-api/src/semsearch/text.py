"""Tokenisation shared by the keyword index, the offline embedder and the reranker."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")

STOPWORDS = frozenset(
    """a an and are as at be but by can do does for from has have how i if in into is it its
    me my no not of on or our so than that the their them then there these they this to
    was we what when where which who why will with you your""".split()
)


def _stem(token: str) -> str:
    """Tiny suffix stripper. Good enough to match 'invoices'/'invoice', 'exporting'/'export'."""
    for suffix in ("ing", "ies", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "ies":
                return token[: -3] + "y"
            if suffix == "es" and not token.endswith(("ses", "xes", "ches", "shes")):
                return token[:-1]
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercase, split, drop stopwords, stem.

    Compounds like 'e-4012' or 'two-factor' are kept whole (so exact codes match exactly)
    *and* split into parts (so 'two factor' still matches 'two-factor').
    """
    out: list[str] = []
    for tok in _TOKEN_RE.findall(text.lower()):
        parts = re.split(r"[-_]", tok)
        if len(parts) > 1:
            out.append(tok)
        out.extend(_stem(p) for p in parts if p not in STOPWORDS)
    return out


def char_ngrams(token: str, n: int = 3) -> list[str]:
    padded = f"#{token}#"
    if len(padded) <= n:
        return [padded]
    return [padded[i : i + n] for i in range(len(padded) - n + 1)]


def snippet(text: str, query_terms: set[str], width: int = 160) -> str:
    """Return the window of `text` around the first query-term hit."""
    lower = text.lower()
    best = None
    for term in query_terms:
        pos = lower.find(term)
        if pos != -1 and (best is None or pos < best):
            best = pos
    start = max(0, (best or 0) - width // 3)
    chunk = text[start : start + width].strip()
    return ("..." if start > 0 else "") + chunk + ("..." if start + width < len(text) else "")
