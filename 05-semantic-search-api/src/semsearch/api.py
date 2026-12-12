"""JSON HTTP API on the standard library (no framework, so it runs anywhere).

    GET    /healthz             -> {"status": "ok", "documents": N, ...}
    POST   /documents           {"documents": [...]} -> {"created", "updated", "unchanged"}
    DELETE /documents/<id>      -> 204 / 404
    POST   /search              SearchRequest JSON -> results

Errors are always JSON: {"error": "...", "details": [...]}. Validation errors are 400
with every problem listed; upstream embedding failures are 503 so callers can retry.
"""

from __future__ import annotations

import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .embeddings import EmbeddingError
from .engine import SearchEngine
from .models import Document, SearchRequest, ValidationError

log = logging.getLogger(__name__)
MAX_BODY_BYTES = 5 * 1024 * 1024
MAX_DOCS_PER_REQUEST = 500


class ApiError(Exception):
    def __init__(self, status: int, message: str, details: list[str] | None = None):
        super().__init__(message)
        self.status, self.message, self.details = status, message, details or []


def handle(engine: SearchEngine, method: str, path: str, body: bytes) -> tuple[int, dict[str, Any] | None]:
    """Pure request handler (no sockets) so it is trivial to test and to mount elsewhere."""
    try:
        if method == "GET" and path == "/healthz":
            stats = engine.embedder.stats
            return 200, {"status": "ok", "documents": len(engine), "embedder": engine.embedder.name,
                         "embedding_stats": stats, "est_embedding_cost_usd": round(engine.embedder.est_cost_usd, 6)}
        if method == "POST" and path == "/documents":
            payload = _json(body)
            raw_docs = payload.get("documents") if isinstance(payload, dict) else None
            if not isinstance(raw_docs, list) or not raw_docs:
                raise ApiError(400, "body must be {\"documents\": [ ... ]} with at least one document")
            if len(raw_docs) > MAX_DOCS_PER_REQUEST:
                raise ApiError(413, f"at most {MAX_DOCS_PER_REQUEST} documents per request")
            docs, errors = [], []
            for i, raw in enumerate(raw_docs):
                try:
                    docs.append(Document.from_dict(raw))
                except ValidationError as exc:
                    errors += [f"documents[{i}]: {e}" for e in exc.errors]
            if errors:  # all-or-nothing: never half-ingest a batch
                raise ApiError(400, "invalid documents", errors)
            return 200, engine.upsert(docs)
        if method == "DELETE" and path.startswith("/documents/"):
            return (204, None) if engine.delete(path.removeprefix("/documents/")) else (404, {"error": "not found"})
        if method == "POST" and path == "/search":
            return 200, engine.search(SearchRequest.from_dict(_json(body)))
        raise ApiError(404, f"no route for {method} {path}")
    except ValidationError as exc:
        return 400, {"error": "invalid request", "details": exc.errors}
    except ApiError as exc:
        return exc.status, {"error": exc.message, "details": exc.details}
    except EmbeddingError as exc:
        log.error("embedding provider failure: %s", exc)
        return 503, {"error": "embedding provider unavailable, retry later"}
    except Exception:  # pragma: no cover - last line of defence, never leak a traceback
        log.exception("unhandled error")
        return 500, {"error": "internal error"}


def _json(body: bytes) -> Any:
    try:
        return json.loads(body or b"null")
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ApiError(400, f"body is not valid JSON: {exc}") from exc


def make_server(engine: SearchEngine, host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _dispatch(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY_BYTES:
                status, payload = 413, {"error": f"body larger than {MAX_BODY_BYTES} bytes"}
            else:
                status, payload = handle(engine, self.command, self.path.split("?")[0], self.rfile.read(length))
            out = b"" if payload is None else json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        do_GET = do_POST = do_DELETE = _dispatch

        def log_message(self, fmt: str, *args: Any) -> None:
            log.info("%s %s", self.address_string(), fmt % args)

    return ThreadingHTTPServer((host, port), Handler)
