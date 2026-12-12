"""`semsearch serve` / `semsearch eval`."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from .embeddings import embedder_from_env
from .engine import SearchEngine
from .evals import evaluate, format_report, load_qrels
from .models import Document, ValidationError
from .rerank import HeuristicReranker, HTTPReranker


def build_engine(env: dict[str, str] | None = None) -> SearchEngine:
    env = dict(os.environ) if env is None else env
    if env.get("RERANK_PROVIDER", "heuristic").lower() == "http":
        reranker = HTTPReranker(
            base_url=env["RERANK_BASE_URL"], model=env.get("RERANK_MODEL", "rerank-v3.5"), api_key=env.get("RERANK_API_KEY")
        )
    else:
        reranker = HeuristicReranker()
    return SearchEngine(embedder_from_env(env), reranker)


def load_corpus(path: str | Path) -> list[Document]:
    docs, errors = [], []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if line.strip():
            try:
                docs.append(Document.from_dict(json.loads(line)))
            except (ValidationError, json.JSONDecodeError) as exc:
                errors.append(f"line {n}: {exc}")
    if errors:
        raise SystemExit("corpus has invalid rows:\n  " + "\n  ".join(errors))
    return docs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="semsearch")
    sub = parser.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--corpus", help="JSONL documents to index on start")
    serve.add_argument("--snapshot", help="load/save the index here (skips re-embedding on restart)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    ev = sub.add_parser("eval", help="score every retrieval config on a labelled query set")
    ev.add_argument("--corpus", required=True)
    ev.add_argument("--qrels", required=True)
    ev.add_argument("-k", type=int, default=5)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    engine = build_engine()
    if args.cmd == "eval":
        engine.upsert(load_corpus(args.corpus))
        print(format_report(evaluate(engine, load_qrels(args.qrels), args.k), args.k))
        return 0

    from .api import make_server

    if args.snapshot and Path(args.snapshot).exists():
        logging.info("loaded %d docs from snapshot", engine.load(args.snapshot))
    if args.corpus:
        logging.info("indexed corpus: %s", engine.upsert(load_corpus(args.corpus)))
    server = make_server(engine, args.host, args.port)
    logging.info("listening on http://%s:%d", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if args.snapshot:
            engine.save(args.snapshot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
