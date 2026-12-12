from pathlib import Path

import pytest

from semsearch.cli import build_engine, load_corpus

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture
def engine():
    eng = build_engine(env={})
    eng.upsert(load_corpus(EXAMPLES / "corpus.jsonl"))
    return eng


@pytest.fixture
def examples():
    return EXAMPLES
