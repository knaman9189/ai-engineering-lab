from pathlib import Path

import pytest

from llm_eval_ci import HeuristicJudge, MockProvider, load_suite

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "support_bot"


@pytest.fixture
def example_dir() -> Path:
    return EXAMPLE


@pytest.fixture
def cases():
    return load_suite(EXAMPLE / "golden.jsonl")


@pytest.fixture
def provider():
    return MockProvider.from_file(EXAMPLE / "kb.json")


@pytest.fixture
def judge():
    return HeuristicJudge()
