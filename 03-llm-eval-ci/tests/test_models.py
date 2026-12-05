import json

import pytest

from llm_eval_ci import RunResult, SuiteError, load_suite


def write(tmp_path, lines):
    p = tmp_path / "suite.jsonl"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def test_example_suite_loads(cases):
    assert len(cases) == 12
    assert cases[0].id == "refund-window"
    assert all(c.min_judge_score in range(1, 6) for c in cases)


def test_comments_and_blank_lines_ignored(tmp_path):
    p = write(tmp_path, ["# comment", "", json.dumps({"id": "a", "input": "q", "reference": "r"})])
    assert [c.id for c in load_suite(p)] == ["a"]


@pytest.mark.parametrize("row, message", [
    ({"input": "q", "reference": "r"}, "'id'"),
    ({"id": "a", "input": "", "reference": "r"}, "'input'"),
    ({"id": "a", "input": "q", "reference": "r", "checks": {"typo": 1}}, "unknown checks"),
    ({"id": "a", "input": "q", "reference": "r", "checks": {"max_words": 0}}, "max_words"),
    ({"id": "a", "input": "q", "reference": "r", "checks": {"must_include": "x"}}, "must_include"),
    ({"id": "a", "input": "q", "reference": "r", "min_judge_score": 7}, "min_judge_score"),
])
def test_invalid_rows_rejected(tmp_path, row, message):
    with pytest.raises(SuiteError, match=message):
        load_suite(write(tmp_path, [json.dumps(row)]))


def test_duplicate_ids_rejected(tmp_path):
    row = json.dumps({"id": "a", "input": "q", "reference": "r"})
    with pytest.raises(SuiteError, match="duplicate"):
        load_suite(write(tmp_path, [row, row]))


def test_bad_json_reports_line_number(tmp_path):
    with pytest.raises(SuiteError, match="line 2"):
        load_suite(write(tmp_path, ["# header", "{not json"]))


def test_empty_and_missing_suite(tmp_path):
    with pytest.raises(SuiteError, match="empty"):
        load_suite(write(tmp_path, ["# only a comment"]))
    with pytest.raises(SuiteError, match="not found"):
        load_suite(tmp_path / "nope.jsonl")


def test_results_file_validation():
    with pytest.raises(SuiteError):
        RunResult.from_json('{"cases": [{"bogus": 1}]}')
