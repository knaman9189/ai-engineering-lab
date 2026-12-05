import io
import json
import urllib.error

import pytest

from llm_eval_ci import MockProvider, OpenAICompatibleProvider
from llm_eval_ci.providers import ProviderError


def test_mock_is_deterministic(provider):
    a = provider.complete("sys", "How much does the Pro plan cost per month?")
    b = provider.complete("sys", "How much does the Pro plan cost per month?")
    assert a.text == b.text and "$29" in a.text
    assert a.cost_usd > 0 and a.output_tokens > 0


def test_mock_reacts_to_prompt_instructions(provider):
    q = "When will my refund money arrive back on my card?"
    full = provider.complete("plain", q).text
    short = provider.complete("Answer in one sentence. Cite the page.", q).text
    assert "5-10 business days" in full
    assert "5-10 business days" not in short and "[source: billing/refunds]" in short


def test_mock_refuses_only_when_told_to(provider):
    q = "Are you HIPAA compliant?"
    assert "don't know" in provider.complete("If unsure, say you don't know.", q).text
    assert "fully supported" in provider.complete("Be helpful.", q).text


def test_mock_rejects_empty_kb():
    with pytest.raises(ValueError):
        MockProvider([])


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def ok_body(text="hello"):
    return FakeResponse(json.dumps({
        "choices": [{"message": {"content": text}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
    }).encode())


def http_error(code):
    return urllib.error.HTTPError("u", code, "err", {}, None)


def make(**kw):
    return OpenAICompatibleProvider("m", "key", price_in_per_m=1.0, price_out_per_m=2.0,
                                    sleep=lambda s: None, **kw)


def test_openai_retries_then_succeeds(monkeypatch):
    outcomes = [http_error(429), urllib.error.URLError("reset"), ok_body("hi")]

    def fake_urlopen(req, timeout):
        o = outcomes.pop(0)
        if isinstance(o, Exception):
            raise o
        return o

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    c = make(max_retries=3).complete("s", "u")
    assert c.text == "hi"
    assert c.cost_usd == pytest.approx((1000 * 1.0 + 500 * 2.0) / 1_000_000)


def test_openai_does_not_retry_client_errors(monkeypatch):
    calls = []

    def fake_urlopen(req, timeout):
        calls.append(1)
        raise http_error(401)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(ProviderError, match="401"):
        make().complete("s", "u")
    assert len(calls) == 1


def test_openai_gives_up_after_max_retries(monkeypatch):
    def fake_urlopen(req, timeout):
        raise http_error(503)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(ProviderError, match="3 attempts"):
        make(max_retries=2).complete("s", "u")


def test_openai_requires_key():
    with pytest.raises(ValueError):
        OpenAICompatibleProvider("m", "")
