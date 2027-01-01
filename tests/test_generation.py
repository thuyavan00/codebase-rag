"""Generation requests without a model or external network."""

import io
import json
import urllib.error
import urllib.request

import pytest

from codebase_rag.generate import SYSTEM_PROMPT, generate_answer


@pytest.fixture
def calls(monkeypatch):
    for key in (
        "CRAG_OLLAMA_URL",
        "CRAG_OLLAMA_MODEL",
        "CRAG_LLM_BASE_URL",
        "CRAG_LLM_MODEL",
        "CRAG_LLM_API_KEY",
        "CRAG_LLM_TIMEOUT",
        "GEMINI_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    seen = []

    def respond(request, timeout):
        seen.append((request, timeout))
        return io.BytesIO(b'{"choices":[{"message":{"content":"  answer  "}}]}')

    monkeypatch.setattr(urllib.request, "urlopen", respond)
    return seen


def test_local_defaults(calls, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "unrelated")
    question = "  Где? Où? どうして？ ⚡ " * 100
    answer = generate_answer(question, [], provider="ollama")
    ((request, timeout),) = calls
    assert request.full_url == "http://localhost:11434/v1/chat/completions"
    assert request.get_method() == "POST"
    assert timeout == 180
    assert not request.has_header("Authorization")
    payload = json.loads(request.data)
    assert payload["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert payload["messages"][1]["role"] == "user"
    assert question in payload["messages"][1]["content"]
    assert payload["temperature"] == 0.1
    assert payload["model"] == answer.model == "qwen2.5-coder:3b"
    assert answer.text == "answer"


@pytest.mark.parametrize("suffix", ["", "/", "/v1/"])
def test_old_settings(calls, monkeypatch, suffix):
    monkeypatch.setenv("CRAG_OLLAMA_URL", "http://localhost:9000/proxy" + suffix)
    monkeypatch.setenv("CRAG_OLLAMA_MODEL", "old")
    assert generate_answer("?", [], provider="ollama").model == "old"
    assert calls[0][0].full_url == "http://localhost:9000/proxy/v1/chat/completions"


def test_custom_root_and_overrides(calls, monkeypatch):
    monkeypatch.setenv("CRAG_LLM_BASE_URL", "http://127.0.0.1:8000/v1/")
    monkeypatch.setenv("CRAG_LLM_MODEL", "new")
    monkeypatch.setenv("CRAG_LLM_TIMEOUT", "12.5")
    monkeypatch.setenv("GEMINI_API_KEY", "unrelated")
    assert generate_answer("?", [], provider="openai").model == "new"
    req, seconds = calls[0]
    assert req.full_url == "http://127.0.0.1:8000/v1/chat/completions"
    assert not req.has_header("Authorization")
    assert seconds == 12.5
    monkeypatch.setenv("CRAG_LLM_API_KEY", "custom")
    answer = generate_answer("?", [], provider="openai", model="override", timeout=7)
    req, seconds = calls[1]
    assert answer.model == json.loads(req.data)["model"] == "override"
    assert req.get_header("Authorization") == "Bearer custom"
    assert seconds == 7


def test_hosted_demo(calls, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "demo")
    monkeypatch.setenv("CRAG_LLM_MODEL", "demo-model")
    generate_answer("?", [], provider="openai")
    req, _ = calls[0]
    assert (
        req.full_url == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    )
    assert req.get_header("Authorization") == "Bearer demo"


def test_no_implicit_cloud_call(calls):
    with pytest.raises(RuntimeError, match="CRAG_LLM_MODEL"):
        generate_answer("?", [], provider="openai")
    with pytest.raises(RuntimeError, match="CRAG_LLM_API_KEY"):
        generate_answer("?", [], provider="openai", model="demo")
    assert not calls


def test_local_model_precedence(calls, monkeypatch):
    monkeypatch.setenv("CRAG_LLM_MODEL", "new")
    monkeypatch.setenv("CRAG_OLLAMA_MODEL", "old")
    monkeypatch.setenv("CRAG_LLM_API_KEY", "other")
    assert generate_answer("?", [], provider="ollama").model == "new"
    assert not calls[0][0].has_header("Authorization")


@pytest.mark.parametrize("timeout", ["0", "-1", "nan", "inf", "oops"])
def test_bad_timeout_before_send(calls, monkeypatch, timeout):
    monkeypatch.setenv("CRAG_LLM_TIMEOUT", timeout)
    with pytest.raises(ValueError):
        generate_answer("?", [], provider="ollama")
    assert not calls


def test_failure_does_not_replay_or_change_provider(calls, monkeypatch):
    def fail(req, timeout):
        calls.append(req.full_url)
        raise urllib.error.HTTPError(req.full_url, 503, "unavailable", {}, io.BytesIO())

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    with pytest.raises(RuntimeError, match="503"):
        generate_answer("?", [], provider="ollama")
    assert calls == ["http://localhost:11434/v1/chat/completions"]
