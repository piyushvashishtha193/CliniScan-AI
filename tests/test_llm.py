import json

import pytest

from app.services import llm


def test_unknown_provider_rejected():
    with pytest.raises(ValueError):
        llm.generate("hi", provider="openai")


def test_calls_are_traced(monkeypatch, tmp_path):
    trace = tmp_path / "trace.jsonl"
    monkeypatch.setattr(llm, "LLM_TRACE_FILE", str(trace))
    monkeypatch.setattr(llm, "_gemini", lambda prompt, json_mode, schema, model: "ok")
    llm.generate("hello", stage="unit", provider="gemini")

    def boom(*a):
        raise RuntimeError("down")  # not temporary: no retry, no fallback
    monkeypatch.setattr(llm, "_gemini", boom)
    with pytest.raises(RuntimeError):
        llm.generate("hello", stage="unit", provider="gemini")

    records = [json.loads(line) for line in trace.read_text().splitlines()]
    assert records[0]["ok"] is True and records[0]["model"] == llm.GEMINI_MODEL and "prompt" not in records[0]
    assert records[1]["ok"] is False and "down" in records[1]["error"]
    assert llm.read_trace.__call__  # newest-first reader exists


def test_ollama_request(monkeypatch):
    import httpx

    from app.schemas.soap import SOAPNote

    sent = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "{}"}}

    def fake_post(url, json, timeout):
        sent.update(url=url, body=json)
        return Resp()

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr(llm, "_trace", lambda *a: None)
    assert llm.generate("note please", provider="ollama", schema=SOAPNote) == "{}"
    assert sent["url"].endswith("/api/chat")
    assert sent["body"]["format"]["title"] == "SOAPNote"
    assert sent["body"]["options"]["temperature"] == 0
    assert sent["body"]["options"]["num_predict"] == llm.OLLAMA_MAX_ANSWER  # it can repeat itself without end


def test_ollama_gets_room_for_the_whole_conversation():
    """Regression: Ollama's default of 4096 tokens silently cuts off the start of a 10 minute visit."""
    assert llm._context_for("x" * 1000) == 4096
    assert llm._context_for("x" * 16000) >= 16000 / 3 + llm.OLLAMA_MAX_ANSWER
    with pytest.raises(RuntimeError, match="too long for the local model"):
        llm._context_for("x" * 60000)


class Overloaded(Exception):
    code = 503


def test_temporary_errors_are_retried(monkeypatch):
    calls = []

    def flaky(prompt, json_mode, schema, model):
        calls.append(1)
        if len(calls) < 3:
            raise Overloaded("model overloaded")
        return "ok"

    monkeypatch.setattr(llm, "_gemini", flaky)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    assert llm.generate("hi", provider="gemini") == "ok"
    assert len(calls) == 3
    assert llm.read_trace()[0]["attempts"] == 3


def test_other_errors_are_not_retried(monkeypatch):
    calls = []

    def bad_key(prompt, json_mode, schema, model):
        calls.append(1)
        raise ValueError("API key invalid")

    monkeypatch.setattr(llm, "_gemini", bad_key)
    with pytest.raises(llm.AIError, match="didn't accept the API key"):
        llm.generate("hi", provider="gemini")
    assert len(calls) == 1


def test_falls_back_to_next_model_when_overloaded(monkeypatch):
    class Missing(Exception):
        code = 404

    tried = []

    def busy_primary(prompt, json_mode, schema, model):
        tried.append(model)
        if model == "primary":
            raise Overloaded("high demand")
        if model == "gone":
            raise Missing("model not found")
        return f"answer from {model}"

    monkeypatch.setattr(llm, "GEMINI_MODEL", "primary")
    monkeypatch.setattr(llm, "GEMINI_FALLBACK_MODELS", ["gone", "backup"])
    monkeypatch.setattr(llm, "_gemini", busy_primary)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)

    assert llm.generate("hi", provider="gemini") == "answer from backup"
    assert tried == ["primary", "primary", "primary", "gone", "backup"]
    assert llm.read_trace()[0]["model"] == "backup"


def test_empty_gemini_reply_is_explained(monkeypatch):
    from types import SimpleNamespace

    from app.services import llm

    reply = SimpleNamespace(text=None, candidates=[SimpleNamespace(finish_reason="SAFETY")])
    client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **k: reply))
    monkeypatch.setattr(llm, "_get_client", lambda: client)
    with pytest.raises(RuntimeError, match="empty reply"):
        llm._gemini("hi", json_mode=False, schema=None, model="m")


def test_stuck_call_goes_straight_to_the_next_model(monkeypatch):
    import httpx

    class DeadlineExceeded(Exception):
        code = 504

    for error in (httpx.ReadTimeout("The read operation timed out"), DeadlineExceeded()):
        tried = []

        def main_model_stuck(prompt, json_mode, schema, model, error=error, tried=tried):
            tried.append(model)
            if model == llm.GEMINI_MODEL:
                raise error
            return "ok"

        monkeypatch.setattr(llm, "_gemini", main_model_stuck)
        monkeypatch.setattr(llm.time, "sleep", lambda s: pytest.fail("no waiting after a timeout"))
        assert llm.generate("hello", provider="gemini") == "ok"
        assert tried == [llm.GEMINI_MODEL, llm.GEMINI_FALLBACK_MODELS[0]]


def test_gemini_client_has_a_time_limit(monkeypatch):
    genai = pytest.importorskip("google.genai")
    made = {}
    monkeypatch.setattr(genai, "Client", lambda **kw: made.update(kw))
    monkeypatch.setattr(llm, "GEMINI_API_KEY", "test")
    monkeypatch.setattr(llm, "_client", None)
    llm._get_client()
    assert made["http_options"].timeout == int(llm.GEMINI_TIMEOUT * 1000)
