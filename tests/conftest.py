import pytest


@pytest.fixture(autouse=True)
def _no_log_files(monkeypatch, tmp_path):
    """Keep tests from writing latency/trace logs into the real data/ folder."""
    from app.core import logging as app_logging
    from app.services import llm

    monkeypatch.setattr(app_logging, "LATENCY_LOG_FILE", str(tmp_path / "latency.jsonl"))
    monkeypatch.setattr(llm, "LLM_TRACE_FILE", str(tmp_path / "trace.jsonl"))
