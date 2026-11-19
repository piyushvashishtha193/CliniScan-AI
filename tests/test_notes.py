import pytest

from app.core.config import GEMINI_API_KEY
from app.services import llm, notes


transcript = """
Doctor: Good morning. What brings you here today?
Patient: I have had headaches for the past three weeks.
Doctor: Do you have a fever?
Patient: No fever.
Doctor: I recommend staying hydrated and taking the prescribed medication.
"""


def test_import_works_without_key():
    # Importing must not need an API key (gemini.py used to raise on import).
    assert callable(llm.generate)


def test_summary_prompt_contains_transcript(monkeypatch):
    sent = {}
    monkeypatch.setattr(llm, "generate", lambda prompt, stage: sent.setdefault("prompt", prompt) and "ok")

    notes.generate_clinical_summary(transcript)

    assert "headaches for the past three weeks" in sent["prompt"]
    assert "Do NOT invent" in sent["prompt"]


@pytest.mark.skipif(not GEMINI_API_KEY, reason="needs GEMINI_API_KEY in .env")
def test_summary_live():
    summary = notes.generate_clinical_summary(transcript)
    assert "headache" in summary.lower()
