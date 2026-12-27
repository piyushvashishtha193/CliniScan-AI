import json

import pytest

from app.core.config import GEMINI_API_KEY
from app.schemas.soap import SOAPNote
from app.services import llm, notes
from app.services.redaction import Redaction

TRANSCRIPT = """Doctor: Kya problem hai?
Patient: <PERSON_1> hoon, teen din se fever aur sar dard hai.
Doctor: Paracetamol 650 din mein teen baar lijiye, 3 din. CBC test karwa lijiye."""

VALID = {
    "chief_complaint": "Fever and headache for 3 days",
    "subjective": {"history_of_present_illness": "<PERSON_1> has fever and headache for 3 days.",
                   "symptoms": ["fever", "headache"], "duration": "3 days"},
    "objective": {},
    "assessment": {},
    "plan": {"medications": [{"name": "Paracetamol", "dose": "650 mg", "frequency": "TDS", "duration": "3 days"}],
             "investigations": ["CBC"]},
}


def test_valid_json_becomes_soap_note(monkeypatch):
    monkeypatch.setattr(llm, "generate", lambda *a, **k: json.dumps(VALID))
    note = notes.generate_soap_note(TRANSCRIPT)
    assert isinstance(note, SOAPNote)
    assert note.plan.medications[0].name == "Paracetamol"
    assert note.objective.vitals == []
    assert note.disclaimer.startswith("AI-generated draft")


def test_invalid_reply_is_retried_with_the_error(monkeypatch):
    prompts = []

    def fake(prompt, **kwargs):
        prompts.append(prompt)
        return '{"chief_complaint": "Fever"}' if len(prompts) == 1 else "```json\n" + json.dumps(VALID) + "\n```"

    monkeypatch.setattr(llm, "generate", fake)
    note = notes.generate_soap_note(TRANSCRIPT)
    assert note.chief_complaint.startswith("Fever")
    assert "was not valid" in prompts[1]


def test_gives_up_after_two_bad_replies(monkeypatch):
    monkeypatch.setattr(llm, "generate", lambda *a, **k: "not json")
    with pytest.raises(ValueError):
        notes.generate_soap_note(TRANSCRIPT)


def test_restore_puts_real_names_back():
    note = SOAPNote.model_validate(VALID)
    restored = note.restore(Redaction(text="", mapping={"<PERSON_1>": "Ramesh Sharma"}))
    assert restored.subjective.history_of_present_illness.startswith("Ramesh Sharma")


def test_prompt_forbids_inventing():
    assert "Do NOT invent" in notes.PROMPT


@pytest.mark.skipif(not GEMINI_API_KEY, reason="needs GEMINI_API_KEY in .env")
def test_soap_live():
    try:
        note = notes.generate_soap_note(TRANSCRIPT, provider="gemini")
    except Exception as e:
        if llm._is_temporary(e):
            pytest.skip(f"Gemini unavailable right now: {e}")
        raise
    assert any("paracetamol" in m.name.lower() for m in note.plan.medications)


def test_patient_summary_is_masked_and_restored(monkeypatch):
    sent = {}

    def fake(prompt, **kwargs):
        sent["prompt"] = prompt
        return "<PERSON_1> ji, Paracetamol 650 din mein teen baar lijiye."

    monkeypatch.setattr(llm, "generate", fake)
    note = SOAPNote.model_validate(VALID).model_dump()
    note["subjective"]["history_of_present_illness"] = "Ramesh Sharma has fever for 3 days."
    text = notes.generate_patient_summary(note, ["Ramesh Sharma"], "hinglish")
    assert "Ramesh" not in sent["prompt"] and "Roman script" in sent["prompt"]
    assert text.startswith("Ramesh Sharma ji")


def test_patient_summary_masks_names_from_the_transcript(monkeypatch):
    from app.services import pipeline

    sent = {}
    monkeypatch.setattr(llm, "generate", lambda prompt, **k: sent.setdefault("p", prompt) and "<PERSON_9> ji, aaram kijiye.")
    transcript = [{"speaker": "Patient", "text": "Mera naam Ramesh Sharma hai."}]
    names = pipeline.names_in(transcript, "Sunita Verma")
    assert names == ["Sunita Verma", "Ramesh Sharma"]

    note = SOAPNote.model_validate(VALID).model_dump()
    note["subjective"]["history_of_present_illness"] = "Ramesh Sharma has fever."
    text = notes.generate_patient_summary(note, names)
    assert "Ramesh" not in sent["p"]
    assert text == "Sunita ji, aaram kijiye."  # unknown tag falls back to the patient's first name


def test_patient_summary_does_not_send_the_patient_to_herself(monkeypatch):
    """Regression: the model made up a tag for the doctor and the summary said "Sunita ko dikhane aaiye" to Sunita."""
    reply = "Namaste <PERSON_1>, meetha kam kijiye. Ek hafte baad report ke saath <PERSON_2> ko dikhane aaiye."
    sent = {}
    monkeypatch.setattr(llm, "generate", lambda prompt, **k: sent.setdefault("p", prompt) and reply)
    text = notes.generate_patient_summary(SOAPNote.model_validate(VALID).model_dump(), ["Sunita Verma"])
    assert text == "Namaste Sunita Verma, meetha kam kijiye. Ek hafte baad report ke saath doctor ko dikhane aaiye."
    assert "<PERSON_2>" not in sent["p"]  # an example tag in the prompt invites the model to use it


def test_patient_summary_never_greets_a_symptom(monkeypatch):
    """Regression: spaCy tagged "Diarrhea" in the note as a person and the summary said "Dear Diarrhea"."""
    from app.services.redaction import _trim_name_span

    sent = {}
    monkeypatch.setattr(llm, "generate", lambda prompt, **k: sent.setdefault("p", prompt) and "Dear <PERSON_1>, rest well.")
    note = SOAPNote.model_validate(VALID).model_dump()
    note["chief_complaint"] = "Diarrhea for three days"
    text = notes.generate_patient_summary(note, ["Piyush"], "english")
    assert "Diarrhea for three days" in sent["p"]            # symptom not masked
    assert "The patient is <PERSON_1>" in sent["p"]           # the model is told who the patient is
    assert text == "Dear Piyush, rest well."
    assert _trim_name_span("Diarrhea for three days", 0, 8) is None  # spaCy span on a symptom is dropped


def test_patient_summary_without_a_name(monkeypatch):
    sent = {}
    monkeypatch.setattr(llm, "generate", lambda prompt, **k: sent.setdefault("p", prompt) and "Aap aaram kijiye.")
    notes.generate_patient_summary(SOAPNote.model_validate(VALID).model_dump(), [], "hinglish")
    assert '"Aap"' in sent["p"]
