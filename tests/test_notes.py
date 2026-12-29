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


def test_the_doctors_instructions_come_before_the_plan(monkeypatch):
    """Regression: "I've got a vaporiser" became "advice: continue vaping". The model copies the doctor's instructions first."""
    prompts = []
    reply = {"doctor_orders": ["CBC test karwa lijiye."], **VALID}
    monkeypatch.setattr(llm, "generate", lambda prompt, **k: prompts.append((prompt, k["schema"])) or json.dumps(reply))
    note = notes.generate_soap_note(TRANSCRIPT)
    prompt, schema = prompts[0]
    assert list(schema.model_json_schema()["properties"])[0] == "doctor_orders" and "disclaimer" not in schema.model_fields
    assert prompt.index('"doctor_orders": {') < prompt.index('"plan": {')
    assert "doctor_orders" not in note.model_dump() and note.disclaimer


@pytest.mark.parametrize("said, dose, kept", [
    ("Dolo 650, din mein do baar", "1 tablet", None), ("Dolo 650, din mein do baar", "one tab", None), ("Dolo ki ek goli, do baar", "1 tablet", "1 tablet"),
    ("Take one tablet twice a day", "1 tablet", "1 tablet"), ("Dolo 650, din mein do baar", "650 mg", "650 mg")])
def test_a_number_of_tablets_that_nobody_said_is_left_out(monkeypatch, said, dose, kept):
    medicine = {"name": "Dolo 650", "dose": dose, "frequency": "twice a day"}
    reply = json.dumps(VALID | {"plan": VALID["plan"] | {"medications": [medicine]}})
    monkeypatch.setattr(llm, "generate", lambda *a, **k: reply)
    assert notes.generate_soap_note(f"Doctor: {said}").plan.medications[0].dose == kept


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
    with pytest.raises(llm.AIError):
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
        if llm._is_temporary(e.__cause__ or e):
            pytest.skip(f"Gemini unavailable right now: {e.__cause__ or e}")
        raise
    assert any("paracetamol" in m.name.lower() for m in note.plan.medications)


GOOD = ["Aapko bukhaar aur sar dard hai, 3 din se.", "Paracetamol 650 mg din mein teen baar, 3 din tak lijiye.", "CBC test karwaiye."]


def fake_lines(monkeypatch, *replies):
    """The LLM answers with these lists of lines, one after the other. Returns the prompts it got."""
    prompts, replies = [], list(replies)

    def fake(prompt, **kwargs):
        prompts.append(prompt)
        return json.dumps({"lines": replies.pop(0) if len(replies) > 1 else replies[0]})

    monkeypatch.setattr(llm, "generate", fake)
    return prompts


def summary(names=("Sunita Verma",), language="hinglish", **changes):
    return notes.generate_patient_summary({**SOAPNote.model_validate(VALID).model_dump(), **changes}, list(names), language)


def test_patient_summary_greets_the_patient_without_sending_the_name(monkeypatch):
    prompts = fake_lines(monkeypatch, GOOD)
    assert summary(["Ramesh Sharma"]) == "Namaste Ramesh Sharma,\n" + "\n".join(GOOD)
    assert "Ramesh" not in prompts[0] and "Roman script" in prompts[0]
    assert "2. Medicine: Paracetamol, 650 mg, TDS, 3 days" in prompts[0] and len(prompts) == 1
    assert summary([]) == "\n".join(GOOD)


def test_patient_summary_masks_names_from_the_transcript(monkeypatch):
    from app.services import pipeline

    names = pipeline.names_in([{"speaker": "Patient", "text": "Mera naam Ramesh Sharma hai."}], "Sunita Verma")
    assert names == ["Sunita Verma", "Ramesh Sharma"]
    prompts = fake_lines(monkeypatch, [GOOD[0], "<PERSON_1> ke saath aaiye."])
    text = summary(names, plan={"follow_up": "Come with Ramesh Sharma"})
    assert "Ramesh" not in prompts[0] and text.endswith("Ramesh Sharma ke saath aaiye.")


def test_patient_summary_does_not_send_the_patient_to_herself(monkeypatch):
    """Regression: the model made up a tag for the doctor and the summary said "Sunita ko dikhane aaiye" to Sunita."""
    prompts = fake_lines(monkeypatch, [GOOD[0], "Ek hafte baad report ke saath <PERSON_2> ko dikhane aaiye."])
    text = summary(plan={"follow_up": "One week later with reports"})
    assert text.endswith("Ek hafte baad report ke saath doctor ko dikhane aaiye.") and text.count("Sunita") == 1
    assert "<PERSON_2>" not in prompts[0]  # an example tag in the prompt invites the model to use it


def test_patient_summary_never_greets_a_symptom(monkeypatch):
    """Regression: spaCy tagged "Diarrhea" in the note as a person and the summary said "Dear Diarrhea"."""
    from app.services.redaction import _trim_name_span

    prompts = fake_lines(monkeypatch, ["You have had diarrhea for three days.", *GOOD[1:]])
    text = summary(["Piyush"], "english", chief_complaint="Diarrhea for three days")
    assert "1. Problem: Diarrhea for three days" in prompts[0]  # symptom not masked
    assert text.startswith("Dear Piyush,\n")
    assert _trim_name_span("Diarrhea for three days", 0, 8) is None  # spaCy span on a symptom is dropped


@pytest.mark.parametrize("line, problem", [
    ("Paracetamol 650 mg subah, dopahar aur raat ko, 3 din tak lijiye.", "a time of day"),
    ("Paracetamol 650 mg din mein teen baar lijiye, 5 din tak.", "adds the number 5"),
    ("Paracetamol din mein teen baar, 3 din tak lijiye.", "leaves out 650"),
    ("Crocin 650 mg din mein teen baar, 3 din tak lijiye.", "leaves out the medicine name Paracetamol"),
    ("Paracetamol 650 mg ki ek goli din mein teen baar, 3 din tak lijiye.", "a number of tablets"),
    ("Paracetamol 650 mg din mein teen baar 3 din lijiye. ORS bhi peete rahiye.", "more than one sentence"),
    ("Paracetamol 650 mg din mein teen baar, 3 din tak lijiye, chakkar aaye toh turant aaiye.", "urgency"),
])
def test_anything_added_or_left_out_is_corrected(monkeypatch, line, problem):
    """Regression: the instructions had times of day, foods and warning signs that no doctor had said."""
    prompts = fake_lines(monkeypatch, [GOOD[0], line, GOOD[2]], GOOD)
    assert summary().split("\n")[1:] == GOOD
    assert "line 2" in prompts[1] and problem in prompts[1] and "line 1" not in prompts[1].split("previous reply")[1]


def test_a_line_that_stays_wrong_becomes_the_notes_own_words(monkeypatch):
    fake_lines(monkeypatch, [GOOD[0], GOOD[1], "Agar tabiyat kharab ho toh turant CBC karwaiye."])
    assert summary().split("\n")[1:] == [GOOD[0], GOOD[1], "Test: CBC"]
    monkeypatch.setattr(llm, "generate", lambda *a, **k: "not json")
    assert summary(language="english").split("\n")[2:] == ["Medicine: Paracetamol, 650 mg, TDS, 3 days", "Tests: CBC"]


def test_words_of_the_note_are_allowed():
    ok = [("Medicine", "Pan D, 40 mg, 1-0-1, 5 days", "Pan D 40 mg subah aur raat ko, 5 din tak lijiye."),
          ("Tests", "CBC if fever continues", "Agar bukhaar rahe toh CBC karwaiye."),
          ("Advice", "Come back at once if breathing is difficult", "Saans mein takleef ho toh turant aaiye."),
          ("Follow-up", "After 2 weeks", "Do hafte baad aaiye.")]
    assert [notes._problems(*x) for x in ok] == [[]] * len(ok)


def test_no_plan_means_no_instructions(monkeypatch):
    """Regression: for a note without a plan the model invented ORS, khichdi and danger signs."""
    monkeypatch.setattr(llm, "generate", lambda *a, **k: pytest.fail("nothing to reword, so no LLM call"))
    with pytest.raises(notes.NothingToTell, match="nothing to tell"):
        summary(plan={})


def test_a_dose_is_not_said_twice_in_the_instructions():
    note = json.loads(json.dumps(VALID)) if isinstance(VALID, dict) else json.loads(VALID)
    note["plan"]["medications"] = [{"name": "metformin 500", "dose": "500", "frequency": "twice a day"}, {"name": "Telmisartan", "dose": "40 mg"}]
    medicines = [text for kind, text in notes.plan_items(SOAPNote.model_validate(note)) if kind == "Medicine"]
    assert medicines == ["metformin 500, twice a day", "Telmisartan, 40 mg"]
