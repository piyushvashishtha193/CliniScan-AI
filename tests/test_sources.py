"""Where each line of a note was said."""

import json

import pytest

from app.services import llm, sources

TALK = [{"speaker": s, "start": i * 5.0, "end": i * 5.0 + 4, "text": t} for i, (s, t) in enumerate([
    ("Doctor", "Namaste, kya takleef hai?"),
    ("Patient", "Mera naam Sunita Verma hai, do hafte se bukhar hai."),
    ("Doctor", "Paracetamol 650 din mein teen baar lijiye."),
])]
NOTE = {"chief_complaint": "Fever", "subjective": {"history_of_present_illness": "Sunita Verma has fever. It began 2 weeks ago.", "symptoms": ["fever"],
        "duration": "2 weeks", "past_history": [], "current_medications": [], "allergies": []},
        "objective": {"vitals": [], "examination_findings": []}, "assessment": {"provisional_diagnosis": ["Dengue"], "differential_diagnosis": []},
        "plan": {"medications": [{"name": "Paracetamol", "dose": "650 mg", "frequency": "3 times a day", "duration": None, "instructions": None}],
                 "investigations": [], "advice": [], "follow_up": None}}


def test_note_lines():
    assert sources.note_lines(NOTE) == [
        ("Chief complaint", "Fever"), ("History", "Sunita Verma has fever."), ("History", "It began 2 weeks ago."), ("Symptoms", "fever"),
        ("Duration", "2 weeks"), ("Diagnosis", "Dengue"), ("Medicines", "Paracetamol, 650 mg, 3 times a day")]


def test_only_real_line_numbers_are_kept_and_names_are_masked(monkeypatch):
    prompts = []

    def fake(prompt, **k):
        prompts.append(prompt)
        return json.dumps({"items": [{"item": 1, "lines": [2, 2]}, {"item": 2, "lines": [2, 99, 0]}, {"item": 6, "lines": [], "verdict": "missing"},
                                     {"item": 5, "lines": [1, 2], "verdict": "opposite"}]})

    monkeypatch.setattr(llm, "generate", fake)
    found = sources.find_sources(TALK, NOTE, "Sunita Verma")
    said, nothing = {"lines": [1], "denied": False}, {"lines": [], "denied": False}
    assert found["Fever"] == said and found["Sunita Verma has fever."] == said
    assert found["2 weeks"] == {"lines": [0, 1], "denied": True}
    assert found["Dengue"] == nothing and found["Paracetamol, 650 mg, 3 times a day"] == nothing  # said to be missing, or left out
    assert "Sunita" not in prompts[0] and "Verma" not in prompts[0]


def test_an_answer_that_is_only_the_list_is_accepted(monkeypatch):
    monkeypatch.setattr(llm, "generate", lambda *a, **k: '[{"item": 1, "lines": [2], "verdict": "said"}]')
    assert sources.find_sources(TALK, NOTE)["Fever"] == {"lines": [1], "denied": False}


def test_an_answer_with_the_text_of_an_item_is_accepted(monkeypatch):
    items = [{"item": "Fever", "lines": [2]}, {"item": "<PERSON_1> has fever", "lines": ["2"]}, {"item": "5", "lines": [2]}, {"item": "7. Paracetamol, 650 mg, 3 times a day", "lines": [3]}]
    monkeypatch.setattr(llm, "generate", lambda *a, **k: json.dumps({"items": items}))
    found = sources.find_sources(TALK, NOTE, "Sunita Verma")
    assert {text: source["lines"] for text, source in found.items() if source["lines"]} == {
        "Fever": [1], "fever": [1], "Sunita Verma has fever.": [1], "2 weeks": [1], "Paracetamol, 650 mg, 3 times a day": [2]}
    items.append({"item": "Malaria", "lines": [1]})  # isn't in the note: the answer can't be trusted
    with pytest.raises(llm.AIError):
        sources.find_sources(TALK, NOTE, "Sunita Verma")


def test_numbers_that_were_not_said():
    assert sources.missing_numbers("Paracetamol, 650 mg, 3 times a day", [TALK[2]["text"]]) == []
    assert sources.missing_numbers("Paracetamol, 500 mg, 3 times a day", [TALK[2]["text"]]) == ["500"]
    assert sources.missing_numbers("Fever for 2 weeks", [TALK[1]["text"]]) == []
    assert sources.missing_numbers("Review in 24-48 hours, 250 mg", ["twenty four to forty eight hours", "two hundred"]) == ["250"]
    assert sources.missing_numbers("A 19-year-old, for 15 days", ["I'm nineteen", "pandrah din se"]) == []
    assert sources.missing_numbers("HbA1c, vitamin B12, 200 mg", ["do sau mg, sugar ka test"]) == []
    assert sources.missing_numbers("Amlodipine 5mg", ["amlodipine paach le raha tha"]) == []  # as Whisper writes "paanch"


@pytest.mark.parametrize("item, verdict, denied", [
    ("Fever", "opposite", True), ("Fever", "denied", True), ("Fever", "said", False), ("No fever", "opposite", True),
    ("No complaints of chest pain, shortness of breath, or dizziness.", "denied", False), ("Patient denies fever.", "denied", False),
    ("Denies fever", "denied", False), ("Patient has no allergies", "denied", False), ("Nocturia", "denied", True), ("Notes chest pain", "denied", True)])
def test_a_no_in_the_note_is_not_the_opposite_of_the_patients_no(monkeypatch, item, verdict, denied):
    monkeypatch.setattr(llm, "generate", lambda *a, **k: json.dumps({"items": [{"item": 1, "lines": [2], "verdict": verdict}]}))
    assert sources.find_sources(TALK, NOTE | {"chief_complaint": item})[item] == {"lines": [1], "denied": denied}
