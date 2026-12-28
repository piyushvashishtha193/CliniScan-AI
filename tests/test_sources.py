"""Where each line of a note was said."""

import json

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
                                     {"item": 5, "lines": [1, 2], "verdict": "denied"}]})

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


def test_numbers_that_were_not_said():
    assert sources.missing_numbers("Paracetamol, 650 mg, 3 times a day", [TALK[2]["text"]]) == []
    assert sources.missing_numbers("Paracetamol, 500 mg, 3 times a day", [TALK[2]["text"]]) == ["500"]
    assert sources.missing_numbers("Fever for 2 weeks", [TALK[1]["text"]]) == []
    assert sources.missing_numbers("Review in 24-48 hours, 250 mg", ["twenty four to forty eight hours", "two hundred"]) == ["250"]
    assert sources.missing_numbers("A 19-year-old, for 15 days", ["I'm nineteen", "pandrah din se"]) == []
    assert sources.missing_numbers("HbA1c, vitamin B12, 200 mg", ["do sau mg, sugar ka test"]) == []
