"""The judge's evidence is checked by code: a quote has to be in the consultation, and a plan has to come from the doctor."""

import json

from app.services import llm
from eval.judge import judge_note, quoted

DIALOGUE = """Doctor: Um, make sure you're well hydrated, so uh drinking fluids.
Patient: I've just been having soups and, uh, light foods. I take Metformin.
Patient: And there's another one, Lisinopril."""


NOTE = {"plan": {"advice": ["Drink fluids", "Eat light foods"]}, "history": "Eats light foods. Has asthma."}


def test_quotes_are_looked_up():
    assert quoted("make sure you're well hydrated, drinking fluids", DIALOGUE)
    assert quoted("I take Metformin ... another one, Lisinopril", DIALOGUE)
    assert not quoted("you should eat light foods for three days", DIALOGUE)
    assert not quoted("", DIALOGUE) and not quoted("...", DIALOGUE)


def test_advice_needs_the_doctors_own_words(monkeypatch):
    fact = {"supported": True, "said_by": "Doctor"}
    reply = {"facts": [{**fact, "fact": "Drink fluids", "section": "plan.advice", "quote": "well hydrated, so drinking fluids"},
                       {**fact, "fact": "Eat light foods", "section": "plan.advice", "quote": "having soups and light foods"},
                       {**fact, "fact": "Eats light foods", "section": "subjective", "quote": "having soups and light foods"},
                       {**fact, "fact": "Has asthma", "section": "subjective", "quote": "I have had asthma since childhood"},
                       {**fact, "supported": False, "fact": "Mother has hay fever", "section": "subjective", "quote": ""}],
             "key_points": [{"point": "Hydration", "note_quote": "Drink fluids", "covered": True},
                            {"point": "Father has asthma", "note_quote": "father: asthma", "covered": True}]}
    monkeypatch.setattr(llm, "generate", lambda *a, **k: json.dumps(reply))
    facts, points = judge_note(DIALOGUE, json.dumps(NOTE), ["Hydration", "Father has asthma"])
    assert [f["supported"] for f in facts] == [True, False, True, False]  # the hay fever isn't in the note, so it isn't its mistake
    assert [p["covered"] for p in points] == [True, False]
