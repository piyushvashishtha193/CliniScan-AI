"""
Real AI results that were saved earlier (by eval/demo_saved.py), for the moments when the AI is busy in the public demo.

Only in the demo, and only for exactly what they were made from: the same conversation, the same note lines, the same plan, or one of the
sample reports with one of the example questions. For everything else there is no saved result, and the visitor is asked to try again
later. The page always says that it shows a saved result.
"""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from app.core import config
from app.schemas.soap import SOAPNote
from app.services import llm, notes, rag, sources

FILE = Path(__file__).resolve().parents[2] / "samples" / "saved_results.json"


@lru_cache(maxsize=1)
def _file():
    return json.loads(FILE.read_text(encoding="utf-8"))


def or_saved(ask_ai, find):
    """(result, False) from the AI. If the AI fails: (saved result, True) if `find` has one, else the error is passed on."""
    try:
        return ask_ai(), False
    except llm.AIError:
        earlier = find()
        if earlier is None:
            raise
        return earlier, True


def fingerprint(utterances):
    """Of a conversation with its Doctor/Patient labels, as stored with a visit."""
    return hashlib.sha256("\n".join(f"{u['speaker']}: {u['text']}" for u in utterances).encode()).hexdigest()


def _visits():
    return list(_file()["visits"].values()) if config.DEMO_MODE else []


def _drafts():
    """Notes that are in the demo from the start. The AI didn't write them, only what comes after them."""
    return list(_file()["drafts"].values()) if config.DEMO_MODE else []


def _same_talk(visits, utterances):
    said = fingerprint(utterances)
    return next((v for v in visits if v["conversation"] == said), None)


def speakers(transcript):
    """Who is the doctor in this saved transcript (a path in samples/)? {label: role} or None."""
    return next((v["speakers"] for v in _visits() if v["transcript"] == Path(transcript).name), None)


def note(utterances):
    visit = _same_talk(_visits(), utterances)
    return SOAPNote.model_validate(visit["note"]) if visit else None


def note_sources(utterances, soap):
    """Where each line was said. Not if the note has a line that the saved one didn't have."""
    visit = _same_talk(_visits() + _drafts(), utterances)
    lines = [text for _, text in sources.note_lines(soap)]
    if not visit or not set(lines) <= set(visit["sources"]):
        return None
    return {text: visit["sources"][text] for text in lines}


def instructions(soap, names, language):
    """Only for a note with the same diagnosis and plan: a changed dose must never meet the old instructions."""
    plan = notes.plan_items(soap)
    text = next((v["instructions"][language] for v in _visits() + _drafts() if v["instructions"] and notes.plan_items(v["note"]) == plan), None)
    return notes.greet(text, names, language) if text else None


def answer(sample, question):
    """sample: file name of the sample report that is the patient's only report, else None."""
    found = _file()["reports"].get(sample, {}).get(question.strip()) if config.DEMO_MODE else None
    if not found:
        return None
    return rag.Answer(found["answer"], [s | {"filename": sample} for s in found["sources"]], found["sent"], found["masked"])
