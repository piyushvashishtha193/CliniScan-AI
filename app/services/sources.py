"""
Where was it said? For each line of a note, the lines of the conversation that it comes from.

This is a separate step after the note, so that it can't change the note. The LLM only gives line numbers; the words shown to
the doctor always come from the stored conversation. A note line without a source is shown as such: it may be made up.
"""

import logging
import re

from pydantic import BaseModel, ValidationError, model_validator

from app.services import llm, notes, redaction

logger = logging.getLogger(__name__)

MAX_LINES = 5
# qwen2.5:3b pointed to the wrong sentence for more than half of the lines of a short visit. A wrong proof is worse than none.
PROVIDERS = ("gemini",)
# A line like "No fever" or "Patient denies fever"
NEGATIVE = re.compile(r"(?:the )?(?:patient |he |she )?(?:has |had |reports |reported |confirms )?(?:no|not|never|without|denies|denied|nil)\b", re.IGNORECASE)
TENS = {"twenty": 20, "bees": 20, "thirty": 30, "tees": 30, "forty": 40, "chalis": 40, "fifty": 50, "pachas": 50, "pachaas": 50, "sixty": 60,
        "seventy": 70, "eighty": 80, "ninety": 90,
        "eleven": 11, "gyarah": 11, "twelve": 12, "barah": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "pandrah": 15, "sixteen": 16,
        "seventeen": 17, "eighteen": 18, "nineteen": 19}
_ONES = "|".join(notes.NUMBER_WORDS)
_LARGE = re.compile(rf"\b(?:(?P<tens>{'|'.join(TENS)})(?:[\s-]+(?P<ones>one|two|three|four|five|six|seven|eight|nine))?|(?:(?P<hundreds>{_ONES})\s+)?(?:hundred|sau))\b")

PROMPT = """Below are the numbered lines of a doctor's consultation (English, Hindi or Hinglish), and the numbered items of the note about it.
For each item, give the numbers of the conversation lines that are about it, the clearest first (as few as needed, at most {max_lines}), and a verdict:
- "said": these lines say the item.
- "opposite": these lines say the opposite of the item. Example: the item is "fever", and the patient answers "no" when asked about fever.
  The items "No fever", "No complaints of fever or cough" and "Denies fever" are "said" by the same lines: the patient's "no" is what they say.
  They are "opposite" only if the patient does have it.
- "missing": no line says it. Then give no lines.

Rules:
- A line counts only if it really says the item, in any language. A line about the same topic is not enough.
- If the item holds several facts, give the lines for each of them.
- If a question and its answer say it together ("Any allergies?" "Yes, penicillin"), give both.
- For advice, medicines, tests and follow-up, give the lines where the doctor says them.
- Don't guess. An item that nobody talks about is "missing".

Return JSON only, with one entry for each of the {count} items: {{"items": [{{"item": 1, "lines": [4, 5], "verdict": "said"}}]}}

Conversation:
{conversation}

Items of the note:
{items}
"""


class _Found(BaseModel):
    item: int | str  # Gemini often gives the text of the item instead of its number
    lines: list[int] = []
    verdict: str = "said"


class _Reply(BaseModel):
    items: list[_Found]

    @model_validator(mode="before")
    @classmethod
    def _only_the_list(cls, value):
        return {"items": value} if isinstance(value, list) else value  # gemini-3.5-flash-lite sometimes leaves out {"items": ...}


def note_lines(note):
    """The note as (heading, text), one for each thing the doctor may want to check."""
    n = note if isinstance(note, dict) else note.model_dump()
    s, o, a, p = n["subjective"], n["objective"], n["assessment"], n["plan"]
    history = [x.strip() for x in re.split(r"(?<=[.!?])\s+(?=[A-Z])", s["history_of_present_illness"] or "") if x.strip()]
    meds = [", ".join(m[k] for k in ("name", "dose", "frequency", "duration", "instructions") if m.get(k)) for m in p["medications"]]
    groups = [("Chief complaint", [n["chief_complaint"]]), ("History", history), ("Symptoms", s["symptoms"]), ("Duration", [s.get("duration")]),
              ("Past history", s["past_history"]), ("Already taking", s["current_medications"]), ("Allergies", s["allergies"]),
              ("Vitals", o["vitals"]), ("Examination", o["examination_findings"]), ("Diagnosis", a["provisional_diagnosis"]),
              ("Other possibilities", a["differential_diagnosis"]), ("Medicines", meds), ("Investigations", p["investigations"]),
              ("Advice", p["advice"]), ("Follow-up", [p.get("follow_up")])]
    return [(heading, text) for heading, texts in groups for text in texts if text]


def find_sources(utterances, note, patient_name="", analyzer=None, provider=None):
    """
    {text of a note line: {"lines": [indexes of utterances], "denied": True if they say the opposite}}, no lines if nobody said it.
    Everything is masked before it is sent.
    """
    items = list(dict.fromkeys(text for _, text in note_lines(note)))
    redactor = redaction.Redactor(analyzer, known_names=[patient_name] if patient_name else [])
    masked = redactor.redact_many([u["text"] for u in utterances])
    # The note is masked with the names found in the conversation, not with spaCy, which takes capitalised symptoms for people
    names = [v for tag, v in redactor.mapping.items() if tag.startswith("<PERSON_")]
    masked_items = redaction.Redactor(known_names=names + ([patient_name] if patient_name else [])).redact_many(items)

    prompt = PROMPT.format(
        max_lines=MAX_LINES, count=len(items),
        conversation="\n".join(f"{i}. {u['speaker']}: {t}" for i, (u, t) in enumerate(zip(utterances, masked, strict=True), 1)),
        items="\n".join(f"{i}. {t}" for i, t in enumerate(masked_items, 1)))
    reply = llm.generate(prompt, stage="llm_sources", json_mode=True, schema=_Reply, provider=provider)
    try:
        found = {_plain(f.item): f for f in _Reply.model_validate_json(notes._strip_fences(reply)).items}
    except ValidationError as e:
        logger.error("The answer with the sources isn't valid: %s", e)
        raise llm.AIError from e
    if unknown := [name for name in found if not name.isdigit() and name not in {_plain(t) for t in masked_items}]:
        logger.error("The answer with the sources has %d items that aren't in the note.", len(unknown))
        raise llm.AIError
    out = {}
    for i, (item, masked_item) in enumerate(zip(items, masked_items, strict=True), 1):
        f = found.get(str(i)) or found.get(_plain(masked_item))
        lines = [n - 1 for n in dict.fromkeys(f.lines) if 1 <= n <= len(utterances)][:MAX_LINES] if f and f.verdict != "missing" else []
        out[item] = {"lines": lines, "denied": bool(lines) and _opposite(f.verdict, item)}
    return out


def _opposite(verdict, item):
    """If the model still says "denied" for "No fever", it means that the patient denied the fever. That is what the note says."""
    return verdict == "opposite" or (verdict == "denied" and not NEGATIVE.match(item))


def _plain(item):
    """The number of an item, or its text as Gemini may copy it: "2. Fever." is "fever"."""
    return re.sub(r"^\d+\.\s+", "", str(item).strip()).rstrip(" .").lower()


def missing_numbers(item, texts):
    """Doses and values of a note line that its source lines don't say: "500 mg" from a line without 500 has to be checked."""
    digits, _ = notes._numbers(re.sub(r"\b(?:Hb)?A1c\b|\b[A-Z]\d+\b", " ", item))
    said = " ".join(texts)
    said_digits, said_words = notes._numbers(said)
    large = {str(TENS[m["tens"]] + int(notes.NUMBER_WORDS.get(m["ones"], 0)) if m["tens"] else 100 * int(notes.NUMBER_WORDS.get(m["hundreds"], 1)))
             for m in _LARGE.finditer(said.lower())}
    return sorted(digits - said_digits - said_words - large, key=float)
