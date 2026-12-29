"""SOAP note generation, validated against app/schemas/soap.py with one retry."""

import json
import logging
import re

from pydantic import BaseModel, Field, ValidationError, create_model

from app.core import config
from app.schemas.soap import SOAPNote
from app.services import llm, redaction
from app.services.export import med_title

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 2

PROMPT = """You are a clinical documentation assistant for Indian outpatient (OPD) consultations.

Write a SOAP note from the consultation transcript below. The transcript may be
in English, Hindi or Hinglish; write the note in clear clinical English.

Rules:
- Use ONLY information stated in the transcript. Do NOT invent symptoms, findings,
  diagnoses, medications, doses or advice.
- If something was not discussed, leave that list empty or the field null. Don't write "none" or "not reported".
- chief_complaint is what this visit is mainly about: the problem that the doctor examines, treats or changes something for today.
  A problem that has got better is only history: write it last in history_of_present_illness, not in chief_complaint or symptoms.
  Begin history_of_present_illness with today's problem.
- Vitals and examination findings go in "objective" only if they were said aloud.
- A diagnosis goes in "assessment" only if the doctor stated it or clearly implied it.
- Medicines the patient already took go in subjective.current_medications;
  medicines the doctor prescribes go in plan.medications.
- If the patient says they missed, forgot, stopped or changed a medicine, keep its dose and frequency in
  subjective.current_medications and add this after them in parentheses, in English, with the time the patient gave.
  Only if it was said, never guess: a medicine that "didn't help" was not said to be stopped.
- Start with "doctor_orders": copy, word for word, each sentence in which the DOCTOR tells the patient what to take, do or avoid,
  which test to have, or when to come back. Leave out questions, and polite or encouraging remarks about what the patient already does.
- Everything in "plan" must come from "doctor_orders". What the patient already does, eats or takes belongs in "subjective".
- "dose" is what is taken at ONE time, "frequency" is how many times. "Two tablets a day, one in the morning and one at night" is
  dose "1 tablet", frequency "twice a day", never 2 tablets twice a day. When the doctor corrects a dose, write only the last version.
- Write how often and how long the way the doctor said it, and leave it null if it wasn't said: "regular" is not "as needed".
- Illnesses that a family member has go in subjective.past_history, as "Family: ...". Leave out what was only asked about.
- Keep placeholders like <PERSON_1> or <PHONE_1> exactly as they are.

Return JSON only, matching this schema:
{schema}

Transcript:
{transcript}
"""


# What the LLM fills in: the doctor's own instructions first, then the note. Writing them down first keeps the plan to what the
# doctor said: without it, "I've got a vaporiser" and "I wish you all the best" became "advice: continue vaping".
NoteDraft = create_model("NoteDraft", doctor_orders=(list[str], Field(default=[], description="The doctor's own sentences, copied")),
                         **{name: (field.annotation, field) for name, field in SOAPNote.model_fields.items() if name != "disclaimer"})


TABLETS = r"(?:tab(?:let)?s?|cap(?:sule)?s?|pills?|goli(?:y\w+)?)"
NUMBER_OF_TABLETS = re.compile(rf"\W*(?:\d+|half|one|two|ek|do|aadhi)\s*{TABLETS}\W*", re.IGNORECASE)


def _without_invented_tablets(note, transcript):
    """"Dolo 650, din mein do baar" became "1 tablet, twice a day" in some notes. If nobody spoke of tablets, nobody said how many."""
    if not re.search(rf"\b{TABLETS}\b", transcript, re.IGNORECASE):
        for m in note.plan.medications:
            if m.dose and NUMBER_OF_TABLETS.fullmatch(m.dose):
                m.dose = None
    return note


def generate_soap_note(transcript, provider=None):
    """Return a validated SOAPNote. Raises if the LLM can't produce one."""
    schema = json.dumps(NoteDraft.model_json_schema(), indent=1)
    prompt = PROMPT.format(schema=schema, transcript=transcript)

    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        reply = llm.generate(prompt, stage="llm_soap", json_mode=True, schema=NoteDraft, provider=provider)
        try:
            note = SOAPNote.model_validate_json(_strip_fences(reply))  # doctor_orders has done its work and is dropped
            return _without_invented_tablets(note, transcript)
        except ValidationError as e:
            last_error = e
            logger.warning("SOAP note failed validation (attempt %d): %s", attempt, e)
            prompt = (
                f"{prompt}\n\nYour previous reply was not valid:\n{e}\n"
                "Return the corrected JSON only."
            )
    logger.error("The LLM didn't return a valid SOAP note: %s", last_error)
    raise llm.AIError


def _strip_fences(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()


SUMMARY_PROMPT = """Rewrite each numbered line below for the patient, to hand over after an Indian OPD visit.

Rules:
- {language}
- Exactly one short sentence for each line, in the same order. Simple words, no medical jargon.
- Say only what the line says. Never add a food, a medicine, a reason, a warning sign or a visit that is not in it,
  and don't make it stronger or weaker: "reduce sugar" is not "stop sweets", and not "a little less sugar".
- Keep the name and dose of each medicine, every number, and the timing as given: "twice daily" is {twice},
  not morning and evening.
- Call the patient {you}. No greeting and no name. Call the doctor just "doctor".
- If a line has placeholders in angle brackets, keep them exactly as they are. Never make up a new one.

Return JSON only, with {count} sentences: {{"lines": ["...", "..."]}}

Lines:
{lines}
"""

LANGUAGES = {
    "hinglish": {
        "language": "Write in Hinglish: Hindi in Roman script, the way people text (e.g. \"Dolo 650 din mein teen baar lijiye\"). "
                    "Keep English words that have no everyday Hindi word, such as squatting, exercise or X-ray.",
        "twice": '"din mein do baar"', "you": '"aap"', "greeting": "Namaste",
        "labels": {"Problem": "Takleef", "Medicine": "Dawai", "Tests": "Test", "Advice": "Salah", "Follow-up": "Dobara dikhana"},
    },
    "english": {"language": "Write in plain English.", "twice": '"twice a day"', "you": '"you"', "greeting": "Dear", "labels": {}},
}


class PatientLines(BaseModel):
    lines: list[str]


class NothingToTell(ValueError):
    """The note has no plan yet, so any instructions would be made up."""


def generate_patient_summary(note, known_names=(), language="hinglish", provider=None, analyzer=None):
    """
    Plain-language instructions for the patient, one line for each item of the note's plan.
    known_names: the patient's name first, then any other names found in the transcript.

    The LLM only rewords. Asked to write freely, it added foods, times of day and warning signs that no doctor had said, so
    every line is checked against its item (_problems). A line that fails twice is replaced by the note's own words.

    Only the plan is sent, masked with the known names and the ID patterns but not with spaCy, which tags capitalised
    symptoms as people. The greeting is added here, so the patient's name isn't sent. (`analyzer` is accepted for compatibility.)
    """
    items = plan_items(note)
    names = [known_names] if isinstance(known_names, str) else [x for x in known_names if x]
    redactor = redaction.Redactor(known_names=names)
    items = [(kind, masked) for (kind, _), masked in zip(items, redactor.redact_many([text for _, text in items]), strict=True)]

    words = LANGUAGES[language]
    prompt = SUMMARY_PROMPT.format(language=words["language"], twice=words["twice"], you=words["you"], count=len(items),
                                   lines="\n".join(f"{i}. {kind}: {text}" for i, (kind, text) in enumerate(items, 1)))
    done = {}  # item number -> a line that passed
    for _ in range(MAX_ATTEMPTS):
        reply = llm.generate(prompt, stage="llm_patient_summary", json_mode=True, schema=PatientLines, provider=provider)
        wrong = {}
        try:
            lines = PatientLines.model_validate_json(_strip_fences(reply)).lines
            if len(lines) != len(items):
                raise ValueError(f"{len(lines)} sentences instead of {len(items)}")
            for i, ((kind, text), line) in enumerate(zip(items, lines, strict=True), 1):
                wrong[i] = _problems(kind, text, line)
                if not wrong[i]:
                    done.setdefault(i, line.strip())
        except ValueError as e:  # also pydantic's ValidationError
            wrong[0] = [str(e)]
        if len(done) == len(items):
            break
        found = "\n".join(f"- line {i}: {'; '.join(p)}" for i, p in wrong.items() if p)
        logger.warning("Patient instructions: %d of %d lines need another try.", len(items) - len(done), len(items))
        prompt = f"{prompt}\n\nYour previous reply had these problems:\n{found}\nReturn the corrected JSON with all the lines."

    if not done and config.DEMO_MODE:
        raise llm.AIError  # not one usable line: the demo has better ones saved
    out = [done.get(i) or f"{words['labels'].get(kind, kind)}: {text}" for i, (kind, text) in enumerate(items, 1)]
    text = redactor.result("").restore("\n".join(out))
    text = re.sub(r"<PERSON_\d+>", "doctor", text)  # a tag the model made up: only the doctor is spoken about
    return greet(text, names, language)


def greet(text, names, language):
    return f"{LANGUAGES[language]['greeting']} {names[0]},\n{text}" if names else text


def plan_items(note):
    """The parts of the note the patient needs, as (kind, text)."""
    n = note if isinstance(note, dict) else note.model_dump()
    plan = n["plan"]
    # med_title leaves out a dose the name already has: "Metformin 500, 500" would read like two doses
    items = [("Medicine", ", ".join(m[k] for k in ("name", "dose", "frequency", "duration", "instructions")
                                    if m.get(k) and not (k == "dose" and med_title(m) == m["name"])))
             for m in plan.get("medications") or []]
    if plan.get("investigations"):
        items.append(("Tests", "; ".join(plan["investigations"])))
    items += [("Advice", text) for text in plan.get("advice") or []]
    if plan.get("follow_up"):
        items.append(("Follow-up", plan["follow_up"]))
    if not items:
        raise NothingToTell("The note has no medicines, tests, advice or follow-up yet, so there is nothing to tell the patient. "
                            "Add them to the note first.")
    problem = "; ".join((n.get("assessment") or {}).get("provisional_diagnosis") or [n["chief_complaint"]])
    return [("Problem", problem), *items]


NUMBER_WORDS = {
    "once": "1", "one": "1", "ek": "1", "od": "1", "twice": "2", "two": "2", "do": "2", "bd": "2", "bid": "2", "thrice": "3", "three": "3",
    "teen": "3", "tds": "3", "tid": "3", "four": "4", "char": "4", "chaar": "4", "qid": "4", "five": "5", "paanch": "5", "panch": "5", "paach": "5",
    "six": "6", "chhe": "6", "che": "6", "seven": "7", "saat": "7", "eight": "8", "aath": "8", "nine": "9", "nau": "9", "ten": "10", "das": "10",
}
DOSE_PATTERN = r"\b\d\s*-\s*\d\s*-\s*\d\b"  # "1-0-1": morning, noon, night
# What a line may not contain unless its item has something like it: (what it is, in the line, in the item)
ADDITIONS = [(what, re.compile(rf"\b(?:{line})\b", re.IGNORECASE), re.compile(item, re.IGNORECASE)) for what, line, item in (
    ("a time of day", "subah|dopahar|shaam|sham|raat|morning|noon|afternoon|evening|night|breakfast|lunch|dinner|bedtime",
     rf"{DOSE_PATTERN}|morning|noon|evening|night|breakfast|lunch|dinner|bed|\bhs\b|subah|dopahar|shaam|raat"),
    ("a condition", "agar|yadi|jab|if|when|unless|in case", r"\bif\b|when|unless|until|in case|need|required|\bsos\b|\bprn\b|agar|continu|persist"),
    ("a number of tablets", r"(?:ek|do|teen|aadhi|aadha|one|two|three|half|a|\d+)\s+(?:goli|goliyan|goliyaan|tablets?|capsules?|chammach|(?:tea)?spoons?)",
     r"tab|cap|goli|spoon|tsp|chammach|pill"),
    ("urgency", "turant|fauran|jald se jald|immediately|right away|at once|urgently|emergency", "immediate|right away|at once|urgent|emergency|soon|turant"),
    ("a stronger wording", "bilkul|kabhi|completely|never|strictly|totally", r"never|strict|complete|\bno\b|\bnot\b|stop|avoid|don't|without|bilkul|total"),
)]


def _numbers(text):
    words = {NUMBER_WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in NUMBER_WORDS}
    return set(re.findall(r"\d+(?:\.\d+)?", text)), words


def _problems(kind, item, line):
    """What a line for the patient adds to its item of the note, or leaves out."""
    item, line = re.sub(r"<[A-Z]+_\d+>", " ", item), re.sub(r"<[A-Z]+_\d+>", " ", line)
    found = [f'adds {what} ("{m.group()}")' for what, in_line, in_item in ADDITIONS
             if (m := in_line.search(line)) and not in_item.search(item)]
    item_digits, item_words = _numbers(re.sub(DOSE_PATTERN, " ", item))
    line_digits, line_words = _numbers(line)
    if extra := line_digits - item_digits - item_words - set(re.findall(r"\d", " ".join(re.findall(DOSE_PATTERN, item)))):
        found.append(f"adds the number {', '.join(sorted(extra))}")
    if lost := item_digits - line_digits - line_words:
        found.append(f"leaves out {', '.join(sorted(lost))}")
    if kind == "Medicine" and (name := re.match(r"[A-Za-z]{3,}", item)) and name.group().lower() not in line.lower():
        found.append(f"leaves out the medicine name {name.group()}")
    if len(re.findall(r"[.!?](?=\s+\S)", re.sub(r"\b(?:Dr|mg|ml|tab|cap)\.", "", line, flags=re.IGNORECASE))) > 0:
        found.append("is more than one sentence")
    return found
