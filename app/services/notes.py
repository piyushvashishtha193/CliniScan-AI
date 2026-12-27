"""SOAP note generation, validated against app/schemas/soap.py with one retry."""

import json
import logging
import re

from pydantic import ValidationError

from app.schemas.soap import SOAPNote
from app.services import llm, redaction

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 2

PROMPT = """You are a clinical documentation assistant for Indian outpatient (OPD) consultations.

Write a SOAP note from the consultation transcript below. The transcript may be
in English, Hindi or Hinglish; write the note in clear clinical English.

Rules:
- Use ONLY information stated in the transcript. Do NOT invent symptoms, findings,
  diagnoses, medications, doses or advice.
- If something was not discussed, leave that list empty or the field null.
- Vitals and examination findings go in "objective" only if they were said aloud.
- A diagnosis goes in "assessment" only if the doctor stated it or clearly implied it.
- Medicines the patient already took go in subjective.current_medications;
  medicines the doctor prescribes go in plan.medications.
- Keep placeholders like <PERSON_1> or <PHONE_1> exactly as they are.

Return JSON only, matching this schema:
{schema}

Transcript:
{transcript}
"""


def generate_soap_note(transcript, provider=None):
    """Return a validated SOAPNote. Raises if the LLM can't produce one."""
    schema = json.dumps(SOAPNote.model_json_schema(), indent=1)
    prompt = PROMPT.format(schema=schema, transcript=transcript)

    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        reply = llm.generate(prompt, stage="llm_soap", json_mode=True, schema=SOAPNote, provider=provider)
        try:
            return SOAPNote.model_validate_json(_strip_fences(reply))
        except ValidationError as e:
            last_error = e
            logger.warning("SOAP note failed validation (attempt %d): %s", attempt, e)
            prompt = (
                f"{prompt}\n\nYour previous reply was not valid:\n{e}\n"
                "Return the corrected JSON only."
            )
    raise ValueError(f"The LLM didn't return a valid SOAP note: {last_error}")


def _strip_fences(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()


SUMMARY_PROMPT = """Write instructions for the patient from this clinical note, to hand over after an Indian OPD visit.

Rules:
- {language}
- 5 to 8 short sentences. Simple words, no medical jargon.
- Say what the problem is, each medicine with when and for how long, what to eat or do,
  warning signs to come back for, and when to follow up, but ONLY what the note says.
- Do not add medicines, doses or advice that are not in the note.
- If the note has placeholders in angle brackets, keep them exactly as they are. Never make up a new one.
- {address}
- Call the doctor just "doctor", without a name or placeholder.
- Plain text only, no headings or markdown.

Note:
{note}
"""

LANGUAGES = {
    "hinglish": "Write in Hinglish: Hindi in Roman script, the way people text (e.g. \"Dolo 650 din mein teen baar lijiye\").",
    "english": "Write in plain English.",
}


def generate_patient_summary(note, known_names=(), language="hinglish", provider=None, analyzer=None):
    """
    Plain-language instructions for the patient. Identifiers are masked before the LLM call.
    known_names: the patient's name first, then any other names found in the transcript.

    The note is masked with these known names and the ID patterns only, not with spaCy: on a
    clinical note spaCy tags capitalised symptoms ("Diarrhea for 3 days") as people, and the
    model then greets the patient by the symptom. (`analyzer` is accepted for compatibility.)
    """
    n = note if isinstance(note, dict) else note.model_dump()
    names = [known_names] if isinstance(known_names, str) else [x for x in known_names if x]
    redactor = redaction.Redactor(known_names=names)
    patient_tag = redactor._tag_for("PERSON", names[0]) if names else None  # the patient is always <PERSON_1>
    masked = redactor.redact(json.dumps(n, ensure_ascii=False))
    address = (f"The patient is {patient_tag}; address them by that placeholder." if patient_tag
               else "Address the patient as \"Aap\" (Hinglish) or \"you\" (English); don't use a name.")
    reply = llm.generate(
        SUMMARY_PROMPT.format(language=LANGUAGES[language], note=masked, address=address),
        stage="llm_patient_summary", provider=provider,
    )
    text = redactor.result("").restore(reply.strip())
    # A tag the model invented (not in our map) would read as broken text. In the greeting it means the patient;
    # later it is the doctor ("report <PERSON_2> ko dikhaiye"), so the patient's name would be wrong there.
    first = names[0].split()[0] if names else "Aap"
    return re.sub(r"<PERSON_\d+>", lambda m: first if len(text[:m.start()].split()) <= 2 else "doctor", text)
