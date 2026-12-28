"""Work out which diarized speaker is the doctor (LLM first, question-count fallback)."""

import json
import logging
import re

from app.services import llm

logger = logging.getLogger(__name__)

ROLES = ("Doctor", "Patient", "Attendant")

QUESTION_WORDS = re.compile(
    r"\b(kya|kaise|kab|kitne|kitna|kitni|kahan|kaha|kyun|kaun|koi|"
    r"what|how|when|where|why|since|any|do you|did you|are you)\b",
    re.IGNORECASE,
)


def label_roles(utterances, use_llm=True, provider=None, saved=None):
    """
    Pass redacted utterances: this text goes to the LLM. saved: the LLM's earlier answer for this conversation, used if it fails now.
    Returns (roles, method): roles maps each speaker label to Doctor / Patient /
    Attendant, method is "llm", "saved", "heuristic" or "single".
    """
    speakers = list(dict.fromkeys(u.speaker for u in utterances))
    if len(speakers) <= 1:
        return {s: "Speaker" for s in speakers}, "single"

    if use_llm:
        try:
            roles = _roles_from_llm(utterances, speakers, provider)
            if roles:
                return roles, "llm"
            logger.warning("The LLM's answer with the roles isn't valid.")
        except Exception:
            logger.warning("LLM role labelling failed.", exc_info=True)
        if saved:
            return saved, "saved"

    return _roles_from_questions(utterances, speakers), "heuristic"


def _roles_from_llm(utterances, speakers, provider=None, max_lines=60):
    conversation = "\n".join(f"{u.speaker}: {u.text}" for u in utterances[:max_lines])
    prompt = f"""This is an outpatient consultation transcript (English, Hindi or Hinglish).
Each line starts with an anonymous speaker label.

Decide the role of each speaker: "Doctor", "Patient" or "Attendant"
(an attendant is a family member or companion speaking for the patient).
There is exactly one Doctor. The doctor asks clinical questions, examines
and advises; the patient describes symptoms.

Reply with only a JSON object mapping every label to a role, for example:
{{"SPEAKER_00": "Doctor", "SPEAKER_01": "Patient"}}

Labels: {", ".join(speakers)}

Transcript:
{conversation}
"""
    reply = llm.generate(prompt, stage="llm_roles", json_mode=True, provider=provider)
    return _parse_roles(reply, speakers)


def _parse_roles(reply, speakers):
    """Return a valid role mapping, or None if the reply can't be trusted."""
    text = reply.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict):
        return None

    roles = {s: data.get(s) for s in speakers}
    if any(r not in ROLES for r in roles.values()):
        return None
    # Diarization sometimes splits one voice in two, so more than one Doctor label is allowed.
    if "Doctor" not in roles.values():
        return None
    return roles


def _roles_from_questions(utterances, speakers):
    """Doctor = whoever asks the most questions. Patient = whoever talks most of the rest."""
    questions = {s: 0 for s in speakers}
    words = {s: 0 for s in speakers}
    for u in utterances:
        questions[u.speaker] += u.text.count("?") + len(QUESTION_WORDS.findall(u.text))
        words[u.speaker] += len(u.text.split())

    doctor = max(speakers, key=lambda s: questions[s])
    rest = [s for s in speakers if s != doctor]
    patient = max(rest, key=lambda s: words[s])

    roles = {s: "Attendant" for s in rest}
    roles[doctor] = "Doctor"
    roles[patient] = "Patient"
    return roles


SWAP = {"Doctor": "Patient", "Patient": "Doctor"}


def swap(utterances):
    """The stored conversation with Doctor and Patient exchanged, for when the AI mixed them up. An attendant stays."""
    return [u | {"speaker": SWAP.get(u["speaker"], u["speaker"])} for u in utterances]
