"""
Is this the right patient? Compares the name said in a recording, or printed on a lab report, with the patient whose
record is open. A visit or a report in the wrong record is dangerous, so the doctor gets a warning; nothing is blocked.
"""

import re
from difflib import SequenceMatcher
from itertools import takewhile

from app.services.indian_names import is_name, sound
from app.services.redaction import EVERYDAY_SOUNDS, NOT_A_NAME_SOUNDS, REPORT_NAME, WORD_SOUNDS
from app.services.romanize import romanize

_NAME = r"(?P<name>[A-Za-z]{3,}(?: [A-Za-z]{3,}){0,2})"
_SHORT = r"(?P<name>[A-Za-z]{3,}(?: [A-Za-z]{3,})?)"
# "Mera naam Sunita Verma hai", "My name is ..."
SAID = [re.compile(p, re.IGNORECASE) for p in (rf"\bmera naam {_NAME}", rf"\bmy name(?:'s| is) {_NAME}", rf"\bmain {_SHORT} (?:hoon|hun|bol rah[ai])\b",
                                              rf"\b(?:I'm|I am|this is) {_SHORT}")]
NEEDS_A_KNOWN_NAME = SAID[2:]  # "main theek hoon", "I'm fine": only with a word that is a name
SAID.insert(0, re.compile(r"\bI(?:'m| am) (?P<name>[A-Z][a-z]{2,}(?: [A-Z][a-z]{2,}){1,2})"))  # "I'm Amanda Jackson"
FULL_NAME = re.compile(rf"\b(?:main|myself) {_NAME}", re.IGNORECASE)  # "Main Gurpreet Kaur", "Myself Rajesh Kumar": if both words are names
NOT_NAMES = re.compile(r"(?:good|very|really|thanks?|sorry|please|not|just|feeling|fine|nothing|same|type|blood|last|first|date)\b", re.IGNORECASE)
FILLERS = re.compile(r"(?:[,\s]*\b(?:uh+|um+|erm?|hmm+)\b[,.\s]*)+|(?<=\bis)\s*,\s*|(?<='s)\s*,\s*|\s{2,}", re.IGNORECASE)
# "Your full name, please?" "Yes, it's Laura Parkinson." "Aapka naam?" "Ramesh Sharma."
ASKED = re.compile(r"\b(?:your?|full|first|last|good|patient'?s?) name\b|\b(?:aapka|aap ka|apka|apna|tumhara|shubh|pura|poora|(?:patient|mariz|marij|mareez|bacche|bachche|"
                   r"bachchi|bacchi|bete|beti) ka) (?:pura |poora |shubh )?naam\b|\bnaam (?:kya|bata|batai)|\bkya (?:shubh )?naam\b|^\W*(?:naam|name)\W*$", re.IGNORECASE)
OF_A_THING = re.compile(r"\b(?:dawai|dawa|goli|medicine|medication|tablet|drug|cream|doctor|hospital|clinic|lab|test)\b", re.IGNORECASE)
ANSWER = re.compile(r"\s*(?:(?:yes|yeah|yep|yup|ok|okay|sure|so|hi|hello|well|haan?|ji|sir|madam|doctor|naam|mera|myself|it's|its|it is|that's|i'm|i am|main)[\s.,!]+)*"
                    + _NAME, re.IGNORECASE)
PRINTED = re.compile(r"(?:\b(?:patient(?:'s)?\s*name|name\s*of\s*(?:the\s*)?patient|patient|pt|(?:mariz|marij|mareez|mareej|rogi)\s+ka\s+naam)\.?|^\s*(?:name|naam))\s*[:\-]\s*"
                     r"(?:(?:Mr|Mrs|Ms|Shri|Smt|Shrimati|Kumari|Baby|Master)\.?\s+)?(?P<name>" + REPORT_NAME + r"|[a-z]{3,}(?: [a-z]{3,})?)", re.IGNORECASE | re.MULTILINE)


def _known(word):
    return is_name(word) or sound(word) in WORD_SOUNDS | EVERYDAY_SOUNDS  # Pooja and Kiran are also ordinary words


def _parts(name):
    return [w for w in re.findall(r"[A-Za-z]+", romanize(name or "")) if len(w) >= 3]


def _cut(name):
    """The words up to the first one that is no name: "sunita hai mujhe" -> "sunita"."""
    words = []
    if NOT_NAMES.match(name):
        return ""
    for word in name.split():
        if sound(word) in NOT_A_NAME_SOUNDS and not _known(word):
            break
        if words and word.islower() and not is_name(word):  # "mera naam ramesh batata hoon"
            break
        words.append(word)
    return " ".join(words)


def same_name_part(a, b):
    """Whisper and labs spell names in many ways: Verma/Varma, Pooja/puja, Fatima/phaatima."""
    a, b = sound(a), sound(b)
    consonants = [w[:1] + re.sub(r"[aeiouy]", "", w[1:]) for w in (a, b)]  # vowels are what gets spelled differently
    # Ramesh and Rakesh, Kavita and Savita differ in one letter and are different people
    return consonants[0] == consonants[1] or SequenceMatcher(None, a, b).ratio() >= 0.88


def is_someone_else(name, patient_name):
    """True if no part of the name fits, or only one part of two full names ("Sunita Sharma" and "Sunita Verma")."""
    said, patient = _parts(name), _parts(patient_name)
    if not said or not patient:
        return False
    fitting = sum(any(same_name_part(s, p) for p in patient) for s in said)
    return fitting == 0 or (fitting == 1 and len(said) > 1 and len(patient) > 1)


def said_name(utterances):
    """(name, start in seconds) of the first person who introduces themself and may be the patient, or None."""
    question = ""
    for u in utterances:
        text = FILLERS.sub(" ", romanize(u["text"]))
        if u["speaker"] in ("Doctor", "Attendant"):  # a mother gives her own name, not the child's
            question = text
            continue
        for pattern in SAID:
            for m in pattern.finditer(text):
                name = _cut(m.group("name"))
                if name and (pattern not in NEEDS_A_KNOWN_NAME or _known(name.split()[0])):
                    return name.title(), u["start"]
        for m in FULL_NAME.finditer(text):
            words = list(takewhile(is_name, m.group("name").split()))
            if len(words) > 1:
                return " ".join(words).title(), u["start"]
        asked = ASKED.search(question) and not OF_A_THING.search(question)
        for sentence in re.split(r"[.!?]\s+", text)[:3] if asked else []:  # "Yes I can. It's Mary Smith."
            name = _cut(m.group("name")) if (m := ANSWER.match(sentence)) else ""
            # A bare answer counts if it is a common name, or looks like a full one ("Laura Parkinson", not "Thank you")
            if name and (is_name(name.split()[0]) or re.fullmatch(r"[A-Z][a-z]+(?: [A-Z][a-z]+)+", name)):
                return name.title(), u["start"]
        question = ""
    return None


def said_by_someone_else(utterances, patient_name):
    """(name, start) if the person in the recording gives another name than the patient's, else None."""
    said = said_name(utterances)
    return said if said and is_someone_else(said[0], patient_name) else None


def report_of_someone_else(text, patient_name):
    """The name printed on a report if it isn't the patient's, else None."""
    for m in PRINTED.finditer(romanize(text)):
        if name := _cut(m.group("name")):
            return name.title() if is_someone_else(name, patient_name) else None
    return None
