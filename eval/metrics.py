"""Metric helpers (no models needed)."""

import re

TAG = re.compile(r"<[^>]+>")


def normalise(text):
    """Lowercase, drop transcriber tags (<UNSURE>, <UNIN/>...) and punctuation, squash spaces."""
    text = TAG.sub(" ", text.lower())
    text = re.sub(r"[^\w\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


FILLERS = {"um", "uh", "er", "erm", "eh", "ah", "oh", "ohh", "hm", "hmm", "mm", "mmm", "mhm", "ugh"}
SAME_WORD = {"ok": "okay", "alright": "all right", "'cause": "because", "cos": "because", "gonna": "going to", "wanna": "want to",
             "kinda": "kind of", "colour": "color", "diarrhoea": "diarrhea", "yep": "yeah"}


def meaning(text):
    """Without "um" and "uh", and with one spelling per word: PriMock57 writes "ok", Whisper "okay"."""
    return " ".join(SAME_WORD.get(w, w) for w in normalise(text).split() if w not in FILLERS)


def wer(reference, hypothesis, normalise=normalise):
    import jiwer

    ref, hyp = normalise(reference), normalise(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return jiwer.wer(ref, hyp)


def role_accuracy(utterances, reference_turns):
    """
    Share of speech time (by our utterances) whose Doctor/Patient label matches
    the reference speaker at that time. Unlike DER, this checks the final role
    names, so it also catches the doctor/patient labels being swapped.

    utterances: [(start, end, role)]   reference_turns: [(start, end, role)]
    """
    correct = total = 0.0
    for start, end, role in utterances:
        for r_start, r_end, r_role in reference_turns:
            overlap = max(0.0, min(end, r_end) - max(start, r_start))
            total += overlap
            if r_role == role:
                correct += overlap
    return correct / total if total else 0.0


def faithfulness(judgements):
    """
    judgements: [{"fact": str, "supported": bool}] from the LLM judge.
    Returns (share supported, number of unsupported facts).
    """
    if not judgements:
        return 1.0, 0
    unsupported = sum(1 for j in judgements if not j["supported"])
    return 1 - unsupported / len(judgements), unsupported


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None
