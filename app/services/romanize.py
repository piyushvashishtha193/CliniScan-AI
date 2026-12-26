"""
Devanagari -> Roman Hinglish ("मेरा नाम सुनीता है" -> "mera naam sunita hai").

Whisper with language="hi" sometimes writes Hindi in Devanagari. The rest of the
pipeline (name masking rules, the medical prompt, the doctor reading the note)
works in Roman Hinglish, so Devanagari text is converted right after transcription.
Rule-based, with the usual Hindi schwa deletion; it aims for readable Hinglish,
not a standard transliteration scheme.
"""

import re

CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h",
}
NUKTA_FORMS = {"क": "q", "ख": "kh", "ग": "g", "ज": "z", "ड": "r", "ढ": "rh", "फ": "f", "य": "y"}
PRECOMPOSED = {"क़": "क़", "ख़": "ख़", "ग़": "ग़", "ज़": "ज़", "ड़": "ड़", "ढ़": "ढ़", "फ़": "फ़", "य़": "य़"}

VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ऋ": "ri",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o", "ऍ": "e",
}
MATRAS = {
    "ा": "aa", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e",
}
HALANT, NUKTA = "्", "़"
NASALS = {"ं", "ँ"}
# Everyday words whose usual Hinglish spelling the rules don't produce.
COMMON = {
    "में": "mein", "मैं": "main", "हैं": "hain", "नहीं": "nahi", "जी": "ji", "ठीक": "theek", "तीन": "teen",
    "साहब": "sahab", "डॉक्टर": "doctor", "दवाई": "dawai", "दवा": "dawa", "एलर्जी": "allergy",
}
DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
DEVANAGARI = re.compile(r"[\u0900-\u097F]")
WORD = re.compile(r"[\u0900-\u0963\u0970-\u097F]+")


def has_devanagari(text):
    return bool(DEVANAGARI.search(text or ""))


def romanize(text):
    """Convert every Devanagari word in `text`; Roman text, numbers and punctuation pass through."""
    if not has_devanagari(text):
        return text
    text = text.translate(DIGITS).replace("।", ".").replace("॥", ".")
    for composed, decomposed in PRECOMPOSED.items():
        text = text.replace(composed, decomposed)
    return WORD.sub(lambda m: COMMON.get(m.group()) or _word(m.group()), text)


def _units(word):
    """Split a word into (kind, roman, vowel) units: consonants carry their vowel ("a" inherent)."""
    units, i = [], 0
    while i < len(word):
        ch = word[i]
        if ch in CONSONANTS:
            roman = CONSONANTS[ch]
            if i + 1 < len(word) and word[i + 1] == NUKTA:
                roman, i = NUKTA_FORMS.get(ch, roman), i + 1
            vowel = "a"  # inherent schwa, may be deleted later
            if i + 1 < len(word) and word[i + 1] == HALANT:
                vowel, i = "", i + 1
            elif i + 1 < len(word) and word[i + 1] in MATRAS:
                vowel, i = MATRAS[word[i + 1]], i + 1
            units.append(["C", roman, vowel])
        elif ch in VOWELS:
            units.append(["V", VOWELS[ch], ""])
        elif ch in NASALS:
            units.append(["N", "n", ""])
        elif ch == "ः":
            units.append(["N", "h", ""])
        i += 1
    return units


def _word(word):
    units = _units(word)
    consonants = [i for i, u in enumerate(units) if u[0] == "C"]

    # Schwa deletion: drop a word-final inherent "a" (unless the word is a single
    # consonant), and a medial one between two vowel-carrying consonants (VC_CV).
    if consonants and len(units) > 1 and units[-1][0] == "C" and units[-1][2] == "a":
        units[-1][2] = ""
    for i in range(len(units) - 2, 0, -1):
        u, prev, nxt = units[i], units[i - 1], units[i + 1]
        if (u[0] == "C" and u[2] == "a" and prev[0] in "CV" and (prev[0] == "V" or prev[2])
                and nxt[0] == "C" and nxt[2]):
            u[2] = ""

    out = []
    for i, (kind, roman, vowel) in enumerate(units):
        last = i == len(units) - 1
        if kind == "C":
            if vowel == "aa" and last:
                vowel = "a"  # "mera", "sharma": a final long a is written as one a
            out.append(roman + vowel)
        elif kind == "V":
            out.append("a" if roman == "aa" and last and i > 0 else roman)
        else:
            nxt = units[i + 1][1] if i + 1 < len(units) else ""
            out.append("m" if roman == "n" and nxt[:1] in ("p", "b", "m") else roman)
    return "".join(out)
