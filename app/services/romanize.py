"""
Devanagari -> Roman Hinglish ("मेरा नाम सुनीता है" -> "mera naam sunita hai").

Whisper with language="hi" sometimes writes Hindi in Devanagari. The rest of the
pipeline (name masking rules, the medical prompt, the doctor reading the note)
works in Roman Hinglish, so Devanagari text is converted right after transcription.
Rule-based, with the usual Hindi schwa deletion; it aims for readable Hinglish,
not a standard transliteration scheme.
"""

import re
import unicodedata

CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h",
}
NUKTA_FORMS = {"क": "q", "ख": "kh", "ग": "g", "ज": "z", "ड": "r", "ढ": "rh", "फ": "f", "य": "y"}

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
    "साहब": "sahab", "डॉ": "Dr", "दवाई": "dawai", "दवा": "dawa", "रात": "raat", "हफ्ता": "hafta", "हफ्ते": "hafte", "हफते": "hafte",
    "महीने": "mahine", "महिने": "mahine", "मीठा": "meetha", "कमजोरी": "kamzori", "कम्जोरी": "kamzori", "चक्कर": "chakkar", "चकर": "chakkar",
    # How Whisper often mishears short everyday words ("ठीक है" -> "तीके", "दवाई" -> "दबाई").
    "दबाई": "dawai", "तीके": "theek hai", "ठीके": "theek hai", "डी": "D", "बी": "B", "तीक": "theek", "थीक": "theek", "दर्थ": "dard", "दर्ध": "dard", "मीथा": "meetha",
}
# English words that Whisper writes in Hindi letters: how they sound -> how doctors write them. Without this
# "एलर्जी" and "आलर्जी" came out as "elarji" and "aalarji". Only listed sounds are replaced, never the nearest
# match: turning one medicine into another would be worse than an odd spelling.
ENGLISH = {
    "allergy": "elarji alarji", "doctor": "doktar daktar", "patient": "peshent", "problem": "problam prablam", "sugar": "shugar",
    "control": "kantrol kontrol", "BP": "bipi", "by": "bhaay baay", "test": "test", "report": "riport report riput", "phone": "phon fon",
    "number": "nambar nammar nombar", "fasting": "phaasting faasting", "minute": "minat mint minit", "walk": "vok", "fever": "phivar fivar",
    "cough": "kauph kauf koph", "body": "bodi", "headache": "hedek", "throat": "throt trot", "red": "red", "chest": "chest",
    "clear": "kliyar klir kliar", "viral": "vaayral vaairal", "infection": "imphekshan inphekshan infekshan", "rash": "raish resh",
    "follow": "pholo folo", "tablet": "taiblet teblet", "capsule": "kaipsul", "syrup": "sirap", "injection": "injekshan",
    "pressure": "preshar", "thyroid": "thaayroid thaairoid thaayraaid", "blood": "blad", "urine": "yurin", "weakness": "viknes", "acidity": "esiditi",
    "vomiting": "vomiting vomting", "motion": "moshan", "operation": "opareshan opreshan", "diabetes": "daayabitij daayabitiz daaybitij daaybitiz", "oxygen": "oksijan",
    "metformin": "metphormin metformin metphomin metfomin", "penicillin": "penisilin penesilin painesilin", "paracetamol": "pairaasitaamol pairaasitamol",
    "Dolo": "dolo", "Crocin": "krosin", "azithromycin": "ejithromaaisin ejithromaysin", "amoxicillin": "emoksisilin", "insulin": "insulin",
    "pantoprazole": "paintoprajol paintopraajol", "amlodipine": "emlodipin amlodipin imlodipin", "cetirizine": "sitrijin setirijin", "ibuprofen": "aaibuprophen",
    "aspirin": "espirin", "telmisartan": "telmisaartan telmisartan",
    # lab reports
    "haemoglobin": "himoglobin hemoglobin himoglobina", "platelet": "pletlet pletlets", "count": "kaaunt kaunt", "cholesterol": "kolestrol kolesterol kolestrol",
    "creatinine": "krietinin kriyetinin kretinin kriyaatinin", "urea": "yuriya", "uric": "yurik", "acid": "esid", "triglycerides": "traaiglisraaid traaiglisaraaid",
    "sodium": "sodiyam", "potassium": "potaishiyam potesiyam potaisiyam putaashyam potaashiyam", "calcium": "kailshiyam kailsiyam", "bilirubin": "bilirubin", "albumin": "elbyumin",
    "vitamin": "vitaamin", "lymphocytes": "limphosaait limphosaaits", "neutrophils": "nyutrophil nyutrophils", "eosinophils": "iosinophil iosinophils",
    "pathology": "paitholoji", "lab": "laib", "sample": "saimpal", "ESR": "iesaaar", "TSH": "tiesaech", "HDL": "echdiel", "LDL": "eldiel",
    "WBC": "dablyubisi dablyuubisi", "RBC": "aarbisi",
}
# The same for names that Whisper splits: "इमलोडि पीन", "टेल मी सार्टन"
SPLIT = [(re.compile(pattern), english) for pattern, english in (
    (r"\b(?:a|e|i|ai)mlo[dr](?:i|e|)[ -]pin\b", "amlodipine"), (r"\btel[ -]?mi[ -]?s(?:aa|a)rtan\b", "telmisartan"), (r"(?<=\d )(?:em|ma?)ji\b", "mg"))]
HBA1C = re.compile("एच\\s?बी\\s?ए\\s?[1१]\\s?सी")  # letters and a digit, so not one word
DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def _sound(word):
    """One key for spellings that sound the same: "taist" and "test", "aalarji" and "alarji"."""
    for a, b in (("aa", "a"), ("ai", "e"), ("au", "o"), ("ph", "f")):
        word = word.replace(a, b)
    return word


BY_SOUND = {_sound(form): english for english, forms in ENGLISH.items() for form in forms.split()}
DEVANAGARI = re.compile(r"[\u0900-\u097F]")
WORD = re.compile(r"[\u0900-\u0963\u0970-\u097F]+")


def has_devanagari(text):
    return bool(DEVANAGARI.search(text or ""))


def romanize(text):
    """Convert every Devanagari word in `text`; Roman text, numbers and punctuation pass through."""
    if not has_devanagari(text):
        return text
    # NFC splits the one-character forms of dotted letters into letter + dot, which is what the tables above know.
    text = unicodedata.normalize("NFC", text).replace("।", ".").replace("॥", ".")
    text = HBA1C.sub("HbA1c", text).translate(DIGITS)
    return join_names(WORD.sub(lambda m: COMMON.get(m.group()) or _english(_word(m.group())), text))


def join_names(text):
    """Medicine names that came out as two words. Also needed once the words of a recording, converted one by one, are a sentence."""
    for pattern, english in SPLIT:
        text = pattern.sub(english, text)
    return text


def _english(word):
    return BY_SOUND.get(_sound(word), word)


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
