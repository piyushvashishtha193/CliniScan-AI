"""
Mask patient identifiers before text goes to an LLM.

Presidio/spaCy for names, places and emails, plus regex for Indian IDs (mobile,
Aadhaar, PAN, ABHA, UHID) and Hinglish phrases like "mera naam X hai". Each value
gets a numbered tag that is swapped back locally after the LLM call.
"""

import logging
import re
from dataclasses import dataclass, field

from app.services.indian_names import EVERYDAY, is_city, is_name, sound
from app.services.medicines import is_medicine, reads_like_a_medicine
from app.services.romanize import ENGLISH

logger = logging.getLogger(__name__)

# Presidio entity -> tag prefix. DATE_TIME is left out on purpose: masking it
# would also wipe clinically important durations like "3 din se".
PRESIDIO_ENTITIES = {"PERSON": "PERSON", "LOCATION": "PLACE", "EMAIL_ADDRESS": "EMAIL"}

# Words spaCy's English model often mistakes for names in Hinglish text.
NOT_NAMES = {
    "doctor", "doctor sahab", "sahab", "sir", "madam", "ji", "haan", "nahi", "kya", "kaya",
    "accha", "theek", "bataiye", "aap", "aapko", "patient", "attendant", "namaste", "namaskar",
    "hello", "thank", "thanks", "dhanyavaad", "shukriya",
    "paracetamol", "dolo", "crocin", "azithromycin", "amoxicillin", "pantoprazole",
    "metformin", "amlodipine", "cetirizine", "ibuprofen", "ors",
    "hba1c", "creatinine",
}

# Symptoms, conditions and body words that spaCy tags as people or places when they
# start a sentence ("Diarrhea for three days", "Chest pain since morning").
MEDICAL_TERMS = {
    "diarrhea", "diarrhoea", "loose", "motions", "fever", "bukhar", "cough", "khansi", "cold", "headache", "migraine",
    "vomiting", "nausea", "pain", "chest", "stomach", "abdomen", "back", "throat", "sore", "rash", "itching",
    "allergy", "asthma", "diabetes", "sugar", "thyroid", "hypertension", "pressure", "acidity", "gastritis",
    "constipation", "dizziness", "chakkar", "weakness", "fatigue", "infection", "typhoid", "dengue", "malaria",
    "jaundice", "anemia", "anaemia", "covid", "flu", "sinusitis", "arthritis", "eczema", "psoriasis", "ulcer",
    "piles", "uti", "burning", "swelling", "injury", "fracture", "sprain", "blood", "urine", "stool", "bp",
    "ecg", "cbc", "hba1c", "tsh", "x-ray", "xray", "ultrasound", "tablet", "syrup", "injection", "capsule",
}

# Everyday Hinglish words that spaCy tags as people when they start a sentence ("Raat mein 101",
# "Halki khansi"). Masking them hid clinical details from the note. Words that are also names
# (Asha, Kiran, Sham) are left out. Only spaCy's guesses are filtered: "mera naam X hai" and the
# selected patient's name are masked whatever the word is.
HINGLISH_WORDS = {
    # what often opens a sentence about a complaint: "Jhukne pe badh jaata hai", "Sirf kamar mein"
    "jhukne", "uthne", "baithne", "khansne", "nigalne", "peene", "sirf", "achanak", "seedha", "seedhi", "upar", "gardan", "ungli", "ungliyon", "peeth", "chamdi",
    "latrine", "pasina", "sunn", "jhunjhuni", "thakan", "thanda", "thandi", "bhaari", "purana", "purani", "geeli", "sikai", "gargle", "kasrat", "parhez", "jaanch",
    "naashta", "naashte", "nashta", "nashte", "khurak", "marham", "galat", "dijiye", "jaiye", "rakhiye", "karwaiye", "likhwa", "likh", "wahi", "yahi", "sabhi",
    # when
    "raat", "din", "subah", "dopahar", "dopeher", "shaam", "aaj", "kal", "parso", "parson", "abhi", "ab", "pehle", "pahle",
    "baad", "baar", "roz", "rozana", "hafta", "hafte", "mahina", "mahine", "saal", "kabhi", "kabhi-kabhi", "jab", "tab",
    # how much
    "ek", "do", "teen", "char", "chaar", "paanch", "panch", "paach", "chhe", "saat", "aath", "nau", "das", "halka", "halki", "halke",
    "thoda", "thodi", "thode", "bahut", "bohot", "zyada", "jyada", "kam", "poora", "poori", "poore", "pura", "puri", "pure",
    # linking and asking
    "mujhe", "mujhko", "agar", "lekin", "magar", "phir", "fir", "toh", "to", "bas", "kyunki", "isliye", "waise", "matlab", "aise", "jaise",
    "kab", "kaise", "kaisa", "kaisi", "kitna", "kitni", "kitne", "kithna", "kaun", "kaunsa", "kaunsi", "kaunse", "kahan", "kaha", "kyun", "kyon", "kisi",
    "kuch", "koi", "lagta", "lagti", "lagte", "yeh", "ye", "woh", "wo", "ha", "haa", "han", "haanji", "nahin", "acha", "achha", "thik", "heek", "bilkul", "sahi",
    # asking and telling
    "batai", "batao", "bataye", "batayiye", "bataiyega", "baithi", "baithiye", "baitho", "dekhiye", "dekho", "suniye",
    "boliye", "chaliye", "aaiye", "aaye", "lijiye", "lena", "leni", "karo", "kariye", "kijiye", "karwa", "karwana", "karwao",
    # body, symptoms, treatment
    "dard", "saans", "gala", "gale", "pet", "sar", "sir", "kamar", "ghutna", "ghutne", "haath", "pair", "aankh", "aankhen",
    "kaan", "naak", "daant", "seena", "seene", "sharir", "badan", "khoon", "neend", "ulti", "dast", "kabz", "khujli",
    "sujan", "jalan", "kamzori", "bukhaar", "khaansi", "zukaam", "jukaam", "dawai", "dawaii", "dawa", "goli", "khana",
    "khaana", "khane", "khaane", "khali", "paani", "pani", "doodh", "chai",
    "meetha", "mitha", "namak", "pyaas", "pyas", "peshab", "peshaab", "wazan", "vajan", "laal", "aaram",
    "ghar", "bahar", "ilaj", "bimari", "beemari", "khun", "chini", "adrak", "phal", "sabzi", "sabji", "roti", "chawal",
    "zakhm", "jakhm", "chot", "sirhiyan", "dhumrapan", "sharab", "tambaku", "khub", "khoob", "sara", "saara", "bima", "agle", "agla",
    "pichle", "pichla", "hamesha", "shayad", "zaroor", "jaroor", "zaroorat", "pairon", "aankhon", "haathon", "kandhe", "haart", "kidni", "sarjari", "riports", "calcium", "vitamin", "said", "saaid",
    # people and age
    "umar", "bachpan", "bachcha", "bachchi", "bachche", "mata", "pita", "maa", "didi", "bhaiya", "bhai", "behen", "bahen", "aunty",
    "uncle", "dada", "dadi", "nana", "nani", "baba", "beta", "beti", "bete", "bahu", "saas", "sasur", "husband", "wife", "pati",
    "patni", "papa", "mummy", "father", "mother", "brother", "sister", "sistar", "nurse", "nars", "mariz", "marij", "mareez", "rogi", "padosi", "log", "logon", "saab", "saheb",
    # places that aren't anyone's address
    "gaon", "shahar", "shehar", "wahan", "vahan", "yahan", "hospital", "aspataal", "aspatal", "clinic", "office", "daftar", "school",
    "college", "village", "city", "bus", "train", "gaadi", "gadi", "market", "bazaar", "bazar", "mandi", "dukaan", "dukan", "park",
    "road", "gali", "sadak", "room", "ward", "bed", "accident", "factory", "khet", "videsh", "emergency", "lab", "paas", "saath",
    # verbs
    "laata", "laati", "laate", "lata", "bola", "boli", "bole", "bolo", "bolte", "kehte", "kehta", "kehti", "diya", "diye", "di", "likha", "likhi", "likho", "dikhaya",
    "dikhao", "dikhana", "mila", "mile", "mili", "gaye", "liya", "liye", "li", "karta", "karti", "karte", "karna", "karke", "kiya",
    "hota", "hoti", "hote", "hua", "hui", "hue", "jaata", "jaati", "jaate", "aata", "aati", "aate", "rehta", "rehti", "chalo", "suno",
    "aao", "jaldi", "dobara", "mail", "email", "iska", "iski", "iske", "uska", "uski", "uske", "inka", "inki", "inke", "unka", "unki", "unke",
    "apna", "apni", "apne", "hamara", "hamari", "hamare", "isko", "usko", "inko", "unko", "sabko", "sab",
}

# Hinglish/English function words. spaCy's English model often runs a name or
# place into them ("Jaipur se aaya hoon"), so spans are cut at the first one.
STOPWORDS = {
    "hai", "hain", "hoon", "ho", "tha", "thi", "the", "se", "ka", "ki", "ke", "ko", "me", "mein",
    "aur", "and", "or", "is", "am", "are", "was", "aap", "aapko", "aapka", "mera", "meri", "mere",
    "main", "hum", "naam", "name", "ji", "sahab", "aaya", "aayi", "gaya", "gayi", "raha", "rahi",
    "in", "at", "from", "to", "of", "my", "i",
}

CAPITALISED_NAME = r"(?-i:[A-Z][a-z]{2,}(?:[ \t]+[A-Z][a-z]{2,})?)"
# Report headers often write names in capitals ("Name : SUNITA SHARMA").
REPORT_LABEL = r"(?:Age|Sex|Gender|DOB|Ref|UHID|Date|Mobile|Phone)\b"
REPORT_NAME = rf"(?-i:[A-Z][A-Za-z]+(?: (?!{REPORT_LABEL})[A-Z][A-Za-z]+){{0,2}})"
# "Ramesh Gupta Age: 62/M": the label is no part of the name. Only with a value after it, since "Rahul Date" is a name.
LABEL_AFTER_NAME = re.compile(rf"\s+{REPORT_LABEL}(?:[\s/]+{REPORT_LABEL})*(?=\s*[:-]|\s+(?:\d|[MF]\b))", re.IGNORECASE)
HINDI_WORD = r"[\u0900-\u097F]+"

# Name parts that are also everyday Hindi words ("aankh lal hai" = the eye is red).
# They are only masked when written with a capital letter.
COMMON_WORD_NAMES = {
    "lal", "kala", "asha", "shanti", "jyoti", "kiran", "anand", "prem", "sukh", "suraj", "chand",
    "deepak", "pooja", "puja", "sundar", "raja", "rani", "dev", "mohan", "ram", "khushi", "sona",
}
# These two groups are names only in a name-like place. "Asha ko khansi hai" counts, "tulsi ko ubaal kar" doesn't.
WORD_SOUNDS = {sound(w) for w in COMMON_WORD_NAMES}
EVERYDAY_SOUNDS = {sound(w) for w in EVERYDAY}
COMMON_WORD_NAMES |= set(EVERYDAY)
AFTER_A_NAME = {"ji", "ne", "bhai", "bhaiya", "didi", "aunty", "uncle", "sahab", "sir", "madam"}
NOT_A_NAME = NOT_NAMES | MEDICAL_TERMS | HINGLISH_WORDS | STOPWORDS | {w.lower() for w in ENGLISH}
NOT_A_NAME_SOUNDS = {sound(w) for w in NOT_A_NAME}  # "maata" is "mata"

# Names that aren't in the list, in lower case too. The word must not be one of the everyday words above.
UNLISTED_NAMES = [re.compile(p, re.IGNORECASE) for p in (
    r"\b(?:dr|mr|mrs|shri|shrimati|smt|kumari)\b\.?\s+(?P<value>(?:[a-z]\.?\s+){0,2}[a-z]{3,}(?:\s+[a-z]{3,})?)",
    r"\bdoctor\s+(?P<value>[a-z]{4,})\s+(?:ne|ko|ka|ki|ke)\b",
    r"(?:^|[.,?!]\s*)(?P<value>[a-z]{3,})\s+ji\b",
    r"\b(?:husband|wife|pati|patni|beta|beti|bete|bhai|behen|bahen|bahu|saas|sasur|father|mother|brother|sister|son|daughter|papa|mummy)"
    r"\s+(?P<value>[a-z]{4,})\s+(?:ko|ne)\b",
)]

# Letters of Latin or Devanagari script: word boundaries that also work for Hindi,
# where vowel signs are not \w characters.
LETTER = r"[\w\u0900-\u097F]"
DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# Phone numbers read out in pieces: "98 29 0 451 27", "nau aath do nau shunya ...". Whisper also drops or
# merges digits, so there is no fixed shape: they are only looked for right after someone mentions a phone or number.
DIGIT_WORDS = (r"zero|shunya|shunia|shoonya|sunya|ek|do|teen|tiin|tin|chaar|char|paanch|panch|paach|chhe|chhah|chah|cheh|che|saat|sat|aath|aat|ath"
               r"|nau|one|two|three|four|five|six|seven|eight|nine|शून्य|ज़ीरो|जीरो|एक|दो|तीन|चार|पाँच|पांच|पाच|छह|छः|छे|सात|आठ|नौ")
SPOKEN_DIGITS = rf"(?:\d{{1,5}}(?!\d)|(?:double\s+|triple\s+)?(?:{DIGIT_WORDS})(?!{LETTER}))"
SPOKEN_NUMBER = re.compile(rf"(?<!{LETTER}){SPOKEN_DIGITS}(?:(?:\s*[,-]\s*|\.?\s+){SPOKEN_DIGITS})*(?![\d/]|\.\d)", re.IGNORECASE)
PHONE_CUE = re.compile(rf"(?<!{LETTER})(?:phone|fone|mobile|whatsapp|contact|number|nambar|numbar|फ़ोन|फोन|मोबाइल|नंबर|नम्बर)(?!{LETTER})",
                       re.IGNORECASE)
DATE = re.compile(r"\d{1,2}[ -]\d{1,2}[ -](?:19|20)\d\d")

# (tag, regex). The "value" group, if present, is what gets masked.
INDIAN_PATTERNS = [
    ("AADHAAR", re.compile(r"\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b")),
    ("ABHA", re.compile(r"\b\d{2}-\d{4}-\d{4}-\d{4}\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}(?!\d)")),
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    # Hospital IDs: the keyword must be a whole word and the value must contain a digit,
    # so "regular" or "OPD mein" are left alone.
    ("ID", re.compile(
        r"\b(?:UHID|MRN|OPD|IPD|reg(?:istration)?)\b\.?\s*(?:no\.?|number|#)?\s*[:\-]?\s*"
        r"(?P<value>(?=[A-Z0-9-]*\d)[A-Z0-9-]{4,})\b",
        re.IGNORECASE,
    )),
    # Lab report headers: "Sample ID: 23/4567", "Lab No. LB-2231"
    ("ID", re.compile(
        r"\b(?:patient\s*id|sample\s*(?:id|no)|lab\s*(?:id|no)|bill\s*no|barcode|accession\s*no|visit\s*(?:id|no))\b"
        r"\.?\s*[:\-]?\s*(?P<value>(?=[A-Z0-9/-]*\d)[A-Z0-9/-]{3,})",
        re.IGNORECASE,
    )),
    ("PINCODE", re.compile(r"\b(?:pin(?:code)?|pin code)\s*[:\-]?\s*(?P<value>[1-9]\d{5})\b", re.IGNORECASE)),
    ("PERSON", re.compile(
        r"\b(?:mera|meri|mere|my|patient(?:'s)?|beti|beta|bete|wife|husband|father|mother|papa|mummy)"
        r"\s+(?:ka\s+|ki\s+|ke\s+)?(?:naam|name)\s+(?:is\s+|hai\s+)?(?P<value>" + CAPITALISED_NAME + ")",
        re.IGNORECASE,
    )),
    # Same, written in lower case ("mera naam sunita sharma hai"): only with the
    # strong "naam ... hai" frame; the value is trimmed at function words.
    ("PERSON_LOWER", re.compile(
        r"\b(?:mera|meri|mere|patient\s+ka|inka|unka|beti\s+ka|bete\s+ka)\s+naam\s+"
        r"(?P<value>[a-z]{3,}(?:\s+[a-z]{3,})?)\s+(?:hai|hain|h)\b",
    )),
    ("PERSON", re.compile(r"\b(?:Mr|Mrs|Ms|Shri|Smt|Kumari)\.?\s+(?P<value>" + CAPITALISED_NAME + ")")),
    ("PERSON", re.compile(r"\b(?:patient\s*)?name\s*[:\-]\s*(?:(?:Mr|Mrs|Ms|Shri|Smt|Kumari|Baby|Master)\.?\s+)?"
                          r"(?P<value>" + REPORT_NAME + ")", re.IGNORECASE)),
    # Report headers without the word "name": "Patient: Ramesh Sharma Age: 45", "Pt : Mrs. Sunita"
    ("PERSON", re.compile(r"\b(?:patient|pt)\.?\s*[:\-]\s*(?:(?:Mr|Mrs|Ms|Shri|Smt|Kumari|Baby|Master)\.?\s+)?"
                          r"(?P<value>" + REPORT_NAME + ")", re.IGNORECASE)),
    # "Priya ji, dawai li aapne?" ("Theek ji", "Doctor ji" are filtered out below)
    ("PERSON_JI", re.compile(r"\b(?P<value>[A-Z][a-z]{2,})\s+[Jj]i\b")),
    # Reports in Hindi or Hinglish, any case: "rogi ka naam : sunita sharma"
    ("PERSON", re.compile(r"\b(?:patient|rogi|mariz|marij|mareez|mareej)\s+ka\s+naam\s*[:\-]\s*(?:(?:shri|shrimati|smt|kumari)\.?\s+)?"
                          r"(?P<value>[a-z]{2,}(?: [a-z]{2,})?)", re.IGNORECASE)),
    # Devanagari: "मेरा नाम सुनीता शर्मा है", "मैं पूजा हूँ", "श्रीमती सुनीता"
    ("PERSON", re.compile(r"(?:मेरा|मेरी|मेरे)\s+नाम\s+(?P<value>" + HINDI_WORD + r"(?:\s+" + HINDI_WORD + r")?)\s+(?:है|हैं)")),
    ("PERSON", re.compile(r"मैं\s+(?:(?:इनकी|उनकी|इनका|उनका)\s+)?(?:(?:बेटी|बेटा|पत्नी|पति|भाई|बहन|बहू|माँ)\s+)?"
                          r"(?P<value>" + HINDI_WORD + r")\s+(?:हूँ|हूं|हू)")),
    ("PERSON", re.compile(r"(?:श्री|श्रीमती|कुमारी|सुश्री)\s+(?P<value>" + HINDI_WORD + r"(?:\s+" + HINDI_WORD + r")?)")),
    # "main Pooja hoon", "main inki beti Pooja hoon"
    ("PERSON", re.compile(
        r"\b(?:main|mai|mein)\s+(?:(?:inki|unki|inka|unka|iski|uski|inke|unke)\s+)?"
        r"(?:(?:beti|beta|bete|wife|husband|patni|pati|bhai|behen|bahu|maa|mummy|papa|daughter|son)\s+)?"
        r"(?P<value>" + CAPITALISED_NAME + r")\s+(?:hoon|hun|hu|hai)\b",
        re.IGNORECASE,
    )),
]


# ---------- Where someone lives ----------
_NUMBER = r"\d+[a-z]?(?:\s?[/-]\s?(?:\d+[a-z]?|[a-z]|bi|si|di)\b)?"
PLACE_PATTERNS = [re.compile(p, re.IGNORECASE) for p in (
    rf"\b(?:house|haaus|makan|makaan|ghar|flat|flait|phlait|phlat|plot|plaat|gali|h\.?)\s*(?:number|nambar|nammar|no)\b\.?\s*[:#-]?\s*{_NUMBER}",
    rf"\b(?:flat|flait|phlait|phlat|plot|plaat|house|makan|makaan)\s+{_NUMBER}\b",
    r"\bse[ck]t[oa]r\s*-?\s*\d+[a-z]?\b",
    r"\bblo(?:c)?k\s+(?:[a-z]|bi|si|di)\b",
    r"\b(?:civil|sivil|police|model|modal)\s+(?:lines|laains|town|taaun)\b",
    # one word: "Vijaynagar", "Patparganj", "Fatehgarh"
    r"\b(?!bharpur)[a-z]{3,}(?:nagar|ganj|gunj|garh|abad|aabaad|pur|puram|patnam|gaanv|gaon|puri)\b",
)]
# "Malviya Nagar", "Green Park Apartments", by sound: the word before it has to be one that isn't an everyday word
# ("kal road accident hua" is no address).
LOCALITY = {sound(w) for w in """nagar vihar enclave enklev inklev puram mohalla muhalla colony koloni kaloni apartment apartments apartment residency layout ganj
    marg society sosayti sosaiti road rod gali chowk chauk bagh park garden gardan street strit lane bazaar extension cantt kunj niketan town taaun""".split()}
# "Kota se aaya hoon", "Rewa mein rehte hain": any word that isn't an everyday word
COMES_FROM = re.compile(r"\b(?P<value>[a-z]{4,})\s+(?:se\s+(?:hoon|hain|hai|aay?[aie]\b|aa\s+rah[aie]|aay?[aie]?\s+h)|(?:mein|me)\s+reh?[at][ah]?t?[aie]\b"
                        r"|k[aei]\s+reh?ne\s+(?:wal|vaal|vaal))", re.IGNORECASE)


@dataclass
class Redaction:
    text: str
    mapping: dict = field(default_factory=dict)  # tag -> original value

    def restore(self, text):
        """Put the original values back (only ever done locally)."""
        for tag, value in sorted(self.mapping.items(), key=lambda kv: -len(kv[0])):
            text = text.replace(tag, value)
        return text

    @property
    def counts(self):
        counts = {}
        for tag in self.mapping:
            kind = tag.strip("<>").rsplit("_", 1)[0]
            counts[kind] = counts.get(kind, 0) + 1
        return counts


class Redactor:
    """One Redactor per consultation, so tags stay consistent across utterances."""

    def __init__(self, analyzer=None, known_names=()):
        """known_names: names we already know (e.g. the selected patient's), always masked."""
        self.analyzer = analyzer
        self.known_names = [n.strip() for n in known_names if n and n.strip()]
        self.mapping = {}  # tag -> value
        self._tags = {}    # (kind, normalised value) -> tag

    def _tag_for(self, kind, value):
        key = (kind, value.lower().strip())
        if key not in self._tags:
            n = sum(1 for k in self._tags if k[0] == kind) + 1
            tag = f"<{kind}_{n}>"
            self._tags[key] = tag
            self.mapping[tag] = value.strip()
        return self._tags[key]

    def _find_spans(self, text):
        spans = []  # (start, end, kind)
        digits = text.translate(DEVANAGARI_DIGITS)  # same length, so spans line up with `text`
        for kind, pattern in INDIAN_PATTERNS:
            for m in pattern.finditer(digits):
                start, end = m.span("value") if "value" in pattern.groupindex else m.span()
                if kind == "PERSON_LOWER":
                    trimmed = _trim_lower_name(text, start, end)
                    if trimmed:
                        spans.append((*trimmed, "PERSON"))
                    continue
                if kind == "PERSON" and text[start:end].lower() in NOT_NAMES:
                    continue
                if kind == "PERSON_JI":
                    if text[start:end].lower() in NOT_NAMES | HINGLISH_WORDS | MEDICAL_TERMS | STOPWORDS:
                        continue
                    kind = "PERSON"
                spans.append((start, end, kind))

        spans += _listed_names(text)
        for pattern in UNLISTED_NAMES:
            for m in pattern.finditer(text):
                trimmed = _trim_lower_name(text, *m.span("value"), NOT_A_NAME_SOUNDS, sound)
                if trimmed:
                    spans.append((*trimmed, "PERSON"))

        places = _places(text)

        if self.analyzer is not None:
            try:
                results = self.analyzer.analyze(text=text, language="en", entities=list(PRESIDIO_ENTITIES))
            except Exception:
                logger.warning("Presidio failed, using regex patterns only.", exc_info=True)
                results = []
            for r in results:
                if r.score < 0.6:
                    continue
                kind = PRESIDIO_ENTITIES[r.entity_type]
                if kind == "EMAIL":
                    spans.append((r.start, r.end, kind))
                    continue
                trimmed = _trim_name_span(text, r.start, r.end)
                if trimmed and not reads_like_a_medicine(text, *trimmed):  # a guess only: listed names and "mera naam X" stay masked
                    spans.append((*trimmed, kind))
        spans = [(start, _end_of_name(text, start, end) if kind == "PERSON" else end, kind) for start, end, kind in spans]
        # "Salem Qureshi" is a person, although Salem is a city
        places = [p for p in places if not any(s[2] == "PERSON" and s[0] <= p[0] and p[1] <= s[1] and s[1] - s[0] > p[1] - p[0] for s in spans)]
        # "Gandhi Nagar" is a place: as a person's name it would also hide "Nagar" everywhere else
        return places + [s for s in spans if s[2] not in ("PERSON", "PLACE") or not any(s[0] < e and b < s[1] for b, e, _ in places)]

    def redact_many(self, texts):
        """
        Redact a whole consultation. Two passes: the first finds names, the
        second also masks those names wherever else they appear ("Ramesh ji"
        three lines before "mera naam Ramesh Sharma hai").
        """
        found = [self._find_spans(t) for t in texts]
        for spans, phones in zip(found, _spoken_phones(texts), strict=True):
            spans.extend(phones)

        names = {}  # name or part of a name -> the full name
        for full in self.known_names:
            for part in [full, *full.split()]:
                if len(part) >= 3 and part.lower() not in NOT_NAMES:
                    names.setdefault(part, full)
        people = [text[start:end] for text, spans in zip(texts, found, strict=True) for start, end, kind in spans if kind == "PERSON"]
        for full in sorted(people, key=lambda name: -len(name.split())):  # "Ramesh ji" is the "Ramesh Sharma" who comes later
            for part in [full, *full.split()]:
                if len(part) >= 3 and part.lower() not in NOT_NAMES:
                    names.setdefault(part, full)

        patterns = []
        for part in sorted(names, key=len, reverse=True):
            # A single name part that is also a Hindi word only counts when capitalised.
            flags = 0 if part != names[part] and part.lower() in COMMON_WORD_NAMES else re.IGNORECASE
            patterns.append((re.compile(rf"(?<!{LETTER}){re.escape(part)}(?!{LETTER})", flags), names[part]))

        out = []
        for text, spans in zip(texts, found, strict=True):
            spans = list(spans)
            for pattern, full in patterns:
                for m in pattern.finditer(text):
                    spans.append((m.start(), m.end(), "PERSON", full))
            out.append(self._substitute(text, spans))
        return out

    def redact(self, text):
        return self.redact_many([text])[0]

    def _substitute(self, text, spans):
        # An email or a number is one whole: a name inside it, or running into it, must not break it up.
        whole = [s for s in spans if s[2] not in ("PERSON", "PLACE")]
        spans = whole + [s for s in spans if s[2] in ("PERSON", "PLACE") and not any(s[0] < w[1] and w[0] < s[1] for w in whole)]
        # Longest span wins; on a tie prefer the one carrying a full name ("Sunita" -> "Sunita Verma").
        spans = sorted(spans, key=lambda s: (s[0], -(s[1] - s[0]), len(s) == 3))
        kept = []
        for span in spans:
            if kept and span[0] < kept[-1][1]:
                continue
            kept.append(span)

        pieces, last = [], 0
        for span in kept:
            start, end, kind = span[:3]
            value = span[3] if len(span) > 3 else text[start:end]  # a name part shares its full name's tag
            pieces.append(text[last:start])
            pieces.append(self._tag_for(kind, value))
            last = end
        pieces.append(text[last:])
        return "".join(pieces)

    def result(self, text):
        return Redaction(text=text, mapping=dict(self.mapping))


def _spoken_phones(texts):
    """Spans of phone numbers read out in pieces, for each line. The number often comes in the reply ("Number bataiye." "98 29 ...")."""
    found, waiting, started = [], 0, False  # waiting: how many more lines may hold the number
    for text in texts:
        spans, digits = [], text.translate(DEVANAGARI_DIGITS)
        for m in SPOKEN_NUMBER.finditer(digits):
            before = digits[:m.start()]
            cues = list(PHONE_CUE.finditer(before))
            near = before[cues[-1].end():] if cues else before if waiting else None
            if near is None or len(near) > 40 or re.search(r"\d", near) or DATE.fullmatch(m.group()):
                continue
            pieces = re.findall(rf"\d+|{SPOKEN_DIGITS}", m.group(), re.IGNORECASE)
            count = sum(len(p) if p.isdigit() else {"double": 2, "triple": 3}.get(p.split()[0].lower(), 1) for p in pieces)
            half = re.fullmatch(r"\d{5}", m.group()) and (started or m.group()[0] in "6789")  # "98290", then "45127" in the next line
            if count >= 7 or half:
                spans.append((*m.span(), "PHONE"))
        found.append(spans)
        started = bool(spans) or (started and waiting > 1)
        waiting = 2 if spans or PHONE_CUE.search(digits) else max(0, waiting - 1)
    return found


def _end_of_name(text, start, end):
    """The end of a name without the label of the next field of a report."""
    return next((m.start() for m in LABEL_AFTER_NAME.finditer(text, start) if m.end() == end), end)


def _trim_name_span(text, start, end):
    """
    Keep only the leading capitalised words of a spaCy PERSON/LOCATION span,
    stopping at the first Hinglish/English function word. Returns None if
    nothing name-like is left.
    """
    words = []
    end = start + len(text[start:end].split("\n")[0])  # in a report the next line is something else ("Sunita Verma\nCollected")
    for m in re.finditer(r"\S+", text[start:end]):
        word = m.group().strip(".,?!;:")
        lower = word.lower()
        if lower in NOT_A_NAME or sound(word) in NOT_A_NAME_SOUNDS or is_medicine(word) or not word[:1].isupper():
            break
        words.append((start + m.start(), start + m.start() + len(word)))
    if not words or words[-1][1] - words[0][0] < 3:
        return None
    return words[0][0], words[-1][1]


def _listed_names(text):
    """Spans of common Indian names in any case, with the names next to them ("jyoti sharma")."""
    def kind(word):
        key = sound(word)
        if key in WORD_SOUNDS or key in EVERYDAY_SOUNDS:
            return "word"
        return "name" if word.lower() not in NOT_A_NAME and is_name(word) else None

    spans, words = [], list(re.finditer(r"[A-Za-z]+", text))
    i = 0
    while i < len(words):
        kinds, first = [], i
        while i < len(words) and kind(words[i].group()) and (i == first or text[words[i - 1].end():words[i].start()] == " "):
            kinds.append(kind(words[i].group()))
            i += 1
        if not kinds:
            i += 1
            continue
        start, end = words[first].start(), words[i - 1].end()
        following = words[i].group().lower() if i < len(words) and text[end:words[i].start()] == " " else ""
        if "name" not in kinds:  # only everyday words: look at the place
            in_sentence = text[:start].strip() and not re.search(r"[.?!:]\s*$", text[:start])
            common = all(sound(w.group()) in WORD_SOUNDS for w in words[first:i])
            i_am = following in ("hoon", "hun", "hu") and re.search(r"\bmain?\s$", text[:start], re.IGNORECASE)
            if not (following in AFTER_A_NAME or (following == "ko" and common) or i_am or (in_sentence and text[start].isupper())):
                continue
        elif i - first == 1:  # a single listed name: an unknown word next to it is probably the other half ("rohan xaxa ko")
            def unknown(j):
                return 0 <= j < len(words) and len(words[j].group()) >= 4 and sound(words[j].group()) not in NOT_A_NAME_SOUNDS and not is_medicine(words[j].group())
            if following and unknown(i) and re.match(r"(?: (?:ne|ko|ka|ki|ke|ji|se)\b|,|\s*$)", text[words[i].end():], re.IGNORECASE):
                end = words[i].end()
            elif unknown(first - 1) and text[words[first - 1].end():start] == " " and kind(words[first - 1].group()) is None:
                start = words[first - 1].start()
        spans.append((start, end, "PERSON"))
    return spans


def _places(text):
    """Spans of cities, streets, house numbers and the like, in any case."""
    def everyday(word):
        return len(word) < 3 or sound(word) in NOT_A_NAME_SOUNDS or is_medicine(word)

    words = list(re.finditer(r"[A-Za-z]+", text))
    found = [m.span() for p in PLACE_PATTERNS for m in p.finditer(text)]
    found += [m.span() for m in words if is_city(m.group()) and not everyday(m.group())]
    found += [m.span("value") for m in COMES_FROM.finditer(text) if not everyday(m.group("value"))]
    for i, m in enumerate(words):
        if sound(m.group()) not in LOCALITY or re.match(r"\s+(?:count|forming)", text[m.end():]):
            continue
        start, k = m.start(), i - 1  # take in the words before it: "green park" + "apartments"
        while k >= 0 and i - k <= 3 and re.fullmatch(r"\.? ", text[words[k].end():start]) and (
                not everyday(words[k].group()) or sound(words[k].group()) in LOCALITY or re.fullmatch(r"[a-z]{1,2}", words[k].group(), re.IGNORECASE)
                and text[words[k].end()] == "."):
            start, k = words[k].start(), k - 1
        if start < m.start() and not all(sound(w.group()) in LOCALITY for w in words[k + 1:i]):
            found.append((start, m.end()))
    if not found:
        return []
    # "24, Shanti Nagar" and "Noida 201301": the number belongs to the address
    grown = []
    for start, end in found:
        if number := re.search(rf"(?<![\w.]){_NUMBER},?\s+$", text[:start], re.IGNORECASE):
            start = number.start()
        if pin := re.match(r"[\s,-]*[1-9]\d{5}(?!\d)", text[end:]):
            end += pin.end()
        grown.append((start, end))
    merged = []
    for start, end in sorted(grown):  # what lies side by side is one address
        if merged and re.fullmatch(r"[\s,]*", text[merged[-1][1]:start] if start > merged[-1][1] else ""):
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return [(start, end, "PLACE") for start, end in merged]


def _trim_lower_name(text, start, end, not_names=frozenset(STOPWORDS | NOT_NAMES), key=str.lower):
    """For lower-case names after "naam" or "Dr.": keep the words before the first function word."""
    words = []
    end = start + len(text[start:end].split("\n")[0])
    for m in re.finditer(r"\S+", text[start:end]):
        if key(m.group()) in not_names:
            break
        words.append((start + m.start(), start + m.end()))
    return (words[0][0], words[-1][1]) if words else None


def load_analyzer():
    """Presidio + spaCy small English model. Returns None if they aren't installed."""
    # tldextract (used by Presidio) logs a long traceback when offline.
    logging.getLogger("tldextract").setLevel(logging.CRITICAL)
    try:
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider

        provider = NlpEngineProvider(nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
        })
        return AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=["en"])
    except Exception:
        logger.warning("Presidio/spaCy not available; redaction uses regex patterns only.", exc_info=True)
        return None
