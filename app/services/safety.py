"""
Allergy check for the prescription: does any prescribed medicine belong to a
drug group the patient is allergic to? A safety net for common Indian OPD
brands, not a full drug-interaction database.
"""

import re
from functools import lru_cache

# Drug group -> generic and common Indian brand names in it.
GROUPS = {
    "penicillin": ["penicillin", "amoxicillin", "amoxycillin", "ampicillin", "augmentin", "amoxiclav",
                   "amoxyclav", "clavam", "moxikind", "cloxacillin", "piperacillin", "mox"],
    "sulfa": ["sulfamethoxazole", "sulphamethoxazole", "cotrimoxazole", "septran",
              "bactrim", "sulfasalazine"],
    "nsaid": ["ibuprofen", "brufen", "combiflam", "diclofenac", "voveran", "aceclofenac", "zerodol",
              "hifenac", "naproxen", "aspirin", "ecosprin", "disprin", "mefenamic", "meftal", "ketorolac",
              "nimesulide", "etoricoxib"],
    "cephalosporin": ["cefixime", "taxim", "cefuroxime", "ceftum", "ceftriaxone", "cefpodoxime",
                      "cephalexin", "cefadroxil"],
    "macrolide": ["azithromycin", "azee", "azithral", "clarithromycin", "erythromycin"],
    "quinolone": ["ciprofloxacin", "ciplox", "levofloxacin", "ofloxacin", "norfloxacin", "moxifloxacin"],
    "paracetamol": ["paracetamol", "acetaminophen", "dolo", "crocin", "calpol", "pacimol", "combiflam"],
}

# How patients and doctors name the allergy -> drug group.
ALLERGY_WORDS = {
    "penicil": "penicillin", "amoxi": "penicillin", "augmentin": "penicillin",
    "sulf": "sulfa", "sulph": "sulfa", "septran": "sulfa",
    "nsaid": "nsaid", "aspirin": "nsaid", "ibuprofen": "nsaid", "brufen": "nsaid", "painkiller": "nsaid",
    "diclofenac": "nsaid",
    "cef": "cephalosporin", "cepha": "cephalosporin",
    "azithro": "macrolide", "macrolide": "macrolide", "erythro": "macrolide",
    "quinolone": "quinolone", "floxacin": "quinolone", "cipro": "quinolone",
    "paracetamol": "paracetamol", "crocin": "paracetamol", "dolo": "paracetamol",
}


# "No known allergies", "Denies any drug allergy", "Nil", "NKDA": not an allergy.
NO_ALLERGY = re.compile(r"^\W*(?:no|not|none|nil|nkda|nka|n/?a|denies|denied|without|unknown|koi nahi|nahi)\b", re.IGNORECASE)


def _allergy_name(item):
    """What the allergy is to, without the reaction: "Penicillin (causes rash)" -> "penicillin"."""
    return re.sub(r"\s*\([^)]*\)?", "", item).strip().lower() or item.lower()


def allergy_list(*sources):
    """
    Merge allergies from comma-separated strings and/or lists, without duplicates or "none known" entries.
    The same allergy with and without the reaction is one entry, and the one that names the reaction is kept.
    """
    out = {}
    for source in sources:
        # a comma inside brackets, "Penicillin (rash, swelling)", doesn't start a new allergy
        items = re.split(r",(?![^(]*\))", source) if isinstance(source, str) else (source or [])
        for item in items:
            item = item.strip()
            if not item or NO_ALLERGY.match(item):
                continue
            name = _allergy_name(item)
            if name not in out or ("(" in item and "(" not in out[name]):
                out[name] = item  # a replaced entry keeps its place in the list
    return list(out.values())


def _group_of(allergy):
    text = allergy.lower()
    return next((group for word, group in ALLERGY_WORDS.items() if word in text), None) or \
        next((group for group, names in GROUPS.items() if sounds_like(_allergy_name(allergy)) in names), None)


def _sound(word):
    """One key for the ways a medicine is written after listening: "bruphen" and "brufen", "penisillin" and "penicillin"."""
    word = word.lower()
    for a, b in (("ph", "f"), ("ck", "k"), ("ce", "se"), ("ci", "si"), ("cy", "si"), ("c", "k"), ("q", "k"), ("x", "ks"), ("z", "s"), ("y", "i"), ("w", "v"), ("aa", "a"),
                 ("ee", "i"), ("oo", "u")):
        word = word.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", word)


def _letters_apart(a, b, most):
    """Changed, missing or extra letters between two words, or most + 1 if there are more."""
    if abs(len(a) - len(b)) > most:
        return most + 1
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row, last = [i], row
        for j, y in enumerate(b, 1):
            row.append(min(last[j] + 1, row[j - 1] + 1, last[j - 1] + (x != y)))
        if min(row) > most:
            return most + 1
    return row[-1]


@lru_cache(maxsize=500)
def sounds_like(text):
    """
    The medicine of GROUPS that a misheard or misspelled name means: "bufen" -> "brufen", "combi flam" -> "combiflam". None if it is
    spelled right, or like none of them. Only for the name of a medicine or an allergy: in a sentence "mental" would become Meftal.
    """
    words = [w for w in re.findall(r"[a-z]+", text.lower()) if w not in GENERIC and w != "mental" and not NOT_A_MEDICINE.fullmatch(w)]  # "metal" isn't Meftal
    names = {name for group in GROUPS.values() for name in group}
    if names & set(words):
        return None
    best = None
    for word in [*words, *(a + b for a, b in zip(words, words[1:], strict=False))]:
        key = _sound(word)
        if len(key) < 5:
            continue
        for name in sorted(names):
            other = _sound(name)
            most = 2 if min(len(key), len(other)) >= 9 else 1
            if len(other) >= 5 and key[0] == other[0] and (apart := _letters_apart(key, other, most)) <= most and (best is None or apart < best[0]):
                best = (apart, name)
    return best and best[1]


# What people are allergic to besides medicines
NOT_A_MEDICINE = re.compile(r"\b(?:dust|dhool|pollen|mites?|mou?ld|smoke|dhua?n|perfumes?|latex|rubber|nickel|metal|soap|sabun|pets?|cats?|dogs?|fur|insects?|bees?|wasps?|stings?|mosquito\w*|"
                            r"foods?|nuts?|peanuts?|cashews?|moongfali|milk|doodh|dairy|lactose|eggs?|anda|fish|machh?li|prawns?|shrimps?|shellfish|sea ?food|soya?|wheat|gluten|gehu|"
                            r"mushrooms?|brinjal|baingan|tomato\w*|strawberr\w*|hay ?fever|weather|cold|sun|sunlight|grass|plants?|hair dye|dyes?|contrast|iodine)\b", re.IGNORECASE)


def unknown_allergies(allergies):
    """The allergies whose name this check doesn't know, so that it can't warn: misheard ones like "diffen", or medicines outside GROUPS."""
    return [a for a in allergies if not _group_of(a) and not NOT_A_MEDICINE.search(_allergy_name(a))]


def _words(text):
    """"Tab Brufen-400" -> {"tab", "brufen"}; hyphenated names also count joined ("cotrimoxazole")."""
    text = text.lower()
    return set(re.findall(r"[a-z]{2,}", text)) | {w.replace("-", "") for w in re.findall(r"[a-z]+(?:-[a-z]+)+", text)}


# Words in an allergy or a medicine entry that don't name a drug.
GENERIC = {"drug", "drugs", "allergy", "allergic", "medicine", "medicines", "tab", "tablet", "tablets", "cap", "capsule",
           "syp", "syrup", "inj", "injection", "cream", "ointment", "drops", "gel", "mg", "ml", "gm", "to", "and", "the",
           "of", "with", "all", "group", "type", "forte", "plus", "ds", "sr", "xr", "acid", "sodium"}


def conflicts(allergies, medications):
    """
    allergies: list of allergy strings. medications: list of dicts with "name".
    Returns warnings like "Augmentin 625: patient is allergic to Penicillin (penicillin group)".
    """
    warnings = []
    for med in medications:
        name = med["name"] if isinstance(med, dict) else str(med)
        meant = sounds_like(name) if isinstance(med, dict) else None  # a word of the advice has to be spelled right
        med_words = _words(name) | ({meant} if meant else set())
        for allergy in allergies:
            group = _group_of(allergy)
            direct = (_words(allergy) & _words(name)) - GENERIC
            in_group = bool(group) and not med_words.isdisjoint(GROUPS[group])
            if direct or in_group:
                sounds = [f"“{heard}” sounds like {known.capitalize()}" for heard, known in ((_allergy_name(allergy), sounds_like(_allergy_name(allergy))), (name, meant)) if known]
                why = f" ({', '.join([*sounds, f'{group} group'])})" if in_group and not direct else ""
                warnings.append(f"{name}: patient is allergic to {allergy}{why}")
                break
    return warnings


ALLERGY_TALK = re.compile(r"\b(?:allerg|alarj|elarj|aalarj)", re.IGNORECASE)
NOT_ALLERGIC = re.compile(r"\b(?:no|not|none|nope|never|nahi|nahin|nai|isn't|don't|without)\b", re.IGNORECASE)


def _drug_words(text):
    """The words of a text that name a drug group: [(word, group)]."""
    found = []
    for word in re.findall(r"[a-z]{3,}", text.lower()):
        group = next((g for stem, g in ALLERGY_WORDS.items() if word.startswith(stem)), None) or \
            next((g for g, names in GROUPS.items() if word in names), None)
        if not group and (meant := sounds_like(word)):  # "bufen se allergy hai"
            word, group = meant, next(g for g, names in GROUPS.items() if meant in names)
        if group:
            found.append((word, group))
    return found


# Splits "Penicillin se allergy hai toh Azithral likh raha hoon": the second medicine is a treatment, not an allergy.
PART = re.compile(r"[,;:]|\b(?:so|toh|isliye|because|kyunki|but|lekin|par|instead)\b", re.IGNORECASE)
# A medicine that is prescribed or taken: "Dolo lijiye", "Crocin leta hoon", "I'll give you Azithral".
TREATMENT = re.compile(r"\b(?:give|giving|prescrib\w*|start\w*|take|takes|taking|try|likh\w*|le rah\w+|le lo|lo|lijiye|lijie|leta|leti|lete|lena|leni|loonga|"
                       r"loongi|de rah\w+|deta|deti|dete|doonga|doongi|dunga|dungi|denge|khaiye|khaie|khao|chal rah\w+)\b", re.IGNORECASE)


# "Penicillin leti hoon toh rash ho jaata hai": taken, but it is the allergy
REACTION = re.compile(r"\b(?:rash\w*|react\w*|itch\w*|hives|swell\w*|swollen|khujli|daane|dane|sujan|soojan|saans)\b", re.IGNORECASE)
YES = re.compile(r"\W*(?:yes|yeah|yep|haan?|ji)\b", re.IGNORECASE)
ONLY_YES = re.compile(r"\W*(?:(?:yes|yeah|yep|haan?|ji|hai|hain|i|do|have|doctor|sir|madam)\b\W*)+$", re.IGNORECASE)
WHICH = re.compile(r"\b(?:kis|kaun\w*|kya|which|what)\b", re.IGNORECASE)


def _asks_about_allergies(text, reply):
    """"Koi allergy hai?", and also "Koi allergy toh nahi hai?"; but not "Accha, koi allergy nahi hai." unless the reply is a yes."""
    sentences = re.findall(r"[^.?!]*\w[^.?!]*[.?!]?", text)
    asked = any(s.endswith("?") or not NOT_ALLERGIC.search(s) for s in sentences if ALLERGY_TALK.search(s))
    return asked or bool(ALLERGY_TALK.search(sentences[-1]) and YES.match(reply))


def _allergies_in(text, asked=False):
    """[(word, group)] for the allergies a text states. asked: it answers a question about allergies, so it needn't say the word."""
    found = []
    for sentence in re.split(r"[.?!]", text):
        parts = PART.split(sentence)
        if not asked and not any(ALLERGY_TALK.search(p) and not NOT_ALLERGIC.search(p) for p in parts):
            continue
        for part in parts:
            about_allergy = ALLERGY_TALK.search(part)
            if not NOT_ALLERGIC.search(part) and (about_allergy or not TREATMENT.search(part) or (asked and REACTION.search(sentence))):
                found += _drug_words(part)
    return found


def heard_allergies(turns):
    """
    Drug allergies said in the conversation, found by rules and not by the LLM: {group: word}. turns: [(speaker, text)] in order.
    Either said in one sentence ("Penicillin se allergy hai"), or in the reply to the doctor's question ("Haan, penicillin se").
    Only the next speaker's reply counts: what the doctor says after "koi allergy nahi hai" is the prescription.
    """
    heard = {}
    turns = [t for t in turns if re.search(r"\w", t[1])]
    for i, (speaker, text) in enumerate(turns):
        if not ALLERGY_TALK.search(text):
            continue
        found = _allergies_in(text)
        for k in (i + 1, i + 3):  # the reply; and after a bare "Haan hai." the one to "Kis se?"
            if speaker == "Patient" or k >= len(turns) or (turns[k][0] in (speaker, "Doctor") and speaker != "Speaker"):
                break
            reply = turns[k][1]
            if k == i + 1 and (not _asks_about_allergies(text, reply) or re.match(r"\W*(?:\w+\W+)?" + NOT_ALLERGIC.pattern, reply, re.IGNORECASE)):
                break
            said = _allergies_in(reply, asked=True)
            found += said
            if said or k > i + 1 or not ONLY_YES.match(reply) or not WHICH.search(turns[k + 1][1] if k + 1 < len(turns) else ""):
                break
        for word, group in found:
            heard.setdefault(group, word)
    return heard


def add_heard_allergies(note, turns):
    """
    Put an allergy into the draft note that was said but that the LLM left out, so the doctor sees it and the check below can
    warn. A small local model once left out a penicillin allergy and prescribed penicillin. turns: [(speaker, text)].
    """
    known = {_group_of(a) for a in note.subjective.allergies}
    note.subjective.allergies += [word.capitalize() for group, word in heard_allergies(turns).items() if group not in known]
    return note


# ---------- Medicines in the advice ----------
# The patient takes a medicine that is named there, unless the words right around it clearly say otherwise. In doubt the doctor gets a
# warning: one click too many is better than a missed allergy.

# One instruction at a time: "Stop Combiflam and take Dolo" is two.
ORDER = re.compile(r"[.;!?\n]|\b(?:but|lekin|then|so|isliye|therefore)\b|(?:,|\band\b|\baur\b)\s*(?=(?:take|start|use|continue|give|apply|add)\b)", re.IGNORECASE)
# "Don't skip Augmentin", "Augmentin band mat kijiye": two times no, so the patient takes it.
_ENDING = r"(?:skip|miss|stop|forget|discontinu|leav|interrupt)\w*"
_CHHODNA = r"(?:band|bandh|chh?od\w*|bh[ou]+l\w*|miss|skip)"
KEEP_ON = re.compile(rf"\b(?:not|never|don't|without)\s+(?:\w+\s+)?{_ENDING}(?:\s+(?:to\s+)?(?:tak|us)(?:e|ing))?|\b{_CHHODNA}\s+(?:mat|na|nahin?)\b|\b(?:mat|na|nahin?)\s+{_CHHODNA}\b",
                     re.IGNORECASE)
_DRUG = "|".join(sorted({*(name for names in GROUPS.values() for name in names), *GROUPS}, key=len, reverse=True))
# What may stand between "don't" and the medicine: "do not take any more tablets like ..."
_FILL = (r"(?:to|be|ever|again|tak(?:e|ing)|us(?:e|ing)|giv(?:e|ing)|start(?:ing)?|any|all|the|your|her|his|more|other|further|medicines?|tablets?|drugs?|painkillers?|antibiotics?|"
         r"like|such|as|containing|from|of|group|\d+|mg)")
_ITEM = rf"(?>{_DRUG})\w*+(?:\W+{_FILL})*+"  # ?> and + keep a long list from being tried in millions of ways
_SEPARATOR = r"\s*(?:,|/|&|\bor\b|\band\b|\baur\b|\bya\b)+\s*"
NOT_THIS = re.compile(rf"\b(?:avoid\w*|stop\w*|discontinu\w*|never|no|not|don't|cannot|can't|without|instead\s+of|rather\s+than)\s+(?:{_FILL}\s+)*(?:{_ITEM}{_SEPARATOR}(?:{_FILL}\s+)*)*$|"
                      r"\b(?:switch|chang)\w*\s+from\s+$", re.IGNORECASE)
NOT_THIS_EITHER = re.compile(rf"\bavoid\w*\s+(?:[\w-]+\s+){{0,2}}[\w-]+{_SEPARATOR}$", re.IGNORECASE)  # "avoid alcohol and aspirin"
WHEN_AND_HOW_MUCH = re.compile(r"^\W*(?:\d|once|twice|thrice|daily|every|for\b|bd\b|od\b|tds\b|tid\b|din\b|roj|subah|raat|after|before)", re.IGNORECASE)
# "aspirin bilkul mat lijiye", "Augmentin ki jagah ...", "Augmentin should be avoided"
_HINGLISH_FILL = (r"(?:bilkul|kabhi|bhi|ab|phir|dobara|tablets?|goli|dawai|dawa|wali|koi|group|ki|ka|ko|jaisi|len[aie]|khaan[aie]|hi|to|\d+|mg|"
                  rf"aur|ya|(?>{_DRUG}))")
THIS_NOT = re.compile(rf"^\W*(?:{_HINGLISH_FILL}\s+)*(?:mat|nahin?|na|band|bandh|chh?od\w*)\b|^\s*(?:\d+\s*(?:mg)?\s+)?k[ie]\s+(?:jagah|jagha|badle|bajaa?y)|"
                      rf"^\W*(?:(?:and|or|(?>{_DRUG})\w*+)\W+)*(?:(?:should|must|is|was|are|were|has|have|been|to|be)\s+)+(?:avoid|stop|discontinu|not\b)", re.IGNORECASE)
# "Not on an empty stomach", "doodh ke saath mat lijiye": how to take it, so the patient takes it.
HOW = re.compile(r"\b(?:empty\s+stomach|khaa?li\s+pet|with|without|together|before|after|until|later|(?:more|longer)\s+than|at\s+(?:night|bedtime)|in\s+the\s+morning|midway|early|"
                 r"k[ei]\s+saa?th|se\s+pehle|ke\s+baad|se\s+(?:zyada|jyada)|raat|subah|bina)\b", re.IGNORECASE)
# The allergy itself: "allergic to penicillin", "penicillin allergy"
ITS_ALLERGY = (re.compile(rf"\ballerg\w*\s*(?:to|:|-)\s*(?:{_FILL}\s+)*(?:[\w-]+{_SEPARATOR})*$", re.IGNORECASE),
               re.compile(r"^\s+(?:se\s+|ki\s+|related\s+|drug\s+)?allerg(?!\w*\s+test)", re.IGNORECASE))


def _told_to_take(text):
    """The words of the instructions in a text, without the medicines that the patient should not take."""
    words = []
    for order in ORDER.split(text.replace("’", "'")):
        order = KEEP_ON.sub(" ", order)
        for m in re.finditer(r"[A-Za-z]+(?:-[A-Za-z]+)*", order):
            before, after = order[:m.start()], order[m.end():]
            if ITS_ALLERGY[0].search(before) or ITS_ALLERGY[1].match(after):
                continue
            not_this = NOT_THIS.search(before) or THIS_NOT.match(after) or \
                (NOT_THIS_EITHER.search(before) and not WHEN_AND_HOW_MUCH.match(after))
            if not not_this or HOW.search(after):
                words.append(m.group())
    return words


def note_conflicts(note, patient):
    """
    Conflicts between a note's medicines and every allergy known (record + this visit).
    The rest of the plan is checked too: a weaker model often writes the prescription under "Advice".
    """
    allergies = allergy_list(patient.get("allergies") or "", note["subjective"]["allergies"])
    plan = note["plan"]
    warnings = conflicts(allergies, plan["medications"])
    elsewhere = [("Advice", x) for x in plan.get("advice") or []] + [("Tests", x) for x in plan.get("investigations") or []] + \
        [("Follow-up", plan.get("follow_up") or "")] + [("Medicines", m.get("instructions") or "") for m in plan["medications"] if isinstance(m, dict)]
    names = [_allergy_name(a) for a in allergies]
    seen = {w.split(":")[0].split()[0].lower() for w in warnings}
    for place, text in elsewhere:
        for word in _told_to_take(text):
            if word.lower() in seen or len(word) < 3:
                continue
            for warning in conflicts(names, [word]):
                seen.add(word.lower())
                allergy = allergies[next(i for i, n in enumerate(names) if f"allergic to {n}" in warning)]
                warnings.append(f'{word}, under "{place}": patient is allergic to {allergy}')
    return warnings
