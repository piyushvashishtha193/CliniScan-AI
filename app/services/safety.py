"""
Allergy check for the prescription: does any prescribed medicine belong to a
drug group the patient is allergic to? A safety net for common Indian OPD
brands, not a full drug-interaction database.
"""

import re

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
    return next((group for word, group in ALLERGY_WORDS.items() if word in text), None)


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
        med_words = _words(name)
        for allergy in allergies:
            group = _group_of(allergy)
            direct = (_words(allergy) & med_words) - GENERIC
            in_group = bool(group) and not med_words.isdisjoint(GROUPS[group])
            if direct or in_group:
                why = f" ({group} group)" if in_group and not direct else ""
                warnings.append(f"{name}: patient is allergic to {allergy}{why}")
                break
    return warnings


def note_conflicts(note, patient):
    """Conflicts between a note's prescribed medicines and every allergy known (record + this visit)."""
    allergies = allergy_list(patient.get("allergies") or "", note["subjective"]["allergies"])
    return conflicts(allergies, note["plan"]["medications"])
