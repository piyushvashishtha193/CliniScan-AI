"""
Medicine names, so that redaction.py doesn't take "Brufen" for a person or a place and hide it from the LLM.
Common names in an Indian OPD, plus the endings that generic names share. Not a drug database.
"""

import re

from app.services.indian_names import sound
from app.services.safety import GROUPS

MEDICINES = {name for names in GROUPS.values() for name in names} | set("""
    metformin glycomet gluconorm amaryl glimepiride gliclazide voglibose sitagliptin januvia galvus jardiance insulin lantus mixtard
    amlodipine amlong stamlo telmisartan telma losartan losar olmesartan enalapril envas ramipril cardace atenolol metoprolol metolar propranolol ciplar
    furosemide lasix aldactone spironolactone hydrochlorothiazide clopidogrel clopilet atorvastatin atorva rosuvastatin rosuvas warfarin
    pantoprazole pantocid pantop omeprazole omez rabeprazole razo esomeprazole ranitidine rantac famotidine domperidone domstal ondansetron ondem emeset vomikind
    digene gelusil eno mucaine sucralfate dulcolax cremaffin isabgol loperamide eldoper racecadotril redotil electral ors
    cetirizine cetzine okacet levocetirizine levocet xyzal montelukast montair montek allegra fexofenadine avil benadryl ascoril corex grilinctus alkof
    sinarest cheston wikoryl vicks otrivin salbutamol asthalin levolin budecort foracort seroflo duolin deriphyllin
    zerodol dolokind ultracet tramadol volini moov betadine soframycin candid clotrimazole fluconazole ketoconazole albendazole zentel ivermectin
    metronidazole flagyl metrogyl norflox oflox zenflox zanocin monocef doxycycline linezolid meropenem nitrofurantoin
    thyronorm eltroxin thyroxine levothyroxine prednisolone wysolone omnacortil dexamethasone dexona betnesol hydroxychloroquine
    alprazolam alprax clonazepam lorazepam escitalopram nexito sertraline amitriptyline gabapentin pregabalin levetiracetam phenytoin
    shelcal calcirol becosules neurobion limcee zincovit revital folvite orofer autrin livogen dexorange
""".split())
MEDICINE_SOUNDS = {sound(name) for name in MEDICINES}
# amoxicillin, azithromycin, telmisartan, atorvastatin, ...
GENERIC = re.compile(r"[a-z]{2,}(?:cillin|mycin|micin|floxacin|cycline|prazole|conazole|dazole|bendazole|sartan|statin|dipine|olol|formin|gliptin|gliflozin|glitazone|fenac|profen|coxib|"
                     r"zepam|zolam|setron|semide|thiazide|tidine|terizine|triptan|lukast|cortisone|solone|parin|xaban)", re.IGNORECASE)

# What stands right before or after a medicine: "Tab Zifi", "allergic to Zifi", "Zifi 200 mg", "Zifi se allergy", "Zifi li thi", "Zifi likh raha hoon"
BEFORE = re.compile(r"\b(?:tab|tablets?|cap|capsules?|syp|syrup|inj|injection|goli|dawai|dawa|takes?|took|taking|prescribed?|allergic\s+to|allergy\s+to|started\s+on|dose\s+of|continue|stop|start)\.?\s+$",
                    re.IGNORECASE)
AFTER = re.compile(r"\s+(?:\d+(?:\.\d+)?\s*(?:mg|ml|mcg|gm)\b|(?:se|ki|to)\s+allerg|"
                   r"(?:nahin?\s+|mat\s+|bhi\s+|hi\s+)?(?:li\s+th[iae]|li\s+hai|le\s+(?:rah[aei]|li|lo|lena|sakt[aei])|let[aei]|lena|leni|lijiye|lo\b|khaiye|kha\s+(?:rah[aei]|li)|khaa?yi|likh|chal\s+rah[ai]|band\s+kar|continue|din\s+mein\s+\w+\s+baar))",
                   re.IGNORECASE)


def is_medicine(word):
    """"Brufen", "brufan" (as the speech model spells it), "Combiflam-400", "Rabeprazole"."""
    word = re.match(r"[A-Za-z]*", word).group()
    return bool(word) and (word.lower() in MEDICINES or (len(word) >= 5 and sound(word) in MEDICINE_SOUNDS) or bool(GENERIC.fullmatch(word)))


def reads_like_a_medicine(text, start, end):
    """The words around it say that text[start:end] is taken or prescribed. For names that aren't in the list above."""
    return bool(BEFORE.search(text[:start]) or AFTER.match(text, end))
