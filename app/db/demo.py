"""Made-up patients and visits for the public demo, so a visitor sees a working clinic straight away."""

from datetime import datetime, timedelta
from types import SimpleNamespace

from app.db import repository
from app.db.database import connect
from app.schemas.soap import SOAPNote

PATIENTS = [
    {"name": "Sunita Verma", "age": 45, "sex": "F", "conditions": "Type 2 diabetes", "allergies": "Penicillin"},
    {"name": "Ramesh Gupta", "age": 62, "sex": "M", "conditions": "Hypertension", "allergies": None},
    {"name": "Aarav Mehta", "age": 28, "sex": "M", "conditions": None, "allergies": "Sulfa drugs"},
]

# A draft with a planted mistake: the patient is allergic to penicillin, so the allergy check has something to catch.
THROAT = {
    "note": {
        "chief_complaint": "Sore throat and fever for four days",
        "subjective": {"history_of_present_illness": "Four days of fever with a painful throat, worse on swallowing. No breathlessness.",
                       "symptoms": ["Fever", "Sore throat", "Pain on swallowing"], "duration": "4 days",
                       "allergies": ["Penicillin"], "current_medications": ["Metformin 500 mg"]},
        "objective": {"vitals": ["Temp 101 F"], "examination_findings": ["Tonsils enlarged with pus"]},
        "assessment": {"provisional_diagnosis": ["Acute tonsillitis"]},
        "plan": {"medications": [
            {"name": "Augmentin 625", "dose": "625 mg", "frequency": "Twice daily", "duration": "5 days", "instructions": "After food"},
            {"name": "Dolo 650", "dose": "650 mg", "frequency": "Three times daily", "duration": "3 days", "instructions": "If fever"}],
            "investigations": ["CBC if fever continues"], "advice": ["Warm salt water gargles", "Plenty of fluids"],
            "follow_up": "After 5 days"},
    },
    "talk": [
        ("Doctor", "Namaste, bataiye kya takleef hai?"),
        ("Patient", "Namaste doctor. Char din se bukhar hai aur gale mein bahut dard hai."),
        ("Doctor", "Khana nigalne mein dard hota hai? Saans lene mein koi dikkat?"),
        ("Patient", "Nigalne mein bahut dard hai. Saans theek hai."),
        ("Doctor", "Kisi dawai se allergy hai?"),
        ("Patient", "Haan, penicillin se. Pichli baar poore sharir par rash ho gaya tha."),
        ("Doctor", "Aur sugar ki dawai chal rahi hai?"),
        ("Patient", "Haan, Metformin 500, subah shaam."),
        ("Doctor", "Tonsils mein pus hai aur bukhar 101 hai. Main dawai likh raha hoon, paanch din leni hai. "
                   "Bukhar na utre toh CBC karwa lena."),
    ],
}
KNEE = {
    "note": {
        "chief_complaint": "Knee pain while climbing stairs",
        "subjective": {"history_of_present_illness": "Right knee pain for two months, worse on stairs and after sitting for long.",
                       "symptoms": ["Knee pain", "Morning stiffness"], "duration": "2 months"},
        "objective": {"vitals": ["BP 146/90"], "examination_findings": ["Crepitus in the right knee"]},
        "assessment": {"provisional_diagnosis": ["Osteoarthritis of the right knee"]},
        "plan": {"medications": [
            {"name": "Dolo 650", "dose": "650 mg", "frequency": "Twice daily", "duration": "5 days", "instructions": "After food"}],
            "investigations": ["X-ray right knee"], "advice": ["Quadriceps exercises", "Avoid squatting"], "follow_up": "After 2 weeks"},
    },
    "talk": [
        ("Doctor", "Ramesh ji, ghutne ka dard kab se hai?"),
        ("Patient", "Do mahine se, daayan ghutna. Seedhi chadhne mein zyada hota hai."),
        ("Doctor", "Subah uthne par akad rehti hai?"),
        ("Patient", "Haan, das minute tak."),
        ("Doctor", "X-ray karwa lijiye. Neeche baithna avoid kijiye aur exercise roz karni hai."),
    ],
}


def seed(db_path=None):
    """Fill an empty database. Returns False if it already has patients."""
    if repository.list_patients(db_path=db_path):
        return False
    ids = [repository.create_patient(**p, db_path=db_path) for p in PATIENTS]
    now = datetime.now()
    _visit(ids[1], KNEE, now - timedelta(days=9), reviewed=True, db_path=db_path)
    _visit(ids[0], THROAT, now - timedelta(minutes=12), reviewed=False, db_path=db_path)
    return True


def _visit(patient_id, visit, when, reviewed, db_path):
    lines, clock = [], 0
    for speaker, text in visit["talk"]:
        end = clock + max(2, len(text) // 14)
        lines.append(SimpleNamespace(speaker=speaker, start=clock, end=end, text=text))
        clock = end + 1
    result = SimpleNamespace(
        note=SOAPNote.model_validate(visit["note"]), utterances=lines, role_method="llm",
        transcription=SimpleNamespace(language="hi", duration=clock), redaction=SimpleNamespace(counts={}),
        labelled_text=lambda redacted=True: "\n".join(f"{u.speaker}: {u.text}" for u in lines),
    )
    cid = repository.save_consultation(patient_id, result, language="hi", llm_provider="gemini", reviewed=reviewed, db_path=db_path)
    stamp = when.isoformat(sep=" ", timespec="seconds")
    with connect(db_path) as conn:
        conn.execute("UPDATE consultations SET created_at = ?, reviewed_at = CASE WHEN reviewed THEN ? END WHERE id = ?",
                     (stamp, stamp, cid))
