from app.schemas.soap import SOAPNote
from app.services.safety import add_heard_allergies, allergy_list, conflicts, heard_allergies, note_conflicts


def test_allergy_list_merges_sources():
    assert allergy_list("Sulfa drugs, none", ["sulfa drugs", "Penicillin"]) == ["Sulfa drugs", "Penicillin"]


def test_same_allergy_with_and_without_the_reaction_is_one():
    assert allergy_list("Penicillin", ["Penicillin (causes rash)"]) == ["Penicillin (causes rash)"]
    assert allergy_list("Penicillin (rash, swelling), Sulfa drugs", ["penicillin"]) == ["Penicillin (rash, swelling)", "Sulfa drugs"]
    assert conflicts(["Penicillin (rash, swelling)"], [{"name": "Augmentin 625"}])


def test_group_and_direct_conflicts():
    meds = [{"name": "Augmentin 625"}, {"name": "Dolo 650"}, {"name": "Septran DS"}, {"name": "Pan D"}]
    found = conflicts(["Penicillin", "Sulfa drugs"], meds)
    assert found == ["Augmentin 625: patient is allergic to Penicillin (penicillin group)",
                     "Septran DS: patient is allergic to Sulfa drugs (sulfa group)"]
    assert conflicts(["Dolo"], [{"name": "Dolo 650"}]) == ["Dolo 650: patient is allergic to Dolo"]
    assert conflicts([], meds) == []


def test_brand_with_strength_and_prefix():
    meds = [{"name": "Tab Brufen-400"}, {"name": "Co-trimoxazole DS"}, {"name": "Dolo 650"}]
    assert [w.split(":")[0] for w in conflicts(["Aspirin", "sulfa"], meds)] == ["Tab Brufen-400", "Co-trimoxazole DS"]


def test_no_known_allergies_is_not_an_allergy():
    assert allergy_list(["No known drug allergies", "Denies allergies", "NKDA", "Nitrofurantoin"]) == ["Nitrofurantoin"]


def _heard(*lines, first="Doctor"):
    other = {"Doctor": "Patient", "Patient": "Doctor"}[first]
    return heard_allergies([((first, other)[i % 2], line) for i, line in enumerate(lines)])


def test_allergies_are_heard_in_the_conversation():
    assert _heard("Kisi dawai se allergy hai?", "Haan, penicillin se. Rash ho jaate hain.") == {"penicillin": "penicillin"}
    assert _heard("Any allergies?", "Penicillin, sulfa and aspirin.") == {"penicillin": "penicillin", "sulfa": "sulfa", "nsaid": "aspirin"}
    assert _heard("Mujhe sulfa se allergy hai.", first="Patient") == {"sulfa": "sulfa"}
    assert _heard("I'm allergic to amoxicillin. No other allergies.", first="Patient") == {"penicillin": "amoxicillin"}
    assert _heard("Jab Augmentin li thi toh allergy ho gayi thi.", first="Patient") == {"penicillin": "augmentin"}
    assert _heard("Penicillin se nahi, sulfa se allergy hai.", first="Patient") == {"sulfa": "sulfa"}
    assert heard_allergies([("Speaker", "Any allergies?"), ("Speaker", "Yes, penicillin.")]) == {"penicillin": "penicillin"}
    assert _heard("Penicillin se allergy nahi hai.", first="Patient") == {}


def test_allergies_in_other_ways_of_asking_and_answering():
    """Said in ways that a stricter version of these rules missed."""
    for lines in (["Aapko koi allergy toh nahi hai?", "Haan, penicillin se hai."], ["Kisi dawai se allergy to nahi?", "Penicillin se."],
                  ["You don't have any allergies, do you?", "Yes, penicillin."], ["Accha, toh koi allergy nahi hai.", "Haan hai, penicillin se."],
                  ["Koi allergy?", "Haan, penicillin leti hoon toh rash ho jaata hai."], ["Any allergies?", "When I take penicillin I get a rash."],
                  ["Koi allergy hai?", "Haan hai.", "Kis se?", "Penicillin se."]):
        assert _heard(*lines) == {"penicillin": "penicillin"}, lines
    assert heard_allergies([("Doctor", "Any allergies?"), ("Patient", ""), ("Patient", "Uh, yes, amoxycillin.")]) == {"penicillin": "amoxycillin"}


def test_the_prescription_is_not_an_allergy():
    """Regression: "koi allergy nahi hai" and then "Augmentin likh raha hoon" put an Augmentin allergy into the note."""
    for lines in (["Kisi dawai se allergy hai?", "Nahi doctor, koi allergy nahi hai.", "Theek hai, main Augmentin likh raha hoon."],
                  ["Do you have any allergies?", "No allergies that I know of.", "Good. Take ibuprofen after food."],
                  ["Any allergies?", "No, none.", "I'll give you penicillin."],
                  ["Koi allergy?", "Haan, dhool se.", "Theek hai, Azithral 500 likh raha hoon."],
                  ["Kisi dawai se allergy?", "Nahi doctor. Crocin leta hoon."],
                  ["Koi allergy?", "Dhool se. Crocin leta hoon roz."],
                  ["Koi allergy toh nahi hai?", "Nahi.", "Augmentin likh raha hoon."],
                  ["Accha, toh koi allergy nahi hai.", "Crocin leta hoon roz."],
                  ["Allergies nahi hai. Aur koi dawai lete ho?", "Haan, Crocin."],
                  ["Koi allergy?", "Haan, dhool se.", "Kaunsi dawai li?", "Crocin."]):
        assert _heard(*lines) == {}, lines
    for lines in (["Mujhe kisi dawai se allergy nahi hai.", "Accha, toh Dolo 650 lijiye."],
                  ["Skin par allergy ho gayi hai doctor.", "Dolo aur cream likh deta hoon."], ["Dust allergy hai", "Cetirizine lijiye"]):
        assert _heard(*lines, first="Patient") == {}, lines
    # the medicine given instead is not one of the allergies
    for line in ("Penicillin se allergy hai toh Azithral likh raha hoon.", "Since you're allergic to penicillin, I'll give you azithromycin.",
                 "I'll give you azithromycin because you're allergic to penicillin."):
        assert _heard(line) == {"penicillin": "penicillin"}, line


def test_an_allergy_the_llm_left_out_still_warns():
    """Regression: a small local model left the allergy out of the note and prescribed penicillin."""
    note = SOAPNote.model_validate({"chief_complaint": "Weakness", "subjective": {"history_of_present_illness": "Weakness"}, "objective": {},
                                    "assessment": {}, "plan": {"medications": [{"name": "Penicillin"}]}})
    lines = [("Doctor", "Kisi dawai se allergy hai?"), ("Patient", "Haan, penicillin se.")]
    assert note_conflicts(note.model_dump(), {}) == []
    add_heard_allergies(note, lines)
    assert note.subjective.allergies == ["Penicillin"]
    assert note_conflicts(note.model_dump(), {}) == ["Penicillin: patient is allergic to Penicillin"]
    assert add_heard_allergies(note, lines).subjective.allergies == ["Penicillin"]  # not twice
