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


def test_allergies_are_heard_in_the_conversation():
    assert heard_allergies(["Kisi dawai se allergy hai?", "Haan, penicillin se. Rash ho jaate hain."]) == {"penicillin": "penicillin"}
    assert heard_allergies(["Mujhe sulfa se allergy hai."]) == {"sulfa": "sulfa"}
    assert heard_allergies(["I'm allergic to amoxicillin. No other allergies."]) == {"penicillin": "amoxicillin"}
    for lines in (["Any allergies?", "No, none.", "I'll give you penicillin."], ["Penicillin se allergy nahi hai."],
                  ["Kisi dawai se allergy?", "Nahi doctor. Crocin leta hoon."], ["Dust allergy hai", "Cetirizine lijiye"]):
        assert heard_allergies(lines) == {}, lines


def test_an_allergy_the_llm_left_out_still_warns():
    """Regression: a small local model left the allergy out of the note and prescribed penicillin."""
    note = SOAPNote.model_validate({"chief_complaint": "Weakness", "subjective": {"history_of_present_illness": "Weakness"}, "objective": {},
                                    "assessment": {}, "plan": {"medications": [{"name": "Penicillin"}]}})
    lines = ["Kisi dawai se allergy hai?", "Haan, penicillin se."]
    assert note_conflicts(note.model_dump(), {}) == []
    add_heard_allergies(note, lines)
    assert note.subjective.allergies == ["Penicillin"]
    assert note_conflicts(note.model_dump(), {}) == ["Penicillin: patient is allergic to Penicillin"]
    assert add_heard_allergies(note, lines).subjective.allergies == ["Penicillin"]  # not twice
