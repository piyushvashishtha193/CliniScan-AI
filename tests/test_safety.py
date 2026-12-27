from app.services.safety import allergy_list, conflicts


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
