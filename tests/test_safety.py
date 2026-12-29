import time

import pytest

from app.schemas.soap import SOAPNote
from app.services import safety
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


@pytest.mark.parametrize("heard, meant", [
    ("bufen", "brufen"), ("brufin", "brufen"), ("bruphem", "brufen"), ("pencilin", "penicillin"), ("penisilin (rash)", "penicillin"), ("crosin", "crocin"),
    ("combi flam", "combiflam"), ("kombiflame", "combiflam"), ("Augmenten 625", "augmentin")])
def test_a_misheard_medicine_is_found_by_its_sound(heard, meant):
    assert safety.sounds_like(heard) == meant


@pytest.mark.parametrize("name", ["Brufen", "diffen", "Metformin 500", "Telmisartan", "Amlodipine", "Pantoprazole", "Cetirizine", "Montelukast", "Domperidone",
                                  "Omeprazole", "Fexofenadine", "Doxycycline", "Metronidazole", "Salbutamol", "Prednisolone", "Dust", "ORS", ""])
def test_other_names_are_not_taken_for_a_medicine(name):
    assert safety.sounds_like(name) is None


def test_a_misheard_allergy_still_warns():
    combiflam = [{"name": "Combiflam"}]
    assert safety.conflicts(["bufen"], combiflam) == ["Combiflam: patient is allergic to bufen (“bufen” sounds like Brufen, nsaid group)"]
    assert safety.conflicts(["Brufen"], [{"name": "kombiflame"}]) == ["kombiflame: patient is allergic to Brufen (“kombiflame” sounds like Combiflam, nsaid group)"]
    assert safety.heard_allergies([("Patient", "Doctor saab, mujhe bufen se allergy hai.")]) == {"nsaid": "brufen"}
    note = {"subjective": {"allergies": ["Brufen"]}, "plan": {"medications": [], "advice": ["Think of your mental health"], "investigations": [], "follow_up": None}}
    assert safety.note_conflicts(note, {"allergies": None}) == []  # not Meftal


def test_an_allergy_the_check_does_not_know_is_named():
    assert safety.unknown_allergies(["diffen", "Penicillin (rash)", "bufen", "Dust", "sea food", "Peanuts", "Cetirizine", "Sulfa drugs"]) == ["diffen", "Cetirizine"]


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


TAKES_IT = [
    "Do not take Augmentin on an empty stomach", "Don't take Augmentin with milk", "Augmentin khaali pet mat lijiye", "Do not stop Augmentin early",
    "Don't stop Augmentin before 5 days", "Augmentin beech mein band mat kijiye", "Augmentin 625 subah shaam, thanda mat khaiye",
    "Take Augmentin without food", "Continue Augmentin, no need for a repeat test", "Mox 500 three times a day", "Take Co-amoxiclav for 5 days",
    "Augmentin lijiye, thanda mat khaiye", "If no improvement in 2 days start Augmentin", "If fever does not settle, add Augmentin 625",
    "If not better, Augmentin 625 for 5 days", "Avoid alcohol, Augmentin 625 for 5 days", "Do not take more than 2 Augmentin a day",
    "Never miss a dose of Augmentin", "Augmentin lena mat bhooliye", "Augmentin should not be taken with antacids", "Do not suddenly stop Augmentin",
    "Stop Dolo and take Amoxicillin", "Allergy test ke baad Augmentin lijiye", "Do not chew Augmentin, swallow it whole",
    "Don't take Amoxicillin and antacid together", "Amoxiclav doodh ke saath na lein", "Complete the course of Augmentin, do not leave it midway",
    "Augmentin ka course adhura mat chhodiye", "Mox 500 din mein teen baar, khaana chhodna nahi hai", "If there is no relief, start Augmentin after 2 days",
    "No spicy food. Augmentin twice daily", "Augmentin 625 1-0-1 x 5 days, avoid driving", "Do not double the dose of Augmentin if you miss one",
    "Agar bukhar na utre to Augmentin shuru karein", "Agar aaram nahi mile toh Moxikind 625 le lena", "Do not take Augmentin later than 9 pm",
    "Take plenty of water and don't lie down after Amoxicillin", "Ampicillin injection today, no milk products", "Augmentin raat ko mat lijiye, subah lijiye",
    "Not only Dolo but also Augmentin", "Do not share your Augmentin with anyone", "Augmentin se pet kharab ho to dahi khaiye, band na karein",
    "Paani zyada piyein aur Clavam 625 paanch din", "Without fail take Augmentin at 8 am and 8 pm", "Do not drink alcohol while on Augmentin",
]
DOES_NOT_TAKE_IT = [
    "Augmentin band kar dijiye", "Stop Augmentin if you get a rash", "Penicillin allergy, so azithromycin was given",
    "Avoid amoxicillin, ampicillin and Augmentin", "Do not take any penicillin", "Augmentin ki jagah Azithral lijiye",
    "Tell the chemist about your penicillin allergy", "Penicillin se allergy hai, yaad rakhein", "Communicate the penicillin allergy detail to the hospital",
    "Avoid penicillin", "Do not take Augmentin or amoxicillin", "Augmentin mat lijiye", "Never take penicillin again",
    "You are allergic to penicillin, tell every doctor", "Penicillin nahi leni hai", "Augmentin lena band kar dijiye", "Augmentin should be avoided",
    "Avoid alcohol and penicillin", "Take Azithral instead of Augmentin", "Use azithromycin, not Augmentin", "Please avoid Augmentin",
    "Aapko penicillin nahi leni chahiye", "Penicillin group ki dawai kabhi mat lena", "Inform dentist of penicillin allergy",
    "Do not use amoxicillin syrup at home", "Moxikind bandh kar dein", "Stop taking Augmentin from today", "Penicillin and Augmentin are not to be taken",
    "No penicillin, ampicillin or amoxicillin in future", "Augmentin ke badle Azee 500 lijiye", "Switch from Augmentin to Azithral",
    "Carry a card saying you are allergic to penicillin", "Penicillin wali koi dawa na lein", "Discontinue Amoxicillin",
    "Amoxicillin was stopped because of the rash", "Rather than Augmentin use Azithral 500", "Wear a penicillin allergy bracelet",
    "Kisi bhi doctor ko batayein ki penicillin se allergy hai", "Penicillin and Augmentin to be avoided",
]


@pytest.mark.parametrize("advice", TAKES_IT)
def test_how_to_take_a_medicine_is_not_a_no(advice):
    """Regression: "Do not take Augmentin on an empty stomach" was read as "don't take it", so an allergic patient got no warning."""
    assert len(_warned(advice=[advice])) == 1


@pytest.mark.parametrize("advice", DOES_NOT_TAKE_IT)
def test_a_clear_no_gives_no_warning(advice):
    assert _warned(advice=[advice]) == []


def test_a_long_list_of_medicines_does_not_stop_the_page():
    """Regression: 18 names after "avoid" took 10 seconds, and each further one twice as long."""
    start = time.perf_counter()
    _warned(advice=["avoid " + "moxikind mg or " * 60 + "hello", "avoid " + "sulfasalazine, " * 60 + "hello"])
    assert time.perf_counter() - start < 2


def _warned(allergies="Penicillin", **plan):
    note = {"subjective": {"allergies": []}, "plan": {"medications": [], "investigations": [], "advice": [], "follow_up": None, **plan}}
    return note_conflicts(note, {"allergies": allergies})


def test_a_medicine_written_under_advice_is_checked_too():
    """Regression: the backup model wrote the prescription under "Advice", and the allergy check read only the medicines."""
    assert _warned(advice=["Take Augmentin 625 twice a day for 5 days"]) == ['Augmentin, under "Advice": patient is allergic to Penicillin']
    assert _warned("Penicillin (causes rash)", advice=["Augmentin din mein do baar lijiye"]) == \
        ['Augmentin, under "Advice": patient is allergic to Penicillin (causes rash)']
    for advice in ("Take Augmentin 625, do not skip doses", "Don't skip Augmentin", "Avoid cold water. Augmentin 625 for 5 days",
                   "Stop Dolo and take Amoxicillin", "Amoxicillin 500 mg thrice daily"):
        assert len(_warned(advice=[advice])) == 1, advice
    assert _warned(follow_up="Start Augmentin if the fever is still there after 2 days")
    assert _warned(medications=[{"name": "Dolo 650", "instructions": "with Augmentin"}])
    # the same medicine is not reported twice
    assert len(_warned(medications=[{"name": "Augmentin 625"}], advice=["Take Augmentin after food"])) == 1


def test_a_medicine_to_avoid_is_not_a_conflict():
    for advice in ("Avoid penicillin", "Do not take Augmentin or amoxicillin", "Augmentin mat lijiye", "Never take penicillin again",
                   "You are allergic to penicillin, tell every doctor", "Penicillin nahi leni hai", "Drink more water", "Reduce salt"):
        assert _warned(advice=[advice]) == [], advice
    assert _warned("Sulfa drugs (skin rash)", advice=["Keep the skin clean and dry", "Take the medicine after food"]) == []
    assert _warned("Aspirin", advice=["Stop Combiflam and take Dolo 650"]) == []


def test_an_allergy_to_metal_is_not_one_to_meftal():
    assert safety.sounds_like("metal") is None and safety.sounds_like("Meftol") == "meftal"
    assert safety.conflicts(["Metal (rash)"], [{"name": "Combiflam"}]) == [] and safety.unknown_allergies(["Metal (rash)"]) == []
    assert _heard("Kisi cheez se allergy hai?", "Haan, metal se.") == {}
