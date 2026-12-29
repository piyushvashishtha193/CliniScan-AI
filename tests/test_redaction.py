import re
from types import SimpleNamespace

from app.services.redaction import Redactor

# Regex-only redactor (no Presidio/spaCy needed), which is what CI runs.


def test_indian_identifiers_are_masked():
    r = Redactor()
    text = r.redact("Number 98290 12345 hai, Aadhaar 2345 6789 1234, UHID: JPR-20441, pin code 302017.")
    assert "98290" not in text and "2345 6789" not in text and "JPR-20441" not in text and "302017" not in text
    assert "<PHONE_1>" in text and "<AADHAAR_1>" in text and "<ID_1>" in text and "<PINCODE_1>" in text


def test_clinical_numbers_are_kept():
    text = "Teen din se fever, BP 140/90, sugar 180, Dolo 650 din mein 3 baar."
    assert Redactor().redact(text) == text


def test_name_from_hinglish_phrase_is_masked_everywhere():
    r = Redactor()
    lines = r.redact_many(["Ramesh ji, kya hua?", "Mera naam Ramesh Sharma hai."])
    assert lines == ["<PERSON_1> ji, kya hua?", "Mera naam <PERSON_1> hai."]
    assert r.mapping["<PERSON_1>"] == "Ramesh Sharma"


def test_known_patient_name_is_masked():
    r = Redactor(known_names=["Sunita Verma"])
    assert r.redact("sunita ko 2 din se khansi hai") == "<PERSON_1> ko 2 din se khansi hai"


def test_same_value_gets_same_tag_and_restores():
    r = Redactor()
    out = r.redact_many(["Call 9876543210", "Haan 9876543210 pe"])
    assert out == ["Call <PHONE_1>", "Haan <PHONE_1> pe"]
    assert r.result("").restore("Contact: <PHONE_1>") == "Contact: 9876543210"


def test_role_words_are_not_names():
    assert Redactor().redact("Mera naam Doctor nahi hai") == "Mera naam Doctor nahi hai"


def test_hospital_ids_need_a_digit_and_whole_keyword():
    r = Redactor()
    assert r.redact("regular checkup ke liye OPD mein aaiye") == "regular checkup ke liye OPD mein aaiye"
    assert r.redact("reg no. 55321, IPD number A-4471") == "reg no. <ID_1>, IPD number <ID_2>"


def test_self_introduction_and_greetings():
    r = Redactor(known_names=["Sunita Verma"])
    out = r.redact_many(["Namaste, bataiye.", "Sunita ji ko bukhar hai, main inki beti Pooja hoon.", "Main theek hoon."])
    assert out == ["Namaste, bataiye.", "<PERSON_1> ji ko bukhar hai, main inki beti <PERSON_2> hoon.", "Main theek hoon."]
    assert r.mapping == {"<PERSON_1>": "Sunita Verma", "<PERSON_2>": "Pooja"}


def test_name_part_that_is_a_hindi_word_stays():
    from app.services.redaction import Redactor

    r = Redactor(known_names=["Mohan Lal"])
    out = r.redact_many(["Mohan ji, aankh kab se lal hai?", "Lal ji aaye the"])
    assert out == ["<PERSON_1> ji, aankh kab se lal hai?", "<PERSON_1> ji aaye the"]


def test_devanagari_names_and_digits():
    from app.services.redaction import Redactor

    r = Redactor()
    out = r.redact_many(["मेरा नाम सुनीता शर्मा है, फ़ोन ९८२९० ४५१२७", "सुनीता जी, कब से?", "मैं इनकी बेटी पूजा हूँ"])
    assert out == ["मेरा नाम <PERSON_1> है, फ़ोन <PHONE_1>", "<PERSON_1> जी, कब से?", "मैं इनकी बेटी <PERSON_2> हूँ"]


def test_lower_case_name_after_naam():
    from app.services.redaction import Redactor

    r = Redactor()
    assert r.redact_many(["mera naam sunita sharma hai", "sunita ji", "mera naam kya hai"]) == [
        "mera naam <PERSON_1> hai", "<PERSON_1> ji", "mera naam kya hai"]


def test_lab_report_header():
    from app.services.redaction import Redactor

    r = Redactor()
    out = r.redact_many(["Patient Name : MRS. SUNITA SHARMA  Age: 45", "Sample ID: 23/4567 Lab No. LB-2231"])
    assert out == ["Patient Name : MRS. <PERSON_1>  Age: 45", "Sample ID: <ID_1> Lab No. <ID_2>"]


class FakeAnalyzer:
    """Tags the given words as people, like spaCy does with capitalised Hinglish words."""

    def __init__(self, *words):
        self.words = words

    def analyze(self, text, language, entities):
        from types import SimpleNamespace as NS

        return [NS(entity_type="PERSON", score=0.85, start=text.index(w), end=text.index(w) + len(w))
                for w in self.words if w in text]


def test_everyday_hinglish_words_are_not_names():
    r = Redactor(FakeAnalyzer("Raat", "Halki", "Agar", "Ramesh"))
    lines = ["Raat mein 101 tak jaata hai. Halki khansi hai.", "Agar fever nahi utra to CBC.", "Ramesh, kab se?"]
    assert r.redact_many(lines) == [*lines[:2], "<PERSON_1>, kab se?"]


def test_a_medicine_is_never_hidden():
    for line in ("Doctor saab, mujhe Brufen se allergy hai.", "Combiflam likh deta hoon", "Telmisartan 40 roz lijiye", "Augmentin mat lijiye"):
        assert Redactor(FakeAnalyzer("Brufen", "Combiflam", "Telmisartan", "Augmentin")).redact(line) == line


def test_an_introduced_name_is_masked_even_if_it_is_a_word():
    assert Redactor().redact("Mera naam Subah hai") == "Mera naam <PERSON_1> hai"
    assert Redactor(known_names=["Subah Khan"]).redact("Subah ko fever hai") == "<PERSON_1> ko fever hai"


def test_report_header_without_the_word_name():
    r = Redactor(known_names=["Sunita Verma"])  # the report belongs to someone else, or the name is spelled differently
    assert r.redact("Patient: Ramesh Sharma Age: 45/M UHID: JPR-20441") == "Patient: <PERSON_1> Age: 45/M UHID: <ID_1>"
    assert Redactor().redact("Pt : Mrs. SUNITA DEVI Sex: F") == "Pt : Mrs. <PERSON_1> Sex: F"


def test_the_next_label_is_no_part_of_the_name():
    for text, taken in (("Patient: Ramesh Gupta Age: 62/M", "Ramesh Gupta Age"), ("Ramesh Gupta Age/Sex: 62/M", "Ramesh Gupta Age/Sex"),
                        ("Name: Ramesh Gupta Age 62 M", "Ramesh Gupta Age"), ("Ramesh Gupta Date: 12 Nov 2026", "Ramesh Gupta Date")):
        r = Redactor(FakeAnalyzer(taken))  # spaCy takes the label into the name
        assert r.redact(text) == text.replace("Ramesh Gupta", "<PERSON_1>") and r.mapping == {"<PERSON_1>": "Ramesh Gupta"}
    assert Redactor(FakeAnalyzer("Rahul Date")).redact("Rahul Date ko fever hai") == "<PERSON_1> ko fever hai"  # Date is also a surname


def test_name_before_ji():
    lines = ["Priya ji, dawai li aapne?", "Theek ji, haan ji.", "Doctor ji, Priya ko bukhar hai."]
    assert Redactor().redact_many(lines) == ["<PERSON_1> ji, dawai li aapne?", lines[1], "Doctor ji, <PERSON_1> ko bukhar hai."]


def test_phone_numbers_read_out_in_pieces_are_masked():
    ask = "Apna phone number bata dijiye."
    for said in ("98 -65 -432 -1 Shunya.", "98 29 0, 451 27", "nau aath do nau shunya, char paanch ek do saat", "Haan, 98 290 45 127 hai.",
                 "98290", "नौ आठ दो नौ शून्य चार पाँच एक दो सात", "nau aath do nau shunya paach ek do saat teen", "नौ आठ दो नौ शून्य पाच एक दो सात तीन"):
        out = Redactor().redact_many([ask, said, "Theek hai."])
        assert "<PHONE_1>" in out[1], said
        assert not any(c.isdigit() for c in out[1].replace("<PHONE_1>", "")), out[1]
    assert Redactor().redact_many([ask, "98290", "Haan", "45127"]) == [ask, "<PHONE_1>", "Haan", "<PHONE_2>"]
    assert Redactor().redact("Mera number double nau aath do 451 27 hai") == "Mera number <PHONE_1> hai"


def test_medical_numbers_near_a_phone_stay_visible():
    lines = ["Report aane par phone karna.", "BP 130 by 80 hai, sugar 140, 160.", "Metformin 500, do baar, 30 din.", "HbA1c 7.2, 8.1"]
    assert Redactor().redact_many(lines) == lines
    for line in ("Sugar 140 150 160 170", "Phone karna, date 27-12-2026", "Mobile: 9829045127 Platelets 150000 - 450000 WBC 4000 - 11000",
                 "Phone par bataya ki weight 72, height 165"):
        assert Redactor().redact(line).replace("<PHONE_1>", "9829045127") == line


def test_name_in_lower_case_is_masked_with_hain_too():
    assert Redactor().redact("namaste doctor, mera naam sunita varma hain, mujhe bukhaar hai") == "namaste doctor, mera naam <PERSON_1> hain, mujhe bukhaar hai"


def test_common_names_are_masked_in_lower_case():
    for line, left in (("ramesh, aap baithiye", "<PERSON_1>, aap baithiye"), ("suresh kumar ne bheja hai", "<PERSON_1> ne bheja hai"),
                       ("guraprit sinh ko bukhaar hai", "<PERSON_1> ko bukhaar hai"), ("mere husband vikram ko dard hai", "mere husband <PERSON_1> ko dard hai"),
                       ("dr. lalthanpuia ne bola tha", "dr. <PERSON_1> ne bola tha"), ("zubeida ji, aaiye", "<PERSON_1> ji, aaiye")):
        assert Redactor().redact(line) == left


def test_names_that_are_everyday_words_need_a_name_like_place():
    for line in ("hospital mein bharti hona padega", "tulsi ka kaadha piyo", "iske kaaran dard hai", "dawai rakhi hai", "nasha band karo",
                 "aankhon ki jyoti kam hai", "mangal ko aana", "wala vishaanu", "mata ji ko sugar hai", "main pregnant hoon"):
        assert Redactor().redact(line) == line
    assert Redactor().redact("asha ko khansi hai") == "<PERSON_1> ko khansi hai"
    assert Redactor().redact("jyoti sharma ka test hua") == "<PERSON_1> ka test hua"
    assert Redactor().redact("main pooja hoon") == "main <PERSON_1> hoon"


def test_masking_check_stays_good():
    from eval import masking_eval
    names, hidden = masking_eval.run(None)  # without spaCy, so the lists and phrases alone
    assert all(ok >= total - 3 for ok, total, *_ in names.values()), names
    assert sum(len(words) for words in hidden.values()) <= 1, hidden


def test_a_name_ends_with_its_line():
    """Regression: an answer about a report said "The MCV value for Sunita Verma Collected"."""
    from app.services.redaction import _trim_lower_name, _trim_name_span

    text = "Sunita Verma\nCollected 20 Nov"
    assert _trim_name_span(text, 0, 22) == _trim_lower_name(text, 0, 22) == (0, 12)
    assert Redactor().redact("Patient: Sunita Verma\nCollected: 20 Nov") == "Patient: <PERSON_1>\nCollected: 20 Nov"
    assert Redactor().redact("Mrs. Sunita\nCollected today") == "Mrs. <PERSON_1>\nCollected today"


def test_addresses_and_cities_are_masked_in_any_case():
    for line, left in (("main jaipur se aaya hoon", "main <PLACE_1> se aaya hoon"), ("Hum Kota mein rehte hain.", "Hum <PLACE_1> mein rehte hain."),
                       ("ghar gandhi nagar mein hai", "ghar <PLACE_1> mein hai"), ("main sektar 15 se aayi hoon", "main <PLACE_1> se aayi hoon"),
                       ("Address: Flat 302, Green Park Apartments, Sector 21, Noida 201301", "Address: <PLACE_1>")):
        assert Redactor().redact(line) == left
    assert Redactor().redact_many(["Ghar Gandhi Nagar mein hai.", "Nagar nigam ka hospital hai."])[1] == "Nagar nigam ka hospital hai."


def test_everyday_uses_of_address_words_stay():
    for line in ("kal road accident hua, gali mein gir gaya", "mujhe pata nahi", "phir ghar gaya tha", "bharpur paani piyo", "colony count 100000",
                 "platelets 150000 hain", "park mein roz walk karo", "room number 5 mein jaiye", "bed number 12", "hospital se aaya hoon", "do guna kar do"):
        assert Redactor().redact(line) == line


def test_an_email_is_masked_whole():
    assert Redactor().redact("mail ramesh.k@gmail.com par bhejo") == "mail <EMAIL_1> par bhejo"


class GuessesEveryCapital:
    """Like spaCy on Hinglish: it takes any capitalised word for a person."""

    def analyze(self, text, language, entities):
        return [SimpleNamespace(start=m.start(), end=m.end(), score=0.85, entity_type="PERSON") for m in re.finditer(r"\b[A-Z][a-z]+", text)]


def test_a_medicine_is_not_hidden_as_a_person():
    for line in ("Mujhe Brufen se allergy hai", "Crocin li thi, do baar", "Toh Combiflam nahi lena, Dolo 650 likh raha hoon", "Rabeprazole subah", "Metaformin raat ko",
                 "Mujhe Zifi se allergy hai", "I am allergic to Zifi", "Zifi likh raha hoon", "Zifi 200 mg do baar", "Jhukne pe dard hai", "Sirf kamar mein"):
        assert Redactor(GuessesEveryCapital()).redact(line) == line
    assert Redactor(GuessesEveryCapital()).redact("Xaxa ko Brufen se allergy hai") == "<PERSON_1> ko Brufen se allergy hai"
    assert Redactor(GuessesEveryCapital()).redact("Ramesh le raha hai Dolo") == "<PERSON_1> le raha hai Dolo"  # a known name stays hidden
    assert Redactor().redact("Allergy Brufen se hai") == "Allergy Brufen se hai"


def test_no_medicine_sounds_like_a_known_name_or_city():
    from app.services.indian_names import is_city, is_name
    from app.services.medicines import MEDICINES
    assert not [m for m in MEDICINES if is_name(m) or is_city(m)]
