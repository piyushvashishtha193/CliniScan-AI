from app.services.redaction import HINGLISH_WORDS, STOPWORDS
from app.services.romanize import BY_SOUND, ENGLISH, _sound, has_devanagari, romanize


def test_romanize_hinglish():
    assert romanize("मेरा नाम सुनीता शर्मा है।") == "mera naam sunita sharma hai."
    assert romanize("तीन दिन से बुखार है") == "teen din se bukhaar hai"
    assert romanize("समझना करना पानी") == "samajhna karna paani"


def test_mixed_text_digits_and_roman_pass_through():
    assert romanize("Dolo 650 दिन में तीन बार") == "Dolo 650 din mein teen baar"
    assert romanize("फ़ोन ९८२९० ४५१२७") == "phone 98290 45127"
    assert romanize("No Hindi here") == "No Hindi here"
    assert not has_devanagari("abc") and has_devanagari("abc है")


def test_english_words_in_hindi_letters_get_their_english_spelling():
    assert romanize("किसी दबाई से आलर्जी है? हाँ, पेनेसिलिन से।") == "kisi dawai se allergy hai? haan, penicillin se."
    assert romanize("बीपी 130 भाय 80 है, शुगर कंट्रोल में नहीं") == "BP 130 by 80 hai, sugar control mein nahi"
    assert romanize("मेट्फोमिन 500, टैस्ट, रिपॉर्ट, फोन नम्मर") == "metformin 500, test, report, phone number"


def test_medicine_names_that_whisper_splits():
    assert romanize("इमलोडि पीन अब मत लीजिए, टेल मी सार्टन 40 मजी") == "amlodipine ab mat lijie, telmisartan 40 mg"
    assert romanize("क्रियातिनीन और पूताश्यम का टेस्ट") == "creatinine aur potassium ka test"
    assert romanize("एक पिन दो, माँ जी") == "ek pin do, maan ji"


def test_unknown_medicines_are_never_turned_into_known_ones():
    assert romanize("मेटोप्रोलोल") not in ENGLISH and romanize("एमिकासिन") not in ENGLISH
    for other in ("फेलोडि पीन", "फेलोडिपिन", "निमोडिपिन", "सिलनिडिपिन", "ओल्मे सार्टन", "लोसार्टन"):
        assert romanize(other) not in ENGLISH and "amlodipine" not in romanize(other) and "telmisartan" not in romanize(other)


def test_everyday_hindi_words_are_left_alone():
    changed = {w: BY_SOUND[_sound(w)] for w in HINGLISH_WORDS | STOPWORDS if BY_SOUND.get(_sound(w), w) != w}
    assert changed == {}


def test_dotted_letters_in_one_character_are_kept():
    assert romanize("\u0925\u094b\u095c\u093e \u095b\u0941\u0915\u093e\u092e") == "thora zukaam"  # was "tho kaam"
