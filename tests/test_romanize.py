from app.services.romanize import has_devanagari, romanize


def test_romanize_hinglish():
    assert romanize("मेरा नाम सुनीता शर्मा है।") == "mera naam sunita sharma hai."
    assert romanize("तीन दिन से बुखार है") == "teen din se bukhaar hai"
    assert romanize("समझना करना पानी") == "samajhna karna paani"


def test_mixed_text_digits_and_roman_pass_through():
    assert romanize("Dolo 650 दिन में तीन बार") == "Dolo 650 din mein teen baar"
    assert romanize("फ़ोन ९८२९० ४५१२७") == "fon 98290 45127"
    assert romanize("No Hindi here") == "No Hindi here"
    assert not has_devanagari("abc") and has_devanagari("abc है")
