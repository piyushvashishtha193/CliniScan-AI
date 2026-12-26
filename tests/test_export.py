import pytest

from app.schemas.soap import SOAPNote
from tests.test_notes import VALID

pytest.importorskip("fpdf")
from app.services.export import note_pdf  # noqa: E402


def test_pdf_is_generated_with_non_latin_characters():
    note = SOAPNote.model_validate(VALID).model_dump()
    note["plan"]["advice"] = ["ORS – 1 packet in 1 L water", "Rest ≥ 3 days", "बुखार हो तो दिखाएं"]
    pdf = note_pdf(note, {"name": "Ramesh Sharma", "age": 45, "sex": "M"}, "04 Dec 2026", reviewed=False)
    assert pdf.startswith(b"%PDF") and len(pdf) > 1000


def test_prescription_pdf():
    from app.services.export import prescription_pdf

    note = SOAPNote.model_validate(VALID).model_dump()
    pdf = prescription_pdf(note, {"name": "Ramesh Sharma", "age": 45, "sex": "M", "allergies": "Sulfa"}, "04 Dec 2026",
                           reviewed=True)
    assert pdf.startswith(b"%PDF")



def test_prescription_lists_record_and_visit_allergies(tmp_path):
    pdfplumber = pytest.importorskip("pdfplumber")
    from app.services.export import prescription_pdf

    note = SOAPNote.model_validate(VALID).model_dump()
    note["subjective"]["allergies"] = ["Penicillin"]
    path = tmp_path / "rx.pdf"
    path.write_bytes(prescription_pdf(note, {"name": "Asha", "allergies": "Sulfa drugs"}, "25 Dec 2026", reviewed=False))
    with pdfplumber.open(path) as pdf:
        text = pdf.pages[0].extract_text()
    assert "Allergies: Sulfa drugs, Penicillin" in text
    assert "Not valid as a prescription" in text


def test_medicine_title_does_not_repeat_the_strength():
    from app.services.export import med_title

    assert med_title({"name": "Dolo 650", "dose": "650 mg"}) == "Dolo 650"
    assert med_title({"name": "Pan D", "dose": "40 mg"}) == "Pan D 40 mg"
    assert med_title({"name": "Azee 500", "dose": "1 tablet"}) == "Azee 500 1 tablet"
