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
