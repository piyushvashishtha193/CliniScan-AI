"""Real OCR (no fakes) on reports that are printed, scanned badly and photographed."""

import pytest

pytest.importorskip("rapidocr")
pypdfium2 = pytest.importorskip("pypdfium2")

from app.services import ocr, rag  # noqa: E402
from eval import rag_eval  # noqa: E402

PANELS = [(rag_eval.CBC, rag_eval.REPORTS[1][4][0][1])]


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    path = tmp_path_factory.mktemp("ocr") / "report.pdf"
    rag_eval.make_report(path, "Ramesh Sharma", "12 Nov 2026", PANELS, scanned=False)
    return path


def test_poor_scan_keeps_every_value_next_to_its_test(report, tmp_path):
    scan = tmp_path / "scan.pdf"
    scan.write_bytes(rag_eval.poor_scan(report.read_bytes()))
    pages = rag.read_report(scan)
    assert pages[0].scanned and pages[0].image is not None
    values, _, total = rag_eval.ocr_rows(pages, PANELS)
    assert values == total


def test_sideways_photo(report, tmp_path):
    image = pypdfium2.PdfDocument(report.read_bytes())[0].render(scale=1.8).to_pil().convert("RGB")
    photo = tmp_path / "photo.jpg"
    image.rotate(90, expand=True).save(photo, quality=80)
    pages = rag.read_report(photo)
    values, _, total = rag_eval.ocr_rows(pages, PANELS)
    assert values == total
    assert pages[0].image.height > pages[0].image.width  # shown upright, to compare with the text


def test_normal_pdf_does_not_use_ocr(report, monkeypatch):
    monkeypatch.setattr(ocr, "read_page", lambda image: pytest.fail("OCR used on a PDF with text"))
    pages = rag.read_report(report)
    assert not pages[0].scanned and "Haemoglobin 11.2" in pages[0].text


def test_blank_page_and_broken_file(tmp_path):
    from PIL import Image

    Image.new("RGB", (600, 800), "white").save(tmp_path / "blank.png")
    assert rag.read_report(tmp_path / "blank.png")[0].text == ""
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf")
    with pytest.raises(ValueError, match="damaged"):
        rag.read_report(tmp_path / "broken.pdf")


def test_password_protected_pdf_is_explained(tmp_path):
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_encryption(owner_password="lab", user_password="2045")
    pdf.add_page()
    pdf.output(tmp_path / "locked.pdf")
    with pytest.raises(ValueError, match="password protected"):
        rag.read_report(tmp_path / "locked.pdf")


def test_tidy_only_fixes_what_is_certain():
    assert ocr.tidy("13.0 ~ 17.0") == "13.0 - 17.0"
    assert ocr.tidy("ulU/mL") == "uIU/mL"
    assert ocr.tidy("40.75") == "40.75"  # could be a value: left for the doctor
    assert ocr.tidy("9,800") == "9,800"


def test_scan_in_another_script_is_reported(monkeypatch):
    rows = [ocr.Row("可：", 0.6), ocr.Row("H11.2 g/dL", 0.9)]  # what the English model makes of a Hindi page
    monkeypatch.setattr(ocr, "read_page", lambda image: (rows, image))
    assert rag._scanned_page(1, None).not_english
    monkeypatch.setattr(ocr, "read_page", lambda image: ([ocr.Row("Haemoglobin 11.2 g/dL", 0.99)], image))
    assert not rag._scanned_page(1, None).not_english
