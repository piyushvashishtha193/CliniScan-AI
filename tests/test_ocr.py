"""Real OCR (no fakes) on reports that are printed, scanned badly and photographed."""

import difflib
from types import SimpleNamespace

import numpy as np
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


HINDI_ROWS = [("हीमोग्लोबिन", "11.2 g/dL"), ("प्लेटलेट काउंट", "2.1 lakh/cumm"), ("खाली पेट शुगर", "142 mg/dL"), ("एचबीए1सी", "7.8 %"), ("ईएसआर", "26 mm/hr")]


def test_hindi_scan_keeps_every_value_next_to_its_test():
    [page] = rag.read_report("samples/sample_lab_report_hindi_scan.pdf")
    assert page.scanned and not page.not_english
    lines = [rag_eval.squash(line) for line in page.text.splitlines()]
    for name, value in HINDI_ROWS:  # Hindi letters, as in the picture, so the doctor can compare them
        line = next(x for x in lines if rag_eval.squash(value) in x)
        assert difflib.SequenceMatcher(None, line.split(rag_eval.squash(value))[0], rag_eval.squash(name)).ratio() > 0.8, line
    stored = rag._one_script(page.text)
    assert "HbA1c  7.8" in stored and "sunita varma" in stored and "ESR  26" in stored


def test_english_scan_is_read_without_the_hindi_model(report, tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "_hindi_engine", lambda: pytest.fail("the Hindi model was used on an English page"))
    scan = tmp_path / "scan.pdf"
    scan.write_bytes(rag_eval.poor_scan(report.read_bytes(), angle=-2.5, noise=20, quality=30))
    assert "Haemoglobin" in rag.read_report(scan)[0].text


def test_a_number_the_two_models_read_differently_is_marked(monkeypatch):
    box = np.array([[0, 0], [300, 0], [300, 30], [0, 30]], dtype=float)
    pixels = np.zeros((40, 320, 3), dtype=np.uint8)

    def read(hindi, score=0.95):
        engine = SimpleNamespace(recognize_txt=lambda crops: SimpleNamespace(txts=[hindi] * len(crops), scores=[score] * len(crops)))
        monkeypatch.setattr(ocr, "_hindi_engine", lambda: engine)
        [(_, text, sure)] = ocr._read_hindi(pixels, [(box, "可 500 mg", 0.8)])
        return text, sure

    assert read("गोली ५०० mg") == ("गोली 500 mg", 0.95)
    assert read("गोली 600 mg")[1] < ocr.CHECK_BELOW
    assert read("500 mg") == ("可 500 mg", 0.8)  # no Hindi letters: the English reading stays


def test_scan_in_another_script_is_reported(monkeypatch):
    rows = [ocr.Row("可：", 0.6), ocr.Row("H11.2 g/dL", 0.9)]  # what is left of a page in, say, Tamil
    monkeypatch.setattr(ocr, "read_page", lambda image: (rows, image))
    assert rag._scanned_page(1, None).not_english
    monkeypatch.setattr(ocr, "read_page", lambda image: ([ocr.Row("Haemoglobin 11.2 g/dL", 0.99)], image))
    assert not rag._scanned_page(1, None).not_english
