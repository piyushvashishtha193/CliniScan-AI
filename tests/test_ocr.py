"""Real OCR (no fakes) on reports that are printed, scanned badly and photographed."""

import difflib
import io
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
    from PIL import Image

    image = pypdfium2.PdfDocument(report.read_bytes())[0].render(scale=1.8).to_pil().convert("RGB")
    photo = tmp_path / "photo.jpg"
    image.rotate(90, expand=True).save(photo, quality=80)
    pages = rag.read_report(photo)
    values, _, total = rag_eval.ocr_rows(pages, PANELS)
    assert values == total
    shown = Image.open(io.BytesIO(pages[0].image))
    assert shown.height > shown.width  # upright, to compare with the text


def test_normal_pdf_does_not_use_ocr(report, monkeypatch):
    monkeypatch.setattr(ocr, "read_page", lambda image: pytest.fail("OCR used on a PDF with text"))
    pages = rag.read_report(report)
    assert not pages[0].scanned and "Haemoglobin 11.2" in pages[0].text


def test_broken_file(tmp_path):
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf")
    with pytest.raises(rag.ReportError, match="damaged or isn't a real PDF. Save it again"):
        rag.read_report(tmp_path / "broken.pdf")
    (tmp_path / "broken.jpg").write_bytes(b"not a picture")
    with pytest.raises(rag.ReportError, match="picture can't be opened. Save it as JPG or PNG"):
        rag.read_report(tmp_path / "broken.jpg")


def test_password_protected_pdf_is_explained(tmp_path):
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_encryption(owner_password="lab", user_password="2045")
    pdf.add_page()
    pdf.output(tmp_path / "locked.pdf")
    with pytest.raises(ValueError, match="locked with a password. Save a copy without"):
        rag.read_report(tmp_path / "locked.pdf")


def test_an_empty_picture_and_a_huge_one_are_explained(tmp_path, monkeypatch):
    from PIL import Image

    Image.new("RGB", (900, 1200), "white").save(tmp_path / "blank.jpg")
    with pytest.raises(rag.ReportError, match="No text was found in this report. Take a clear photo"):
        rag.read_report(tmp_path / "blank.jpg")
    monkeypatch.setattr(ocr, "MAX_PIXELS", 1_000_000)
    with pytest.raises(rag.ReportError, match="picture can't be opened"):
        rag.read_report(tmp_path / "blank.jpg")


def test_a_large_photo_is_made_smaller_and_turned_the_right_way(tmp_path):
    from PIL import Image

    exif = Image.Exif()
    exif[0x0112] = 6  # taken with the phone held upright
    Image.new("RGB", (8000, 6000), "white").save(tmp_path / "photo.jpg", exif=exif)
    with Image.open(tmp_path / "photo.jpg") as photo:
        small = ocr.prepare(photo)
    assert small.size == (1950, 2600) and ocr.prepare(small).size == small.size


def test_two_scans_are_read_one_after_the_other(tmp_path, monkeypatch):
    """Two at once would need twice the memory. A digital PDF doesn't have to wait."""
    import threading
    import time

    from PIL import Image

    Image.new("RGB", (90, 90), "white").save(tmp_path / "photo.png")
    reading, most, waited, pages = [], [], [], []

    def slow(image):
        reading.append(1)
        most.append(len(reading))
        time.sleep(0.2)
        reading.pop()
        return [ocr.Row("Haemoglobin  11.2", 1.0)], image

    monkeypatch.setattr(ocr, "read_page", slow)

    def visitor():
        pages.extend(rag.read_report(tmp_path / "photo.png", on_wait=lambda: waited.append(1)))

    visitors = [threading.Thread(target=visitor) for _ in range(3)]
    for v in visitors:
        v.start()
    rag.read_report("samples/sample_lab_report.pdf", on_wait=lambda: pytest.fail("a digital report waited for a scan"))
    for v in visitors:
        v.join()
    assert max(most) == 1 and len(pages) == 3 and len(waited) == 2


def test_a_scan_that_fails_lets_the_next_one_in(tmp_path, monkeypatch):
    (tmp_path / "broken.png").write_bytes(b"x")
    for _ in range(2):
        with pytest.raises(rag.ReportError):
            rag.read_report(tmp_path / "broken.png", on_wait=lambda: pytest.fail("the first one still holds the turn"))


def test_the_poor_sample_scan_is_still_for_someone_else():
    from app.services import identity

    [page] = rag.read_report("samples/sample_lab_report_scan.pdf")
    assert identity.report_of_someone_else(page.text, "Ramesh Gupta") == "Ramesh Sharma"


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
    from PIL import Image

    page = Image.new("RGB", (60, 80))
    rows = [ocr.Row("可：", 0.6), ocr.Row("H11.2 g/dL", 0.9)]  # what is left of a page in, say, Tamil
    monkeypatch.setattr(ocr, "read_page", lambda image: (rows, image))
    assert rag._scanned_page(1, page).not_english
    monkeypatch.setattr(ocr, "read_page", lambda image: ([ocr.Row("Haemoglobin 11.2 g/dL", 0.99)], image))
    assert not rag._scanned_page(1, page).not_english


def test_giving_memory_back_is_harmless_everywhere():
    """On the Linux server freed memory stayed with the app: after a few photos the public demo was over 1000 MB."""
    from app.core import memory

    memory.use_one_pool()
    memory.give_back()
