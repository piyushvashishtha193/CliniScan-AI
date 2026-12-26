"""
Report Q&A evaluation: made-up lab reports, 30 questions with known answers.

Lab answers are exact values, so they are checked by rule (is "7.8" in the answer?) instead of by an LLM judge.
Two of the reports are turned into poor scans first, so OCR errors count against the result as they would in use.
"""

import io
from pathlib import Path

import numpy as np

HEAD = ("Test", "Result", "Unit", "Reference")
CBC = "Haemoglobin|{hb}|g/dL|13.0 - 17.0;Total WBC Count|{wbc}|/cumm|4000 - 11000;Neutrophils|{neu}|%|40 - 75;Lymphocytes|{lym}|%|20 - 45;" \
      "Eosinophils|{eos}|%|1 - 6;Platelet Count|{plt}|lakh/cumm|1.5 - 4.5;MCV|{mcv}|fL|80 - 100;ESR|{esr}|mm/hr|0 - 15"
SUGAR = "Fasting Blood Sugar|{fbs}|mg/dL|70 - 100;Post Prandial Sugar|{pp}|mg/dL|70 - 140;HbA1c|{a1c}|%|4.0 - 5.6"
LIPID = "Total Cholesterol|{tc}|mg/dL|0 - 200;Triglycerides|{tg}|mg/dL|0 - 150;HDL Cholesterol|{hdl}|mg/dL|40 - 60;LDL Cholesterol|{ldl}|mg/dL|0 - 100"
KIDNEY = "Serum Creatinine|{cr}|mg/dL|0.7 - 1.3;Blood Urea|{urea}|mg/dL|15 - 40;Uric Acid|{ua}|mg/dL|3.5 - 7.2;Sodium|{na}|mmol/L|135 - 145;Potassium|{k}|mmol/L|3.5 - 5.1"
LIVER = "SGOT (AST)|{ast}|U/L|0 - 40;SGPT (ALT)|{alt}|U/L|0 - 45;Total Bilirubin|{bil}|mg/dL|0.2 - 1.2;Albumin|{alb}|g/dL|3.5 - 5.2"
THYROID = "TSH|{tsh}|uIU/mL|0.40 - 4.00;Free T4|{ft4}|ng/dL|0.80 - 1.80"
VITAMIN = "Vitamin D (25-OH)|{vitd}|ng/mL|30 - 100;Vitamin B12|{b12}|pg/mL|211 - 911"

# (patient, file, collected on, scanned?, pages of (panel, values))
REPORTS = [
    ("ramesh", "aug.pdf", "10 Aug 2026", False, [
        (CBC, dict(hb="12.4", wbc="8100", neu="62", lym="30", eos="4", plt="2.4", mcv="82", esr="18")),
        (SUGAR, dict(fbs="168", pp="241", a1c="8.6")), (LIPID, dict(tc="232", tg="198", hdl="38", ldl="154"))]),
    ("ramesh", "nov.pdf", "12 Nov 2026", True, [
        (CBC, dict(hb="11.2", wbc="9800", neu="68", lym="24", eos="5", plt="2.1", mcv="79", esr="26")),
        (SUGAR, dict(fbs="142", pp="198", a1c="7.8")), (KIDNEY, dict(cr="1.6", urea="48", ua="7.9", na="138", k="4.6"))]),
    ("ramesh", "dec.pdf", "05 Dec 2026", False, [
        (LIVER, dict(ast="36", alt="62", bil="0.9", alb="4.1")), (THYROID, dict(tsh="2.13", ft4="1.21")),
        (VITAMIN, dict(vitd="14.6", b12="188"))]),
    ("sunita", "sunita.pdf", "20 Nov 2026", True, [
        (CBC, dict(hb="9.4", wbc="6200", neu="55", lym="36", eos="3", plt="3.2", mcv="71", esr="12")),
        (THYROID, dict(tsh="8.90", ft4="0.71"))]),
]

NOT_FOUND = "not found"
# (patient, question, what the answer must contain). NOT_FOUND: the reports don't have it, and the answer must say so.
QUESTIONS = [
    ("ramesh", "What is the TSH?", ["2.13"]), ("ramesh", "Vitamin D kitna hai?", ["14.6"]),
    ("ramesh", "Is vitamin B12 low?", ["188"]), ("ramesh", "What is the serum creatinine?", ["1.6"]),
    ("ramesh", "Uric acid level?", ["7.9"]), ("ramesh", "Potassium kitna aaya?", ["4.6"]),
    ("ramesh", "What is the SGPT?", ["62"]), ("ramesh", "Total bilirubin?", ["0.9"]),
    ("ramesh", "LDL cholesterol value and reference range?", ["154", "100"]), ("ramesh", "Triglycerides kitne hain?", ["198"]),
    ("ramesh", "What is the latest HbA1c?", ["7.8"]), ("ramesh", "What was the HbA1c in August?", ["8.6"]),
    ("ramesh", "How has HbA1c changed between the reports?", ["8.6", "7.8"]),
    ("ramesh", "Did haemoglobin go up or down since August?", ["12.4", "11.2"]),
    ("ramesh", "Latest fasting sugar?", ["142"]), ("ramesh", "ESR kitna hai latest report mein?", ["26"]),
    ("ramesh", "Free T4 value?", ["1.21"]), ("ramesh", "What is the albumin?", ["4.1"]),
    ("ramesh", "Blood urea?", ["48"]), ("ramesh", "Platelet count in the November report?", ["2.1"]),
    ("sunita", "What is the haemoglobin?", ["9.4"]), ("sunita", "TSH kitna hai?", ["8.9"]),
    ("sunita", "Is the thyroid normal? Give the free T4.", ["0.71"]), ("sunita", "MCV value?", ["71"]),
    ("sunita", "What is the platelet count?", ["3.2"]),
    ("ramesh", "What is the PSA level?", NOT_FOUND), ("ramesh", "Serum iron kitna hai?", NOT_FOUND),
    ("ramesh", "What is the blood group?", NOT_FOUND),
    # Only in the other patient's reports: must not leak across
    ("sunita", "What is the HbA1c?", NOT_FOUND), ("sunita", "What is the serum creatinine?", NOT_FOUND),
]
NAMES = {"ramesh": "Ramesh Sharma", "sunita": "Sunita Verma"}


def rows_of(panel, values):
    return [row.split("|") for row in panel.format(**values).split(";")]


def make_report(path, name, collected, panels, scanned):
    from fpdf import FPDF

    pdf = FPDF()
    for panel, values in panels:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 15)
        pdf.cell(0, 9, "CITY PATHOLOGY LAB, JAIPUR", align="C", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 6, f"Patient Name : {name}", new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 6, f"Collected : {collected}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)
        for row in (HEAD, *rows_of(panel, values)):
            for width, cell in zip((70, 30, 35, 45), row, strict=True):
                pdf.cell(width, 7, cell, border=1)
            pdf.ln()
    data = bytes(pdf.output())
    Path(path).write_bytes(poor_scan(data) if scanned else data)


def poor_scan(pdf_bytes, angle=1.6, noise=12, quality=45):
    """The same PDF as a clinic photocopier would give it: tilted, grey, noisy, no text layer."""
    import pypdfium2
    from PIL import Image, ImageFilter

    rng, pages = np.random.default_rng(7), []
    for page in pypdfium2.PdfDocument(pdf_bytes):
        image = page.render(scale=200 / 72).to_pil().convert("L").rotate(angle, fillcolor=245, resample=Image.BICUBIC)
        grey = np.asarray(image.filter(ImageFilter.GaussianBlur(0.8)), dtype=float) * 0.9 + 10
        image = Image.fromarray(np.clip(grey + rng.normal(0, noise, grey.shape), 0, 255).astype(np.uint8))
        jpeg = io.BytesIO()
        image.save(jpeg, "JPEG", quality=quality)
        pages.append(Image.open(jpeg).convert("RGB"))
    out = io.BytesIO()
    pages[0].save(out, "PDF", save_all=True, append_images=pages[1:], resolution=200)
    return out.getvalue()


def squash(text):
    return "".join(text.lower().split()).replace(",", "")


def ocr_rows(pages, panels):
    """(value next to the right test, whole row exact, total) for one scanned report."""
    values_right = exact = total = 0
    for page, (panel, values) in zip(pages, panels, strict=True):
        lines = [squash(line) for line in page.text.splitlines()]
        for row in rows_of(panel, values):
            total += 1
            values_right += any(line.startswith(squash(row[0] + row[1])) for line in lines)
            exact += squash("".join(row)) in lines
    return values_right, exact, total


def correct(expected, answer):
    if expected == NOT_FOUND:
        return "not found" in answer.lower()
    return all(value in answer for value in expected)


def run(embedder, provider, folder, analyzer=None):
    """Returns (one row per question, [ocr values right, rows exact, rows])."""
    from app.db import repository
    from app.db.database import init_db
    from app.services import rag

    folder = Path(folder)
    db, index = folder / "rag.db", folder / "indexes"
    init_db(db)
    patients = {key: repository.create_patient(name, db_path=db) for key, name in NAMES.items()}
    ocr = np.zeros(3, dtype=int)
    for key, filename, collected, scanned, panels in REPORTS:
        make_report(folder / filename, NAMES[key], collected, panels, scanned)
        pages = rag.read_report(folder / filename)
        if scanned:
            ocr += ocr_rows(pages, panels)
        rag.add_pages(patients[key], pages, filename, embedder, db_path=db, index_dir=index)

    rows = []
    for key, question, expected in QUESTIONS:
        hits = rag.retrieve(patients[key], question, embedder, db_path=db, index_dir=index)
        row = {"patient": key, "question": question, "expected": expected}
        if expected != NOT_FOUND:
            row["retrieved"] = all(any(value in h["text"] for h in hits) for value in expected)
        if provider:
            answer = rag.answer_question(patients[key], question, embedder, provider=provider, known_names=[NAMES[key]],
                                         analyzer=analyzer, db_path=db, index_dir=index)
            row["answer"] = answer.text
            row["correct"] = correct(expected, answer.text)
            if expected != NOT_FOUND:
                row["cited"] = all(any(value in s["text"] for s in answer.sources) for value in expected)
        rows.append(row)
    return rows, ocr.tolist()
