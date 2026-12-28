"""Printable PDFs: the consultation note and a prescription."""

import re

from fpdf import FPDF

from app.core.config import CLINIC_ADDRESS, CLINIC_NAME, DOCTOR_DEGREE, DOCTOR_NAME, DOCTOR_REG_NO
from app.services.romanize import romanize
from app.services.safety import allergy_list

# The built-in PDF fonts only cover Latin-1: Hindi is romanized and a few common characters are swapped.
_REPLACE = {"–": "-", "—": "-", "’": "'", "‘": "'", "“": '"', "”": '"', "•": "-", "…": "...", "µ": "u", "≥": ">=", "≤": "<=", "₹": "Rs "}


def _clean(text):
    text = "".join(_REPLACE.get(ch, ch) for ch in romanize(str(text or "")))
    return text.encode("latin-1", "replace").decode("latin-1")


GREEN = (14, 90, 76)


class _NotePDF(FPDF):
    draft = False
    remark = ""  # at the bottom of every page

    def header(self):
        if self.draft:  # big diagonal mark, so an unreviewed note can't pass for a final one
            with self.local_context(fill_opacity=0.12, text_color=(190, 60, 30)):
                self.set_font("Helvetica", "B", 90)
                with self.rotation(45, x=105, y=150):
                    self.text(38, 180, "DRAFT")

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120)
        self.cell(140, 5, _clean(self.remark))
        self.cell(0, 5, f"Page {self.page_no()}", align="R")


def note_pdf(note, patient, visit_date, reviewed, remark=""):
    """note: SOAPNote or its dict. Returns the PDF as bytes."""
    n = note if isinstance(note, dict) else note.model_dump()
    pdf = _NotePDF(format="A4")
    pdf.draft, pdf.remark = not reviewed, remark
    pdf.set_margins(18, 16, 18)
    pdf.set_auto_page_break(True, 18)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 8, _clean(CLINIC_NAME), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(90)
    pdf.cell(0, 6, "Consultation note", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)
    pdf.ln(2)

    details = ", ".join(str(x) for x in (patient.get("age"), patient.get("sex")) if x)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(110, 6, _clean(f"Patient: {patient['name']}" + (f" ({details})" if details else "")))
    pdf.cell(0, 6, _clean(f"Date: {visit_date}"), align="R", new_x="LMARGIN", new_y="NEXT")
    pdf.line(18, pdf.get_y() + 1, 192, pdf.get_y() + 1)
    pdf.ln(4)

    def heading(text):
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 6, text, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)

    def para(text):
        if text:
            pdf.multi_cell(0, 5, _clean(text), new_x="LMARGIN", new_y="NEXT")

    def items(label, values):
        if values:
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(0, 5, _clean(label), new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 10)
            for v in values:
                pdf.multi_cell(0, 5, _clean(f"  - {v}"), new_x="LMARGIN", new_y="NEXT")

    heading("Chief complaint")
    para(n["chief_complaint"])

    s, o, a, p = n["subjective"], n["objective"], n["assessment"], n["plan"]
    heading("Subjective")
    para(s["history_of_present_illness"])
    items("Symptoms", s["symptoms"])
    if s.get("duration"):
        para(f"Duration: {s['duration']}")
    items("Past history", s["past_history"])
    items("Current medications", s["current_medications"])
    items("Allergies", s["allergies"])

    heading("Objective")
    if not (o["vitals"] or o["examination_findings"]):
        para("Not recorded.")
    items("Vitals", o["vitals"])
    items("Examination", o["examination_findings"])

    heading("Assessment")
    if not (a["provisional_diagnosis"] or a["differential_diagnosis"]):
        para("Not recorded.")
    items("Provisional diagnosis", a["provisional_diagnosis"])
    items("Differential diagnosis", a["differential_diagnosis"])

    heading("Plan")
    if p["medications"]:
        pdf.set_font("Helvetica", "B", 9)
        widths = (52, 28, 32, 28, 34)
        with pdf.table(col_widths=widths, text_align="LEFT", line_height=5, first_row_as_headings=True) as table:
            table.row(["Medicine", "Dose", "Frequency", "Duration", "Instructions"])
            pdf.set_font("Helvetica", "", 9)
            for m in p["medications"]:
                table.row([_clean(m.get(k) or "-") for k in ("name", "dose", "frequency", "duration", "instructions")])
        pdf.set_font("Helvetica", "", 10)
        pdf.ln(1)
    items("Investigations", p["investigations"])
    items("Advice", p["advice"])
    if p.get("follow_up"):
        para(f"Follow-up: {p['follow_up']}")

    pdf.ln(10)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, "Doctor's signature: ______________________", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(110)
    status = "Reviewed by the doctor." if reviewed else "Draft, not yet reviewed by the doctor."
    pdf.multi_cell(0, 4, f"{status} Generated with CliniScan AI from a consultation recording.",
                   new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


def med_title(m):
    """Name and dose, without repeating a strength the name already has ("Dolo 650" + "650 mg")."""
    name, dose = m["name"], m.get("dose") or ""
    strength = re.match(r"\d+(?:\.\d+)?", dose)
    if strength and re.search(rf"(?<!\d){re.escape(strength.group())}(?!\d)", name):
        return name
    return f"{name} {dose}".strip()


def prescription_pdf(note, patient, visit_date, reviewed, remark=""):
    """A one-page prescription in the usual Indian OPD layout, from the note's plan."""
    n = note if isinstance(note, dict) else note.model_dump()
    pdf = _NotePDF(format="A4")
    pdf.draft, pdf.remark = not reviewed, remark
    pdf.set_margins(18, 16, 18)
    pdf.set_auto_page_break(True, 18)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(110, 7, _clean(DOCTOR_NAME))
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 7, _clean(CLINIC_NAME), align="R", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(80)
    pdf.cell(110, 5, _clean(DOCTOR_DEGREE))
    pdf.cell(0, 5, _clean(CLINIC_ADDRESS), align="R", new_x="LMARGIN", new_y="NEXT")
    if DOCTOR_REG_NO:
        pdf.cell(110, 5, _clean(f"Reg. no. {DOCTOR_REG_NO}"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)
    pdf.set_line_width(0.6)
    pdf.set_draw_color(*GREEN)
    pdf.line(18, pdf.get_y() + 2, 192, pdf.get_y() + 2)
    pdf.set_draw_color(0)
    pdf.set_line_width(0.2)
    pdf.ln(6)

    details = ", ".join(str(x) for x in (patient.get("age"), patient.get("sex")) if x)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(110, 6, _clean(f"Patient: {patient['name']}" + (f" ({details})" if details else "")))
    pdf.cell(0, 6, _clean(f"Date: {visit_date}"), align="R", new_x="LMARGIN", new_y="NEXT")
    allergies = allergy_list(patient.get("allergies") or "", n["subjective"]["allergies"])
    if allergies:
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(170, 40, 20)
        pdf.multi_cell(0, 6, _clean("Allergies: " + ", ".join(allergies)), new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(0)
    pdf.ln(2)

    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 5, _clean(f"C/o: {n['chief_complaint']}"), new_x="LMARGIN", new_y="NEXT")
    vitals = n["objective"]["vitals"]
    if vitals:
        pdf.multi_cell(0, 5, _clean("O/E: " + ", ".join(vitals)), new_x="LMARGIN", new_y="NEXT")
    diagnosis = n["assessment"]["provisional_diagnosis"]
    if diagnosis:
        pdf.set_font("Helvetica", "B", 10)
        pdf.multi_cell(0, 5, _clean("Dx: " + ", ".join(diagnosis)), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    pdf.set_font("Times", "B", 24)
    pdf.set_text_color(*GREEN)
    pdf.cell(0, 11, "Rx", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)
    pdf.set_font("Helvetica", "", 10)
    meds = n["plan"]["medications"]
    if not meds:
        pdf.cell(0, 6, "No medicines prescribed.", new_x="LMARGIN", new_y="NEXT")
    for i, m in enumerate(meds, 1):
        pdf.set_font("Helvetica", "B", 11)
        pdf.multi_cell(0, 6, _clean(f"{i}. {med_title(m)}"), new_x="LMARGIN", new_y="NEXT")
        how = ", ".join(x for x in (m.get("frequency"), m.get("duration"), m.get("instructions")) if x)
        if how:
            pdf.set_font("Helvetica", "", 10)
            pdf.set_x(24)
            pdf.multi_cell(0, 5, _clean(how), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)

    plan = n["plan"]
    pdf.ln(2)
    for label, values in (("Investigations", plan["investigations"]), ("Advice", plan["advice"])):
        if values:
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(0, 6, label, new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 10)
            for v in values:
                pdf.multi_cell(0, 5, _clean(f"  - {v}"), new_x="LMARGIN", new_y="NEXT")
    if plan.get("follow_up"):
        pdf.set_font("Helvetica", "B", 10)
        pdf.multi_cell(0, 6, _clean(f"Review: {plan['follow_up']}"), new_x="LMARGIN", new_y="NEXT")

    pdf.ln(14)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, "Signature: ______________________", align="R", new_x="LMARGIN", new_y="NEXT")
    if not reviewed:
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(170, 40, 20)
        pdf.cell(0, 6, "DRAFT - not yet reviewed by the doctor. Not valid as a prescription.", align="R",
                 new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
