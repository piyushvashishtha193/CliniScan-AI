import logging
import os
import tempfile
from dataclasses import replace

import streamlit as st

import shared
from app.api.models import models
from app.core.config import DEMO_MODE, MAX_REPORT_MB, MAX_REPORT_PAGES
from app.db import repository
from app.services import identity, rag, saved

SAMPLE_REPORTS = {"Digital report": "sample_lab_report.pdf", "Unclear scan": "sample_lab_report_scan.pdf",
                  "Hindi scan": "sample_lab_report_hindi_scan.pdf"}
EXAMPLES = ["HbA1c kitna hai?", "Is haemoglobin low?", "Vitamin D kitna hai?"]  # the last one is in none of the samples

settings = shared.settings()
patient = shared.open_patient("reports_patient_id")
if not patient:
    shared.choose_patient("reports", "Lab reports", "Choose the patient whose reports you want to add or ask about.")
    st.stop()

# A question belongs to one patient: with another one open, nothing of it may be left.
if st.session_state.get("asked_for") != patient["id"]:
    for old in ("report_question", "answers"):
        st.session_state.pop(old, None)
    st.session_state["asked_for"] = patient["id"]

shared.chosen_patient("reports", patient, "Add a lab report, then ask a question about it.")


@st.dialog("Delete report")
def delete_report(report):
    st.write(f"Delete **{shared.md(report['filename'])}**? This can't be undone.")
    col1, col2 = st.columns(2)
    if col1.button("Delete report", type="primary", width="stretch"):
        rag.remove_report(patient["id"], report["id"])
        st.rerun()
    if col2.button("Keep", width="stretch"):
        st.rerun()


def save_report(pages, filename, sample):
    """sample: an unchanged sample report. Its answers to the example questions were saved for when the AI is busy."""
    report_id, _ = rag.add_pages(patient["id"], pages, filename, models.embedder)
    if sample:
        st.session_state.setdefault("sample_reports", {})[report_id] = filename


def not_saved(error):
    if not isinstance(error, rag.ReportError):
        logging.getLogger("cliniscan.ui").error("Saving a report failed.", exc_info=error)
    st.error(str(error) if isinstance(error, rag.ReportError) else "This report couldn't be saved. Please try again.", icon=":material/error:")


def other_name_warning(name):
    st.warning(f"**Is this the right patient?** The report is for **{shared.md(name)}**, but you are in the record of "
               f"**{shared.md(patient['name'])}**.", icon=":material/person_alert:")


@st.dialog("Before this report is saved")
def check_name(filename, pages, name, sample):
    other_name_warning(name)
    col1, col2 = st.columns(2)
    if col1.button("Don't save", type="primary", width="stretch"):
        st.rerun()
    if col2.button("Save it here anyway", width="stretch"):
        try:
            with st.spinner("Saving the report"):
                save_report(pages, filename, sample)
        except Exception as e:
            not_saved(e)
            return
        st.rerun()


@st.dialog("Check what was read", width="large")
def check_scan(filename, pages, name, sample):
    """A misread digit in a lab value matters, so the doctor compares scans with their text before saving."""
    if name:
        other_name_warning(name)
    st.write("This is a scan or photo, so the text was read from the picture. Compare the values and correct any mistakes.")
    texts = []
    for page in pages:
        if len(pages) > 1:
            shared.sheet_title(f"Page {page.number}")
        if not page.scanned:
            texts.append(page.text)
            st.caption("Normal PDF text, nothing to check.")
            continue
        col1, col2 = st.columns(2)
        with col1:
            shared.picture(page.image, f"Page {page.number} of the report")
        if page.not_english:
            col2.error("Parts of this page are in a script that can't be read from a scan (only English and Hindi can), so test names "
                       "may be missing. Type them in, or don't save this report.", icon=":material/translate:")
        if page.check:
            col2.warning("Look closely at:  \n" + "  \n".join(shared.md(row) for row in page.check), icon=":material/search:")
        texts.append(col2.text_area("Text that will be saved", page.text, height=460, key=f"scan-{filename}-{page.number}"))
    with st.container(key="scan-bar", horizontal=True):  # stays in view next to a long page
        save = st.button("Save report", type="primary", width="stretch")
        leave = st.button("Don't save", width="stretch")
    if save:
        try:
            with st.spinner("Saving the report"):
                checked = [replace(p, text=t) for p, t in zip(pages, texts, strict=True)]
                save_report(checked, filename, sample and texts == [p.text for p in pages])
        except Exception as e:
            not_saved(e)
            return
        st.rerun()
    if leave:
        st.rerun()


def name_on(pages):
    """The name printed on a report if it isn't this patient's, else None."""
    return identity.report_of_someone_else("\n".join(p.text for p in pages), patient["name"])


def add_report(path, filename, sample=False):
    """The same for an upload and for a sample: read, check the name, check a scan, save."""
    waiting = st.empty()
    try:
        with st.spinner("Reading the report. Scans take a few seconds per page."):
            pages = rag.read_report(path, on_wait=lambda: waiting.info(
                "Another scan is being read right now. Yours starts as soon as it is finished.", icon=":material/hourglass_top:"))
            waiting.empty()
            name = name_on(pages)
            if not name and not any(p.scanned for p in pages):
                save_report(pages, filename, sample)
                st.toast(f"Added {filename}", icon=":material/description:")
                st.rerun()
    except rag.ReportError as e:
        waiting.error(str(e), icon=":material/error:")
        return
    except Exception:
        logging.getLogger("cliniscan.ui").exception("Reading a report failed.")
        waiting.error("This report couldn't be read. Try again, or add a clear photo of it.", icon=":material/error:")
        return
    if any(p.scanned for p in pages):
        check_scan(filename, pages, name, sample)
    else:
        check_name(filename, pages, name, sample)


def add_upload(upload):
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(upload.name)[1].lower()) as f:
        f.write(upload.getvalue())
    try:
        add_report(f.name, upload.name)
    finally:
        os.remove(f.name)


def ask_example(question):
    st.session_state["report_question"] = question
    answers = st.session_state.get("answers", {})
    for key in [k for k, (_, earlier) in answers.items() if earlier]:  # a click asks the AI again if it was busy before
        del answers[key]


left, right = st.columns(2, gap="medium")

with left, shared.card("reports"):
    pages = f" and {MAX_REPORT_PAGES} pages" if MAX_REPORT_PAGES else ""
    shared.sheet_title("Add your own report", f"PDF, scan or photo, up to {MAX_REPORT_MB} MB{pages}.")
    if DEMO_MODE:
        shared.write_html('<div class="upload-care">Don\'t upload anyone else\'s report. If it is your own, cover your name first.</div>')
    with st.form("upload_report", clear_on_submit=True, border=False):
        upload = st.file_uploader("Lab report", type=["pdf", "jpg", "jpeg", "png", "webp"], label_visibility="collapsed",
                                  max_upload_size=MAX_REPORT_MB)
        # Streamlit refuses such a file in the browser and says why only in a hover tip, so styles.css shows this line then.
        shared.write_html(f'<div class="upload-refused" role="alert">This file is larger than {MAX_REPORT_MB} MB, or not a PDF, JPG, PNG or WebP. '
                          'For a large photo, add a screenshot of it. For a large PDF, save only the pages you need.</div>')
        submitted = st.form_submit_button("Add report", width="stretch")
    if submitted and upload is None:
        st.warning(f"Choose a PDF, scan or photo of up to {MAX_REPORT_MB} MB first.")
    elif submitted:
        add_upload(upload)
    reports = repository.list_reports(patient["id"])
    if DEMO_MODE:
        st.markdown("**No report with you?** Try one of these:")
        with st.container(key="samples", horizontal=True):
            for label, filename in SAMPLE_REPORTS.items():
                if st.button(label, icon=":material/description:", type="tertiary", disabled=filename in {r["filename"] for r in reports}):
                    add_report(shared.SAMPLES / filename, filename, sample=True)
    if reports:
        shared.sheet_title("Reports in this record")
    with st.container(key="regbox-reports"):
        for r in reports:
            with st.container(key=f"reg-r{r['id']}"):
                a, b = st.columns([6, 0.8], vertical_alignment="center")
                a.markdown(shared.report_row(r), unsafe_allow_html=True)
                if b.button("", key=f"dr-{r['id']}", icon=":material/delete:", type="tertiary", help="Delete this report"):
                    delete_report(r)

with right, shared.card("ask"):
    shared.sheet_title("Ask about the reports", "Answers come only from this patient's reports." if reports else
                       "Start with a sample report, or add your own." if DEMO_MODE else "Add a report first, then ask questions about it.")
    if not reports:
        if DEMO_MODE and st.button("Use the sample report", type="primary", icon=":material/description:"):
            filename = SAMPLE_REPORTS["Digital report"]
            add_report(shared.SAMPLES / filename, filename, sample=True)
        st.stop()
    question = st.text_input("Question", placeholder="e.g. Sugar control kaisa hai?", label_visibility="collapsed", key="report_question")
    if DEMO_MODE:
        st.caption("Or try one of these questions:")
        with st.container(key="examples", horizontal=True):
            for example in EXAMPLES:
                st.button(example, on_click=ask_example, args=(example,))
    answer = None
    if question.strip():
        # Answers are kept per question and report set, so other clicks on the page don't ask the AI again.
        cache = st.session_state.setdefault("answers", {})
        key = (patient["id"], question.strip().lower(), tuple(r["id"] for r in reports), settings["provider"])
        if key not in cache:
            with st.spinner("Reading the reports"):
                try:
                    sample = st.session_state.get("sample_reports", {}).get(reports[0]["id"]) if len(reports) == 1 else None
                    cache[key] = saved.or_saved(
                        lambda: rag.answer_question(patient["id"], question, models.embedder, provider=settings["provider"],
                                                    known_names=[patient["name"]], analyzer=models.analyzer),
                        lambda: saved.answer(sample, question))
                except Exception as e:
                    shared.ai_failed(e)
        answer, earlier = cache.get(key, (None, False))
    if answer:
        if earlier:
            shared.saved_line("report")
        st.markdown(shared.md(answer.text))
        for src in answer.sources:
            with st.expander(f"{src['filename']}, page {src['page']}" + (", read from a scan" if src["scanned"] else ""), icon=":material/description:"):
                st.text(src["text"])
        shared.sent_to_ai(answer.sent, answer.masked, settings["provider"] == "ollama", "the question and these lines")
