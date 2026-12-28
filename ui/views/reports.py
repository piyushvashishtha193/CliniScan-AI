import os
import tempfile
from dataclasses import replace

import streamlit as st

import shared
from app.api.models import models
from app.core.config import DEMO_MODE, MAX_REPORT_MB
from app.db import repository
from app.services import identity, rag

SAMPLE_REPORTS = {"Digital report": "sample_lab_report.pdf", "Poor scan": "sample_lab_report_scan.pdf",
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

shared.chosen_patient("reports", patient)


@st.dialog("Delete report")
def delete_report(report):
    st.write(f"Delete **{shared.md(report['filename'])}**? This can't be undone.")
    col1, col2 = st.columns(2)
    if col1.button("Delete report", type="primary", width="stretch"):
        rag.remove_report(patient["id"], report["id"])
        st.rerun()
    if col2.button("Keep", width="stretch"):
        st.rerun()


def other_name_warning(name):
    st.warning(f"**Is this the right patient?** The report is for **{shared.md(name)}**, but you are in the record of "
               f"**{shared.md(patient['name'])}**.", icon=":material/person_alert:")


@st.dialog("Before this report is saved")
def check_name(filename, pages, name):
    other_name_warning(name)
    col1, col2 = st.columns(2)
    if col1.button("Don't save", type="primary", width="stretch"):
        st.rerun()
    if col2.button("Save it here anyway", width="stretch"):
        try:
            with st.spinner("Saving the report"):
                rag.add_pages(patient["id"], pages, filename, models.embedder)
        except Exception as e:
            st.error(f"Couldn't save this report: {e}")
            return
        st.rerun()


@st.dialog("Check what was read", width="large")
def check_scan(filename, pages, name):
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
    col1, col2 = st.columns(2)
    if col1.button("Save report", type="primary", width="stretch"):
        try:
            with st.spinner("Saving the report"):
                checked = [replace(p, text=t) for p, t in zip(pages, texts, strict=True)]
                rag.add_pages(patient["id"], checked, filename, models.embedder)
        except Exception as e:
            st.error(f"Couldn't save this report: {e}")
            return
        st.rerun()
    if col2.button("Don't save", width="stretch"):
        st.rerun()


def name_on(pages):
    """The name printed on a report if it isn't this patient's, else None."""
    return identity.report_of_someone_else("\n".join(p.text for p in pages), patient["name"])


def add_report(path, filename):
    """The same for an upload and for a sample: read, check the name, check a scan, save."""
    try:
        with st.spinner("Reading the report. Scans take a few seconds per page."):
            pages = rag.read_report(path)
            if not any(p.text.strip() for p in pages):
                raise ValueError("no text was found in it")
            name = name_on(pages)
            if not name and not any(p.scanned for p in pages):
                rag.add_pages(patient["id"], pages, filename, models.embedder)
                st.toast(f"Added {filename}", icon=":material/description:")
                st.rerun()
    except Exception as e:
        st.error(f"Couldn't read this report: {e}")
        return
    if any(p.scanned for p in pages):
        check_scan(filename, pages, name)
    else:
        check_name(filename, pages, name)


def add_upload(upload):
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(upload.name)[1].lower()) as f:
        f.write(upload.getvalue())
    try:
        add_report(f.name, upload.name)
    finally:
        os.remove(f.name)


def ask_example(question):
    st.session_state["report_question"] = question


left, right = st.columns(2, gap="medium")

with left, shared.card("reports"):
    shared.sheet_title("Reports", "Add a PDF, a scan or a clear photo.")
    with st.form("upload_report", clear_on_submit=True, border=False):
        upload = st.file_uploader("Lab report", type=["pdf", "jpg", "jpeg", "png", "webp"], label_visibility="collapsed",
                                  max_upload_size=MAX_REPORT_MB)
        submitted = st.form_submit_button("Add report", width="stretch")
    if submitted and upload is None:
        st.warning("Choose a file first.")
    elif submitted:
        add_upload(upload)
    reports = repository.list_reports(patient["id"])
    if DEMO_MODE:  # visitors have no lab report at hand, and shouldn't upload a real one
        st.caption("Or try a made-up report:")
        with st.container(key="samples", horizontal=True):
            for label, filename in SAMPLE_REPORTS.items():
                if st.button(label, icon=":material/description:", type="tertiary", disabled=filename in {r["filename"] for r in reports}):
                    add_report(shared.SAMPLES / filename, filename)
    with st.container(key="regbox-reports"):
        for r in reports:
            with st.container(key=f"reg-r{r['id']}"):
                a, b = st.columns([6, 0.8], vertical_alignment="center")
                a.markdown(shared.report_row(r), unsafe_allow_html=True)
                if b.button("", key=f"dr-{r['id']}", icon=":material/delete:", type="tertiary", help="Delete this report"):
                    delete_report(r)

with right, shared.card("ask"):
    shared.sheet_title("Ask the reports", "Answers come only from this patient's reports." if reports else
                       "Add a report first, then ask questions about it.")
    if not reports:
        st.stop()
    question = st.text_input("Question", placeholder="e.g. Sugar control kaisa hai?", label_visibility="collapsed", key="report_question")
    if DEMO_MODE:
        st.caption("Or try one of these questions:")
        with st.container(key="examples", horizontal=True):
            for example in EXAMPLES:
                st.button(example, type="tertiary", on_click=ask_example, args=(example,))
    answer = None
    if question.strip():
        # Answers are kept per question and report set, so other clicks on the page don't ask the AI again.
        cache = st.session_state.setdefault("answers", {})
        key = (patient["id"], question.strip().lower(), tuple(r["id"] for r in reports), settings["provider"])
        if key not in cache:
            with st.spinner("Reading the reports"):
                try:
                    cache[key] = rag.answer_question(
                        patient["id"], question, models.embedder, provider=settings["provider"],
                        known_names=[patient["name"]], analyzer=models.analyzer,
                    )
                except Exception as e:
                    st.error(f"Couldn't answer: {e}")
        answer = cache.get(key)
    if answer:
        st.markdown(shared.md(answer.text))
        for src in answer.sources:
            with st.expander(f"{src['filename']}, page {src['page']}" + (", read from a scan" if src["scanned"] else ""), icon=":material/description:"):
                st.text(src["text"])
        shared.sent_to_ai(answer.sent, answer.masked, settings["provider"] == "ollama", "the question and these lines")
