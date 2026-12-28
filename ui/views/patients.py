import html
import os
import tempfile
from dataclasses import replace

import streamlit as st

import shared
from app.api.models import models
from app.core.config import DEMO_MODE, MAX_REPORT_MB
from app.db import repository
from app.services import identity, rag

settings = shared.settings()
patient = shared.open_patient("profile_id")

# ---------- List ----------
if not patient:
    col1, col2 = st.columns([4, 1.2], vertical_alignment="center")
    with col1:
        shared.header("Patients")
    if col2.button("New patient", type="primary", icon=":material/person_add:", width="stretch"):
        shared.add_patient()
    search = st.text_input("Search", placeholder="Search by name or phone", label_visibility="collapsed",
                           icon=":material/search:")
    patients = repository.list_patients(search)
    with shared.card("list"):
        if not patients:
            shared.sheet_title(f"Nobody matches “{search}”" if search else "No patients yet",
                               "Check the spelling, or add them as a new patient." if search else "Add the first one to start.")
        with st.container(key="regbox-patients"):
            for p in patients[:40]:
                with st.container(key=f"reg-p{p['id']}"):
                    a, b, c, d = st.columns([8, 1.15, 0.45, 0.45], vertical_alignment="center")
                    a.markdown(shared.patient_row(p), unsafe_allow_html=True)
                    b.button("Open", key=f"o-{p['id']}", width="stretch", on_click=shared.go, args=("patients", p["id"]))
                    if c.button("", key=f"e-{p['id']}", icon=":material/edit:", type="tertiary", help=f"Edit {p['name']}"):
                        shared.edit_patient(p)
                    if d.button("", key=f"x-{p['id']}", icon=":material/delete:", type="tertiary", help=f"Delete {p['name']}"):
                        shared.delete_patient(p)
        if len(patients) > 40:
            st.caption(f"Showing 40 of {len(patients)}. Search to find the others.")
    st.stop()

# ---------- Profile ----------
st.button("All patients", icon=":material/arrow_back:", type="tertiary", on_click=shared.close, args=("patients",))
col1, col2, col3, col4 = st.columns([5, 1.9, 0.9, 1], vertical_alignment="center")
with col1:
    shared.header(patient["name"], shared.patient_meta(patient), f'<div class="head-tags">{shared.tags(patient)}</div>')
col2.button("New consultation", type="primary", icon=":material/mic:", width="stretch", on_click=shared.go,
            args=("consultation", patient["id"]))
if col3.button("Edit", width="stretch"):
    shared.edit_patient(patient)
if col4.button("Delete", width="stretch"):
    shared.delete_patient(patient)

left, right = st.columns([7, 5], gap="medium")

with left, shared.card("visits"):
    visits = repository.list_consultations(patient["id"])
    shared.sheet_title("Visits", "" if visits else "None yet. Start a consultation to record the first one.")
    with st.container(key="regbox-visits"):
        for c in visits:
            more = ""
            if c["soap"]:
                dx = ", ".join(c["soap"]["assessment"]["provisional_diagnosis"])
                meds = ", ".join(m["name"] for m in c["soap"]["plan"]["medications"])
                more = "".join(f"<div>{label}: {html.escape(v)}</div>" for label, v in (("Diagnosis", dx), ("Medicines", meds)) if v)
            with st.container(key=f"reg-v{c['id']}"):
                a, b = st.columns([5, 1.2], vertical_alignment="center")
                a.markdown(
                    f'<div class="visit-line"><div class="when num">{shared.day(c["created_at"])}</div><div>'
                    f'<b>{html.escape(shared.complaint(c))}</b> &nbsp;{shared.status_tag(c)}<div class="more">{more}</div></div></div>',
                    unsafe_allow_html=True)
                b.button("Open" if c["reviewed"] else "Review", key=f"v-{c['id']}", width="stretch", on_click=shared.go,
                         args=("review", c["id"]))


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


def add_report(upload):
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(upload.name)[1].lower()) as f:
        f.write(upload.getvalue())
        path = f.name
    try:
        with st.spinner("Reading the report. Scans take a few seconds per page."):
            pages = rag.read_report(path)
            if not any(p.text.strip() for p in pages):
                raise ValueError("no text was found in it")
            name = name_on(pages)
            if not name and not any(p.scanned for p in pages):
                rag.add_pages(patient["id"], pages, upload.name, models.embedder)
                st.toast(f"Added {upload.name}", icon=":material/description:")
                return
    except Exception as e:
        st.error(f"Couldn't read this report: {e}")
        return
    finally:
        os.remove(path)
    if any(p.scanned for p in pages):
        check_scan(upload.name, pages, name)
    else:
        check_name(upload.name, pages, name)


def add_sample_report():
    """Public demo: visitors have no lab report at hand, and shouldn't upload a real one."""
    try:
        with st.spinner("Reading the report"):
            pages = rag.read_report(shared.SAMPLE_REPORT)
            name = name_on(pages)
            if not name:
                rag.add_pages(patient["id"], pages, shared.SAMPLE_REPORT.name, models.embedder)
    except Exception as e:
        st.error(f"Couldn't read this report: {e}")
        return
    if name:  # it is printed for Ramesh Sharma, so it gets the same warning as an uploaded report
        check_name(shared.SAMPLE_REPORT.name, pages, name)
    else:
        st.rerun()


with right:
    with shared.card("reports"):
        shared.sheet_title("Lab reports", "Add a PDF, a scan or a clear photo, then ask questions about it.")
        with st.form("upload_report", clear_on_submit=True, border=False):
            upload = st.file_uploader("Lab report", type=["pdf", "jpg", "jpeg", "png", "webp"], label_visibility="collapsed",
                                      max_upload_size=MAX_REPORT_MB)
            submitted = st.form_submit_button("Add report", width="stretch")
        if submitted and upload is None:
            st.warning("Choose a file first.")
        elif submitted:
            add_report(upload)
        reports = repository.list_reports(patient["id"])
        if DEMO_MODE and not reports and shared.SAMPLE_REPORT.exists():
            if st.button("Use a sample report", icon=":material/description:", type="tertiary"):
                add_sample_report()
        with st.container(key="regbox-reports"):
            for r in reports:
                pages = f"{r['pages']} page{'s' if r['pages'] != 1 else ''}" + (", read from a scan" if r["scanned"] else "")
                with st.container(key=f"reg-r{r['id']}"):
                    a, b = st.columns([6, 0.8], vertical_alignment="center")
                    a.markdown(f'<div class="reg" style="min-height:40px"><div class="who">{html.escape(r["filename"])}'
                               f'<small>{pages}, added {shared.day(r["uploaded_at"]).replace("Today", "today")}</small></div></div>',
                               unsafe_allow_html=True)
                    if b.button("", key=f"dr-{r['id']}", icon=":material/delete:", type="tertiary", help="Delete this report"):
                        delete_report(r)

    if reports:
        with shared.card("ask"):
            shared.sheet_title("Ask the reports", "Answers come only from this patient's reports.")
            question = st.text_input("Question", placeholder="e.g. Sugar control kaisa hai?", label_visibility="collapsed")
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
