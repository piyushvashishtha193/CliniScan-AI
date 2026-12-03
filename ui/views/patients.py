import html
import os
import tempfile

import streamlit as st

import shared
from app.db import repository
from app.services import rag

settings = shared.settings()


# ---------- Dialogs ----------
def _patient_form(existing=None):
    existing = existing or {}
    name = st.text_input("Name", existing.get("name", ""))
    col1, col2 = st.columns(2)
    age = col1.number_input("Age", min_value=0, max_value=120, value=existing.get("age"))
    sexes = ["", "F", "M", "Other"]
    sex = col2.selectbox("Sex", sexes, index=sexes.index(existing.get("sex") or ""))
    phone = st.text_input("Phone (optional)", existing.get("phone") or "")
    conditions = st.text_input("Long-term conditions (comma-separated)", existing.get("conditions") or "",
                               placeholder="e.g. Type 2 diabetes, Hypertension")
    allergies = st.text_input("Allergies (comma-separated)", existing.get("allergies") or "",
                              placeholder="e.g. Sulfa drugs")
    return {"name": name.strip(), "age": int(age) if age is not None else None, "sex": sex or None,
            "phone": phone.strip() or None, "conditions": conditions.strip() or None,
            "allergies": allergies.strip() or None}


@st.dialog("New patient")
def add_patient():
    data = _patient_form()
    if st.button("Add patient", type="primary"):
        if not data["name"]:
            st.error("Enter the patient's name.")
            return
        st.session_state["patient_id"] = repository.create_patient(**data)
        st.rerun()


@st.dialog("Edit patient")
def edit_patient(p):
    data = _patient_form(p)
    if st.button("Save changes", type="primary"):
        if not data["name"]:
            st.error("Name can't be empty.")
            return
        repository.update_patient(p["id"], **data)
        st.rerun()


@st.dialog("Delete patient")
def delete_patient(p):
    st.write(f"Delete **{p['name']}** with all their visits and reports? This can't be undone.")
    col1, col2 = st.columns(2)
    if col1.button("Delete", type="primary"):
        repository.delete_patient(p["id"])
        if st.session_state.get("patient_id") == p["id"]:
            st.session_state.pop("patient_id")
        st.rerun()
    if col2.button("Cancel"):
        st.rerun()


if st.session_state.pop("open_add_patient", False):
    add_patient()

patient = shared.current_patient()

# ---------- List ----------
if not patient:
    col1, col2 = st.columns([4, 1], vertical_alignment="bottom")
    with col1:
        shared.header("Patients", "All patients")
    if col2.button("New patient", type="primary", icon=":material/person_add:", width="stretch"):
        add_patient()
    search = st.text_input("Search", placeholder="Search by name", label_visibility="collapsed",
                           icon=":material/search:")
    patients = repository.list_patients(search)
    with shared.card("list"):
        if not patients:
            st.caption("No patients found." if search else "No patients yet. Add the first one.")
        for p in patients[:40]:
            visits = f"{p['consultations']} visit{'s' if p['consultations'] != 1 else ''}"
            last = f" · last {shared.time_ago(p['last_visit'])}" if p["last_visit"] else ""
            a, b, c, d = st.columns([8, 1.2, 0.5, 0.5], vertical_alignment="center")
            a.markdown(f'<div class="row"><span class="avatar">{shared.initials(p["name"])}</span><div class="grow">'
                       f'<div class="name">{html.escape(p["name"])} <span class="meta">· {html.escape(shared.patient_meta(p) or "—")}'
                       f' · {visits}{last}</span></div><div>{shared.tags(p)}</div></div></div>', unsafe_allow_html=True)
            if b.button("Open", key=f"o-{p['id']}", type="primary", width="stretch"):
                st.session_state["patient_id"] = p["id"]
                st.rerun()
            if c.button("", key=f"e-{p['id']}", icon=":material/edit:", type="tertiary", help="Edit"):
                edit_patient(p)
            if d.button("", key=f"d-{p['id']}", icon=":material/delete:", type="tertiary", help="Delete"):
                delete_patient(p)
        if len(patients) > 40:
            st.caption(f"Showing 40 of {len(patients)}. Search to narrow down.")
    st.stop()

# ---------- Profile ----------
if st.button("All patients", icon=":material/arrow_back:", type="tertiary"):
    st.session_state.pop("patient_id")
    st.rerun()

with shared.card("profile"):
    col1, col2, col3, col4 = st.columns([5, 1.6, 1, 1], vertical_alignment="center")
    with col1:
        shared.patient_banner(patient)
    if col2.button("Start consultation", type="primary", icon=":material/mic:", width="stretch"):
        st.switch_page(shared.PAGES["consultation"])
    if col3.button("Edit", width="stretch"):
        edit_patient(patient)
    if col4.button("Delete", width="stretch"):
        delete_patient(patient)

left, right = st.columns([3, 2], gap="medium")

with left, shared.card("visits"):
    consultations = repository.list_consultations(patient["id"])
    st.markdown(f'<p class="card-title">Visits <span class="muted" style="font-weight:400">· {len(consultations)}</span></p>',
                unsafe_allow_html=True)
    if not consultations:
        st.caption("No visits yet.")
    for c in consultations:
        soap = c["soap"]
        title = soap["chief_complaint"] if soap else "Note not written"
        summary = ""
        if soap:
            dx = ", ".join(soap["assessment"]["provisional_diagnosis"])
            meds = ", ".join(m["name"] for m in soap["plan"]["medications"])
            summary = " · ".join(x for x in (dx, meds and f"Rx: {meds}") if x)
        status = '<span class="chip ok">Reviewed</span>' if c["reviewed"] else '<span class="chip warn">Draft</span>'
        a, b = st.columns([5, 1.2], vertical_alignment="center")
        a.markdown(
            f'<div class="row" style="align-items:flex-start;padding:8px 0;border-top:1px solid #EEF2F1">'
            f'<div style="width:52px;text-align:center;flex-shrink:0"><div style="font-size:20px;font-weight:700;line-height:1">'
            f'{c["created_at"][8:10]}</div><div class="muted" style="font-size:12px">{shared.month_year(c["created_at"])}</div></div>'
            f'<div class="grow"><div class="name">{html.escape(title)} {status}</div>'
            f'<div class="muted" style="margin-top:3px">{html.escape(summary)}</div></div></div>',
            unsafe_allow_html=True,
        )
        if b.button("Open", key=f"v-{c['id']}", width="stretch"):
            st.session_state["review_id"] = c["id"]
            st.switch_page(shared.PAGES["review"])

with right:
    with shared.card("reports"):
        st.markdown('<p class="card-title">Lab reports</p>', unsafe_allow_html=True)
        with st.form("upload_report", clear_on_submit=True, border=False):
            pdf = st.file_uploader("Upload a lab report (PDF)", type=["pdf"], label_visibility="collapsed")
            if st.form_submit_button("Add report", width="stretch") and pdf is not None:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
                    f.write(pdf.getvalue())
                    path = f.name
                try:
                    with st.spinner("Reading the report..."):
                        rag.ingest_report(patient["id"], path, pdf.name, shared.embedder())
                    st.toast(f"Added {pdf.name}", icon=":material/description:")
                except Exception as e:
                    st.error(f"Couldn't read this PDF: {e}")
                finally:
                    os.remove(path)
        reports = repository.list_reports(patient["id"])
        if not reports:
            st.caption("No reports yet.")
        for r in reports:
            a, b = st.columns([5, 1], vertical_alignment="center")
            a.markdown(f'<div style="font-size:14px;font-weight:600">{html.escape(r["filename"])}</div>'
                       f'<div class="muted" style="font-size:12px">{r["pages"]} page(s) · added {shared.time_ago(r["uploaded_at"])}</div>',
                       unsafe_allow_html=True)
            with b.popover("", icon=":material/delete:"):
                if st.button("Delete report", key=f"dr-{r['id']}", type="primary"):
                    rag.remove_report(patient["id"], r["id"])
                    st.rerun()

    if reports:
        with shared.card("ask"):
            st.markdown('<p class="card-title">Ask the reports</p>', unsafe_allow_html=True)
            question = st.text_input("Question", placeholder="e.g. Sugar control kaisa hai?", label_visibility="collapsed")
            if question:
                with st.spinner("Looking through the reports..."):
                    try:
                        answer = rag.answer_question(patient["id"], question, shared.embedder(),
                                                     provider=settings["provider"], known_names=[patient["name"]])
                    except Exception as e:
                        answer = None
                        st.error(f"Couldn't answer: {e}")
                if answer:
                    st.markdown(answer.text)
                    chips = "".join(f'<span class="source-chip">{html.escape(s["filename"])} · p.{s["page"]}</span> '
                                    for s in answer.sources)
                    st.markdown(chips, unsafe_allow_html=True)
                    for i, src in enumerate(answer.sources, 1):
                        with st.expander(f"Source {i}: {src['filename']}, page {src['page']}"):
                            st.text(src["text"])
            st.caption("Answers come only from this patient's reports.")
