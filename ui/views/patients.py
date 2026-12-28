import html

import streamlit as st

import shared
from app.db import repository

patient = shared.open_patient("profile_id")

# ---------- List ----------
if not patient:
    col1, col2 = st.columns([4, 1.2], vertical_alignment="center")
    with col1:
        shared.header("Patients", "Find a patient and open their record, or add a new one.")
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
    shared.header(patient["name"], shared.patient_meta(patient), f'<div class="head-tags">{shared.tags(patient)}</div>',
                  "Open an earlier visit, or start a new consultation.")
col2.button("New consultation", type="primary", icon=":material/mic:", width="stretch", on_click=shared.go,
            args=("consultation", patient["id"]))
if col3.button("Edit", width="stretch"):
    shared.edit_patient(patient)
if col4.button("Delete", width="stretch"):
    shared.delete_patient(patient)

with shared.card("visits"):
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

with shared.card("reports"):
    reports = repository.list_reports(patient["id"])
    col1, col2 = st.columns([5, 1.6], vertical_alignment="center")
    with col1:
        shared.sheet_title("Lab reports", "" if reports else "None yet.")
    col2.button("Open lab reports", icon=":material/lab_panel:", width="stretch", on_click=shared.go, args=("reports", patient["id"]))
    with st.container(key="regbox-reports"):
        for r in reports:
            with st.container(key=f"reg-r{r['id']}"):
                st.markdown(shared.report_row(r), unsafe_allow_html=True)
