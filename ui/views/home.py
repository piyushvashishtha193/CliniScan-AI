import html
from datetime import datetime

import streamlit as st

import shared
from app.core.config import DOCTOR_NAME
from app.db import repository

now = datetime.now()
greeting = "Good morning" if now.hour < 12 else "Good afternoon" if now.hour < 17 else "Good evening"

col1, col2 = st.columns([3, 1], vertical_alignment="bottom")
with col1:
    shared.header(now.strftime("%A, %d %B"), f"{greeting}, {DOCTOR_NAME}")
if col2.button("Start consultation", type="primary", icon=":material/mic:", width="stretch"):
    st.switch_page(shared.PAGES["consultation"])

s = repository.dashboard_stats()
shared.stats([
    ("Visits today", s["visits_today"], "recorded with CliniScan"),
    ("Notes to review", s["to_review"], "drafts waiting for you"),
    ("Avg. time to note", f"{s['avg_note_seconds']:.0f} s" if s["avg_note_seconds"] else "—", "from audio to draft, today"),
    ("Identifiers masked", s["masked_today"], "today, before any AI call"),
])

left, right = st.columns([3, 2], gap="medium")
with left, shared.card("review"):
    st.markdown('<p class="card-title">Waiting for your review</p>', unsafe_allow_html=True)
    drafts = repository.list_drafts(limit=6)
    if not drafts:
        st.caption("All caught up. New consultations show up here until you approve them.")
    for c in drafts:
        complaint = c["soap"]["chief_complaint"] if c["soap"] else "Note could not be written"
        meta = " · ".join(str(x) for x in (c["age"], c["sex"]) if x)
        a, b = st.columns([5, 1.3], vertical_alignment="center")
        a.markdown(
            f'<div class="row"><span class="avatar">{shared.initials(c["patient_name"])}</span><div class="grow">'
            f'<div class="name">{html.escape(c["patient_name"])} <span class="meta">· {meta} · {shared.time_ago(c["created_at"])}</span></div>'
            f'<div class="line">{html.escape(complaint)}</div></div></div>',
            unsafe_allow_html=True,
        )
        if b.button("Review", key=f"rev-{c['id']}", width="stretch"):
            st.session_state["review_id"] = c["id"]
            st.switch_page(shared.PAGES["review"])

with right, shared.card("today"):
    st.markdown('<p class="card-title">Today</p>', unsafe_allow_html=True)
    today = repository.todays_consultations()
    if not today:
        st.caption("No consultations yet today.")
    items = []
    for c in today:
        dot, status = ("#0B6B5C", "Note approved") if c["reviewed"] else ("#D9692F", "Draft ready")
        items.append(f'<div class="timeline-item"><div class="time">{c["created_at"][11:16]}</div>'
                     f'<div class="dot" style="background:{dot}"></div><div><div style="font-size:14px;font-weight:500">'
                     f'{html.escape(c["patient_name"])}</div><div class="muted" style="font-size:12px">{status}</div></div></div>')
    st.markdown("".join(items), unsafe_allow_html=True)

st.markdown('<p class="card-title" style="margin-top:12px">Recent patients</p>', unsafe_allow_html=True)
recent = repository.list_patients()[:4]
if not recent:
    st.caption("No patients yet.")
cols = st.columns(4)
for col, p in zip(cols, recent, strict=False):
    with col, shared.card(f"recent-{p['id']}"):
        last = shared.time_ago(p["last_visit"]) if p["last_visit"] else "no visits yet"
        st.markdown(f'<div class="name" style="font-weight:600">{html.escape(p["name"])}</div>'
                    f'<div class="muted">{html.escape(shared.patient_meta(p) or "—")}</div>'
                    f'<div class="muted" style="font-size:12px;margin-top:6px">Last visit {last}</div>',
                    unsafe_allow_html=True)
        if st.button("Open", key=f"open-{p['id']}", width="stretch"):
            st.session_state["patient_id"] = p["id"]
            st.switch_page(shared.PAGES["patients"])
