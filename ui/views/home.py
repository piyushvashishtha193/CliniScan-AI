import html
from datetime import date, datetime

import streamlit as st

import shared
from app.core.config import DOCTOR_NAME, LIGHT_MODE
from app.db import repository

now = datetime.now()
greeting = "Good morning" if now.hour < 12 else "Good afternoon" if now.hour < 17 else "Good evening"
stats = repository.dashboard_stats()
today = repository.todays_consultations()
earlier = [c for c in repository.list_drafts(limit=50) if c["created_at"][:10] < date.today().isoformat()]


def summary():
    n = stats["to_review"]
    if n:
        return f"{'One note is' if n == 1 else f'{n} notes are'} waiting for your approval."
    return "Every note is approved." if today else "No visits recorded yet today."


col1, col2 = st.columns([4, 1.3], vertical_alignment="center")
with col1:
    shared.header(f"{greeting}, {DOCTOR_NAME}", f"{now:%A}, {now.day} {now:%B}. {summary()}")
col2.button("New consultation", type="primary", icon=":material/mic:", width="stretch", on_click=shared.go,
            args=("consultation",))

# ---------- First run: say what to do ----------
if not repository.has_consultations():
    demo = " A demo recording is included if you just want to look around." if shared.DEMO_CLIP.exists() else ""
    record = ("<b>Open the demo visit</b><span>A recording that is already turned into text." if LIGHT_MODE else
              f"<b>Record the visit</b><span>Talk as usual, or upload a file.{demo}")
    with shared.card("guide"):
        shared.sheet_title("Your first consultation")
        shared.write_html(
            '<div class="guide">'
            '<div><div class="n">1</div><b>Add a patient</b><span>Name, age and any allergies you know of.</span></div>'
            f'<div><div class="n">2</div>{record}</span></div>'
            '<div><div class="n">3</div><b>Check and approve</b><span>Correct the draft note, approve it, then print the '
            'prescription.</span></div></div>')
        if st.button("Add a patient", icon=":material/person_add:"):
            shared.add_patient(then="consultation")

# ---------- Today's register ----------
if today or repository.has_consultations():
    with shared.card("today"):
        shared.sheet_title("Today's visits")
        if not today:
            st.caption("No visits yet today. They are listed here in the order patients were seen.")
        else:
            with st.container(key="regbox-today"):
                a, b = st.columns([8, 1.15], vertical_alignment="center")
                a.markdown('<div class="reg visit reg-head"><div class="no">No.</div><div>Time</div><div>Patient</div>'
                           '<div>Complaint</div><div>Note</div></div>', unsafe_allow_html=True)
                for number, c in enumerate(today, 1):
                    with st.container(key=f"reg-t{c['id']}"):
                        a, b = st.columns([8, 1.15], vertical_alignment="center")
                        a.markdown(
                            f'<div class="reg visit"><div class="no num">{number}</div>'
                            f'<div class="when num">{shared.clock_time(c["created_at"])}</div>'
                            f'<div class="who">{html.escape(c["patient_name"])}<small>{html.escape(shared.patient_meta(c))}</small></div>'
                            f'<div class="what">{html.escape(shared.complaint(c))}</div><div>{shared.status_tag(c)}</div></div>',
                            unsafe_allow_html=True)
                        b.button("Open" if c["reviewed"] else "Review", key=f"t-{c['id']}", width="stretch",
                                 on_click=shared.go, args=("review", c["id"]))
            facts = []
            if stats["avg_note_seconds"]:
                facts.append(f"Notes took {stats['avg_note_seconds']:.0f} seconds on average from recording to draft.")
            if stats["masked_today"]:
                facts.append("1 personal detail was hidden from the AI." if stats["masked_today"] == 1 else
                             f"{stats['masked_today']} personal details were hidden from the AI.")
            st.caption(" ".join(facts))

# ---------- Older drafts ----------
if earlier:
    with shared.card("earlier"):
        shared.sheet_title("Still waiting from earlier days")
        with st.container(key="regbox-earlier"):
            for c in earlier[:8]:
                shared.draft_row(c)

# ---------- Recent patients ----------
recent = repository.list_patients()[:5]
if recent and repository.has_consultations():
    with shared.card("recent"):
        shared.sheet_title("Recent patients")
        with st.container(key="regbox-recent"):
            for p in recent:
                with st.container(key=f"reg-p{p['id']}"):
                    a, b = st.columns([8, 1.15], vertical_alignment="center")
                    a.markdown(shared.patient_row(p), unsafe_allow_html=True)
                    b.button("Open", key=f"p-{p['id']}", width="stretch", on_click=shared.go, args=("patients", p["id"]))
