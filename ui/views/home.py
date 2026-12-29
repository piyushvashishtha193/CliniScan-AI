import html
from datetime import date, datetime

import streamlit as st

import shared
from app.core.config import DOCTOR_NAME, LIGHT_MODE
from app.db import repository
from app.services import safety

now = datetime.now()
greeting = "Good morning" if now.hour < 12 else "Good afternoon" if now.hour < 17 else "Good evening"
stats = repository.dashboard_stats()
today = repository.todays_consultations()
earlier = [c for c in repository.list_drafts(limit=50) if c["created_at"][:10] < date.today().isoformat()]


def summary():
    n = stats["to_review"]
    if n:
        return f"{'One note is' if n == 1 else f'{n} notes are'} waiting: open {'it' if n == 1 else 'them'} to check and approve."
    return f"{'Every note is approved' if today else 'No consultations yet today'}. Start a new consultation."


def sample(name):
    """One of the demo patients, or {} if the visitor has deleted them."""
    return next((p for p in repository.list_patients(name) if p["name"] == name), {})


# ---------- Public demo: a visitor should see at first glance what this is ----------
# One real demo visit (samples/demo_hinglish.wav) and what CliniScan made of it. The same colour marks the same fact on both sides.
EXAMPLE = """
<div class="example" role="group" aria-label="Example: from the conversation to the note">
  <section class="said">
    <h2>The conversation</h2>
    <p><b>Patient</b>Mera naam <span class="hid">Sunita Verma</span> hai. Mujhe <mark class="when">do hafte se</mark> bahut kamzori lag rahi hai, aur baar baar pyaas lagti hai.</p>
    <p><b>Patient</b>Metformin 500, din mein do baar. Lekin pichhle mahine main <mark class="dose">kai baar lena bhool gayi</mark>.</p>
    <p><b>Doctor</b>Kisi dawai se allergy hai?</p>
    <p><b>Patient</b>Haan, <mark class="danger">penicillin se</mark>. Sharir par rash ho jaate hain.</p>
    <div class="aside"><span class="hid">Sunita Verma</span> Names and phone numbers are hidden before the AI writes the note.</div>
  </section>
  <section class="written">
    <h2>The doctor’s notes</h2>
    <dl>
      <dt>Complaint</dt><dd>Weakness and increased thirst, <mark class="when">2 weeks</mark></dd>
      <dt>Already taking</dt><dd>Metformin 500 twice a day, <mark class="dose">missed many times last month</mark></dd>
      <dt>Allergy</dt><dd><mark class="danger">Penicillin</mark>, causes a rash</dd>
      <dt>Tests</dt><dd>HbA1c and fasting sugar</dd>
      <dt>Follow-up</dt><dd>After 1 week, with the reports</dd>
    </dl>
    <div class="aside"><span class="tag draft">Draft</span> The doctor checks and approves them, then prints the prescription.</div>
  </section>
</div>"""

if shared.DEMO_MODE:
    ramesh, sunita = sample("Ramesh Gupta"), sample("Sunita Verma")
    # The oldest of Sunita's visits with a medicine she is allergic to, also after the visitor has approved it
    clash = [c["id"] for c in repository.list_consultations(sunita["id"]) if c["soap"] and safety.note_conflicts(c["soap"], sunita)] if sunita else []
    with st.container(key="intro"):
        shared.write_html(
            '<h1 class="intro-title">CliniScan listens to the doctor and patient, and writes the doctor’s notes.</h1>'
            '<div class="intro-sub">They can speak Hindi, English or a mix of both. The doctor checks the notes, approves them and prints the prescription.</div>')
        with st.container(key="intro-try"):
            for column, label, icon, what, kind, target, off in zip(
                    st.columns(3),
                    ("Try a sample consultation", "See an allergy warning", "Ask about a lab report"),
                    ("play_circle", "warning", "lab_panel"),
                    ("Ramesh and his doctor talk about his blood pressure. The app writes the note in about 20 seconds.",
                     "Sunita is allergic to penicillin, but the doctor prescribed Augmentin. The app warns the doctor before approval.",
                     "Type a question about the report. The answer shows which page it comes from."),
                    ("primary", "secondary", "secondary"),
                    (("consultation", ramesh.get("id")), ("review", min(clash, default=None)), ("reports", ramesh.get("id"))),
                    (not ramesh, not clash, not ramesh), strict=True):
                with column:
                    st.button(label, type=kind, icon=f":material/{icon}:", on_click=shared.go, args=target, disabled=off, width="stretch")
                    shared.write_html(f'<div class="try-what">{what}</div>')
        with st.container(key="intro-own", horizontal=True, vertical_alignment="center"):
            shared.write_html("<div>Or be the doctor:</div>")
            if st.button("Record a new consultation", icon=":material/mic:"):
                shared.add_patient(then="consultation")
        shared.write_html(EXAMPLE)
        st.button("See how it works", type="tertiary", icon=":material/account_tree:", on_click=shared.go, args=("how",))

# ---------- Greeting ----------
hello, status = f"{greeting}, {DOCTOR_NAME}", f"{now:%A}, {now.day} {now:%B}. {summary()}"
if shared.DEMO_MODE:
    shared.write_html('<h2 class="clinic-title">A sample clinic</h2>')
    shared.demo_banner()
col1, col2 = st.columns([4, 1.3], vertical_alignment="center")
with col1:
    if shared.DEMO_MODE:
        shared.sheet_title(hello, status)
    else:
        shared.header(hello, status)
col2.button("New consultation", type="secondary" if shared.DEMO_MODE else "primary", icon=":material/mic:", width="stretch",
            on_click=shared.go, args=("consultation",))

# ---------- First run: say what to do ----------
if not repository.has_consultations():
    demo = " A demo recording is included if you just want to look around." if shared.DEMO_CLIP.exists() else ""
    record = ("<b>Record the consultation</b><span>Up to 90 seconds, or use a sample." if LIGHT_MODE else
              f"<b>Record the consultation</b><span>Talk as usual, or upload a file.{demo}")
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
        shared.sheet_title("Today's patients")
        if not today:
            st.caption("No patients seen yet today.")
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
                        b.button("Open", key=f"t-{c['id']}", width="stretch",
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
