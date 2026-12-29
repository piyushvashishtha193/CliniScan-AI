"""Pieces shared by the Streamlit pages: models, navigation, small HTML renderers, note editor."""

import base64
import html
import logging
import re
import shutil
import time
import uuid
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from app.core.config import (
    CLINIC_ADDRESS,
    CLINIC_NAME,
    DEMO_MODE,
    DOCTOR_DEGREE,
    DOCTOR_NAME,
    DOCTOR_REG_NO,
    LIGHT_MODE,
)
from app.db import database as db
from app.db import demo, repository
from app.schemas.soap import SOAPNote
from app.services import export, llm, safety, sources

PAGES = {}  # filled by streamlit_app.py so pages can link to each other

LANGUAGES = {"Hindi": "hi", "English": "en", "Auto": None}  # "Hindi" is also Hindi mixed with English
PRIVACY = {"Cloud AI": "gemini", "Offline": "ollama"}
SAMPLES = Path(__file__).resolve().parent.parent / "samples"
DEMO_CLIP = SAMPLES / "demo_consultation.wav"
# The light version starts from these, one for each demo patient: recording, saved transcript, language, what it is
DEMO_VISITS = {
    "Sunita Verma": (SAMPLES / "demo_hinglish.wav", SAMPLES / "demo_hinglish.json", "hi",
                     "A made-up consultation with Sunita Verma, 70 seconds. The voices are made by a computer."),
    "Ramesh Gupta": (SAMPLES / "demo_ramesh.wav", SAMPLES / "demo_ramesh.json", "hi",
                     "A made-up consultation with Ramesh Gupta, 70 seconds. The voices are made by a computer."),
    "Aarav Mehta": (DEMO_CLIP, SAMPLES / "demo_transcript.json", "en",
                    "A practice consultation in English, 75 seconds, from PriMock57 (CC BY 4.0)."),
}


def demo_visit(patient):
    """The demo patients have their own recording. A new patient gets one whose voice at least fits the sex, and the page says whose it is."""
    return DEMO_VISITS.get(patient["name"]) or DEMO_VISITS["Aarav Mehta" if patient["sex"] == "M" else "Sunita Verma"]


MED_COLUMNS = ["name", "dose", "frequency", "duration", "instructions"]


# ---------- Database ----------
DEMO_DIR = Path("data/demo")
DEMO_HOURS = 6


def _visitor_folder():
    """Public demo: each visitor works in their own folder, so nobody sees or deletes another visitor's data."""
    visitor = st.session_state.get("visitor")
    return DEMO_DIR / visitor if visitor else None


def database():
    if not DEMO_MODE:
        _init_once()
        return
    db.workspace = _visitor_folder
    if "visitor" not in st.session_state:
        for old in DEMO_DIR.glob("*"):  # copies left by earlier visitors
            if time.time() - old.stat().st_mtime > DEMO_HOURS * 3600:
                shutil.rmtree(old, ignore_errors=True)
        st.session_state["visitor"] = uuid.uuid4().hex
        db.init_db()
        demo.seed()


@st.cache_resource(show_spinner=False)
def _init_once():
    db.init_db()


@st.cache_data(show_spinner=False)
def _stylesheet(css_path, font_path, changed):
    """The CSS with the font inside it: no font CDN, and Streamlit's static file route fails with Starlette 1.8+ (pinned below that)."""
    font = base64.b64encode(font_path.read_bytes()).decode()
    return (f"<style>@font-face {{ font-family: Anek; font-weight: 100 800; font-display: swap; "
            f"src: url(data:font/woff2;base64,{font}) format('woff2'); }}\n{css_path.read_text(encoding='utf-8')}</style>")


def load_styles(ui_dir):
    css, font = ui_dir / "styles.css", ui_dir / "fonts" / "AnekLatin.woff2"
    st.html(_stylesheet(css, font, css.stat().st_mtime))
    if DEMO_MODE:  # Streamlit's own badges lie over the bottom right corner of the live site, on a phone over half of a button
        st.html("<style>@media (max-width: 1240px) { :root { --badges: 48px; } }</style>")


# ---------- Moving between pages ----------
# What each page has open. Opening a page from the sidebar starts it fresh: "Notes to approve" shows the
# list, and "New consultation" asks for the patient again, so nobody is recorded into the record of
# the previous patient.
OPEN_ITEM = {"review": "review_id", "patients": "profile_id", "consultation": "patient_id", "reports": "reports_patient_id"}


def go(page, item_id=None):
    """Button callback: open a page on one visit or patient, or without one at its start, with nothing left open from before."""
    st.session_state.pop("just_approved", None)
    if page in OPEN_ITEM:
        close(page)
        if item_id is not None:
            st.session_state[OPEN_ITEM[page]] = item_id
    st.session_state["go_to"] = page


def close(page):
    """Button callback: back to the page's list."""
    st.session_state.pop(OPEN_ITEM[page], None)


def follow_navigation(page):
    target = st.session_state.pop("go_to", None)
    if target:
        st.session_state["arriving"] = target
        if PAGES[target] != page:
            st.switch_page(PAGES[target])
    current = next((k for k, p in PAGES.items() if p == page), "system")
    arrived_by_button = st.session_state.pop("arriving", None) == current
    if current != st.session_state.get("current_page") and not arrived_by_button and current in OPEN_ITEM:
        st.session_state.pop(OPEN_ITEM[current], None)
    st.session_state["current_page"] = current


# ---------- Settings kept across pages ----------
def settings():
    """Language and privacy choices, kept in session state so every page sees the same values."""
    st.session_state.setdefault("language_label", "Hindi")
    st.session_state.setdefault("privacy_label", "Cloud AI")
    return {
        "language": LANGUAGES[st.session_state["language_label"]],
        "provider": PRIVACY[st.session_state["privacy_label"]],
    }


def _keep_setting(name):
    if st.session_state.get(f"w-{name}"):  # clicking the selected option again gives None: keep the old value
        st.session_state[name] = st.session_state[f"w-{name}"]


def settings_controls():
    settings()
    col1, col2 = st.columns(2)
    col1.segmented_control("Spoken language", list(LANGUAGES), default=st.session_state["language_label"],
                           key="w-language_label", on_change=_keep_setting, args=("language_label",),
                           help="Hindi also covers Hindi mixed with English. It is written in English letters. English translates Hindi speech.")
    col2.segmented_control("Privacy", list(PRIVACY), default=st.session_state["privacy_label"],
                           key="w-privacy_label", on_change=_keep_setting, args=("privacy_label",),
                           help="Cloud AI: Gemini gets the text with names hidden. Offline: nothing leaves this computer. It needs Ollama and makes more mistakes.")


def open_patient(key):
    """The patient open on a page ("patient_id", "profile_id" or "reports_patient_id"), or None if there is none any more."""
    pid = st.session_state.get(key)
    patient = repository.get_patient(pid) if pid else None
    if pid and not patient:
        st.session_state.pop(key, None)
    return patient


def choose_patient(page, title, sub):
    """What New consultation and Lab reports show first."""
    header(title, sub)
    with card("pick"):
        patients = {p["id"]: p for p in repository.list_patients()}
        if patients:
            col1, col2 = st.columns([4, 1], vertical_alignment="bottom")
            pick = col1.selectbox("Patient", list(patients), index=None, placeholder="Search by name",
                                  format_func=lambda i: ", ".join(x for x in (patients[i]["name"], patient_meta(patients[i])) if x))
            col2.button("Continue", type="primary", disabled=pick is None, width="stretch", on_click=go, args=(page, pick))
            if pick is None:
                with st.container(key="recent-names", horizontal=True, vertical_alignment="center"):
                    write_html('<div class="soft">Recent:</div>')
                    for i in list(patients)[:4]:
                        st.button(md(patients[i]["name"]), key=f"recent-{i}", on_click=go, args=(page, i))
        else:
            sheet_title("No patients yet", "Add the first one to start.")
        if st.button("Add a new patient", icon=":material/person_add:", type="tertiary" if patients else "primary"):
            add_patient(then=page)


def chosen_patient(page, patient, todo):
    """Name, age and allergies of the patient chosen on a page, what to do here, and the way back to the choice."""
    col1, col2 = st.columns([5, 1.2], vertical_alignment="center")
    with col1:
        header(patient["name"], patient_meta(patient), f'<div class="head-tags">{tags(patient)}</div>', todo)
    col2.button("Change patient", width="stretch", on_click=close, args=(page,))


def sidebar():
    with st.sidebar:
        local = st.session_state.get("privacy_label") == "Offline"
        mode = "Everything stays here" if local else "Names are hidden from the AI"
        text = ("Nothing leaves this computer." if local
                else "Names, phone numbers and IDs are removed before the text goes to the AI."
                     + (" Only a recording you make in this demo goes to Google as it is." if LIGHT_MODE else ""))
        st.markdown(
            f'<div class="side-who">{html.escape(DOCTOR_NAME)}<small>{html.escape(DOCTOR_DEGREE or "Clinician")}</small></div>'
            f'<div class="side-privacy"><b>{mode}</b>{text}</div>', unsafe_allow_html=True)


def demo_banner():
    if DEMO_MODE:
        st.markdown('<div class="demo-banner"><b>This is a demo with made-up patients.</b> Only you can see '
                    "what you do here, and a refresh clears it. Please don't enter real patient details.</div>", unsafe_allow_html=True)


# ---------- Patient dialogs ----------
def _patient_form(existing=None):
    existing = existing or {}
    name = st.text_input("Name", existing.get("name", ""))
    col1, col2 = st.columns(2)
    age = col1.number_input("Age", min_value=0, max_value=120, value=existing.get("age"))
    sexes = ["", "F", "M", "Other"]
    current = existing.get("sex") if existing.get("sex") in sexes else ""
    sex = col2.selectbox("Sex", sexes, index=sexes.index(current or ""),
                         format_func=lambda v: {"F": "Female", "M": "Male", "": "Not given"}.get(v, v))
    phone = st.text_input("Phone (optional)", existing.get("phone") or "")
    allergies = st.text_input("Allergies (comma-separated)", existing.get("allergies") or "",
                              placeholder="e.g. Sulfa drugs, Penicillin")
    conditions = st.text_input("Long-term conditions (comma-separated)", existing.get("conditions") or "",
                               placeholder="e.g. Type 2 diabetes, Hypertension")
    return {"name": " ".join(name.split()), "age": int(age) if age is not None else None, "sex": sex or None,
            "phone": phone.strip() or None, "conditions": conditions.strip() or None,
            "allergies": allergies.strip() or None}


@st.dialog("New patient")
def add_patient(then="patients"):
    """then: the page to open with the new patient selected."""
    data = _patient_form()
    same = [p for p in repository.list_patients(data["name"]) if p["name"].lower() == data["name"].lower()] if data["name"] else []
    if same:
        st.warning(f"There is already a patient called {same[0]['name']} ({patient_meta(same[0]) or 'no details'}). "
                   "Add another only if this is a different person.")
    if st.button("Add patient", type="primary"):
        if not data["name"]:
            st.error("Enter the patient's name.")
            return
        go(then, repository.create_patient(**data))
        st.rerun()


@st.dialog("Edit patient")
def edit_patient(p):
    data = _patient_form(p)
    if st.button("Save changes", type="primary"):
        if not data["name"]:
            st.error("Enter the patient's name.")
            return
        repository.update_patient(p["id"], **data)
        st.rerun()


@st.dialog("Delete patient")
def delete_patient(p):
    st.write(f"Delete **{md(p['name'])}** with all their consultations and reports? This can't be undone.")
    col1, col2 = st.columns(2)
    if col1.button("Delete patient", type="primary", width="stretch"):
        repository.delete_patient(p["id"])
        st.rerun()
    if col2.button("Keep", width="stretch"):
        st.rerun()


# ---------- Small renderers ----------
MASK_NAMES = {"PERSON": ("name", "names"), "PHONE": ("phone number", "phone numbers"), "PLACE": ("place", "places"),
              "EMAIL": ("email", "emails"), "AADHAAR": ("Aadhaar number", "Aadhaar numbers"), "PAN": ("PAN", "PANs"),
              "ABHA": ("ABHA ID", "ABHA IDs"), "ID": ("hospital ID", "hospital IDs"), "PINCODE": ("PIN code", "PIN codes")}


def masked_summary(counts):
    """"1 name and 2 places", or "" when nothing was masked."""
    parts = [f"{n} {MASK_NAMES.get(k, (k.lower(), k.lower()))[n != 1]}" for k, n in sorted(counts.items()) if n]
    return " and ".join([", ".join(parts[:-1]), parts[-1]] if len(parts) > 1 else parts)


def sent_to_ai(text, masked, local, what):
    """Closed section with exactly what the LLM got. masked: how many identifiers of each kind were hidden."""
    hidden = masked_summary(masked)
    with st.expander("What was sent to the AI", icon=":material/lock:"):
        st.caption("Processed on this computer. Nothing was sent to the cloud." if local else
                   f"{hidden[:1].upper() + hidden[1:]} hidden before sending." if hidden else
                   f"No names, phone numbers or IDs were found in {what}.")
        st.code(text or "", language=None, wrap_lines=True)


def saved_text(what="consultation"):
    return f"The AI is busy right now, so this is what it wrote for this {what} earlier."


def saved_line(what="consultation"):
    """Goes with every result that comes from an earlier run (services/saved.py), so it is never taken for a new one."""
    write_html(f'<div class="saved-line">{saved_text(what)}</div>')


def ai_failed(error, before=""):
    """One sentence for the person on the page, never the error itself: that is in the log."""
    if not isinstance(error, llm.AIError):
        logging.getLogger("cliniscan.ui").error("An AI step failed.", exc_info=error)
    st.warning(before + (str(error) if isinstance(error, llm.AIError) else llm.BUSY), icon=":material/hourglass_top:")


def report_row(r):
    pages = f"{r['pages']} page{'s' if r['pages'] != 1 else ''}" + (", read from a scan" if r["scanned"] else "")
    return (f'<div class="reg" style="min-height:40px"><div class="who">{html.escape(r["filename"])}'
            f'<small>{pages}, added {day(r["uploaded_at"]).replace("Today", "today")}</small></div></div>')


def md(text):
    """Escape text for st.markdown, so a stray * or _ in a note isn't read as formatting."""
    return re.sub(r"([\\`*_\[\]<>#$~|])", r"\\\1", str(text or ""))


def write_html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def card(key):
    """A white sheet (styled through its st-key-card-* class)."""
    return st.container(border=True, key=f"card-{key}")


def header(title, sub="", extra="", todo=""):
    """todo: what to do on this page, for the pages where sub says who the patient is."""
    write_html(f'<h1 class="page-title">{html.escape(title)}</h1>'
               + (f'<div class="page-sub">{html.escape(sub)}</div>' if sub else "") + extra
               + (f'<div class="page-todo">{html.escape(todo)}</div>' if todo else "") + '<div class="page-end"></div>')


def sheet_title(title, sub=""):
    write_html(f'<h2 class="sheet-title">{html.escape(title)}</h2>'
               + (f'<div class="sheet-sub">{html.escape(sub)}</div>' if sub else ""))


def picture(jpeg, alt):
    """Show a picture inside the page itself: Streamlit 1.58 fails to serve images with Starlette 1.8+ (pinned below that)."""
    write_html(f'<img class="page-picture" alt="{html.escape(alt)}" src="data:image/jpeg;base64,{base64.b64encode(jpeg).decode()}">')


def patient_meta(p, phone=True):
    bits = [str(p["age"]) if p.get("age") is not None else None, {"M": "Male", "F": "Female"}.get(p.get("sex"), p.get("sex"))]
    if phone and p.get("phone"):
        bits.append(p["phone"][:-5] + "•••••" if len(p["phone"]) > 6 else p["phone"])
    return ", ".join(b for b in bits if b)


def tags(p):
    allergies = safety.allergy_list(p.get("allergies") or "")
    chips = [f'<span class="tag allergy">Allergic to {html.escape(", ".join(allergies))}</span>'] if allergies else []
    chips += [f'<span class="tag">{html.escape(c.strip())}</span>' for c in (p.get("conditions") or "").split(",") if c.strip()]
    return f'<div class="tags">{"".join(chips)}</div>' if chips else ""


def status_tag(consultation):
    earlier = f' <span class="tag" title="{saved_text()}">Earlier result</span>' if "note" in consultation["saved"] else ""
    return ('<span class="tag approved">Approved</span>' if consultation["reviewed"]
            else '<span class="tag draft">Draft</span>') + earlier


def complaint(consultation):
    return consultation["soap"]["chief_complaint"] if consultation["soap"] else "Note not written yet"


def draft_row(c):
    with st.container(key=f"reg-d{c['id']}"):
        a, b = st.columns([8, 1.15], vertical_alignment="center")
        a.markdown(
            f'<div class="reg draft-row"><div class="when num">{day(c["created_at"])}, {clock_time(c["created_at"])}</div>'
            f'<div class="who">{html.escape(c["patient_name"])}<small>{html.escape(patient_meta(c))}</small></div>'
            f'<div class="what">{html.escape(complaint(c))}</div></div>', unsafe_allow_html=True)
        b.button("Open", key=f"d-{c['id']}", width="stretch", on_click=go, args=("review", c["id"]))


def patient_row(p):
    seen = {"": "Not seen yet", "Today": "Seen today"}.get(day(p["last_visit"]), f"Seen {day(p['last_visit'])}")
    count = f"<small>{p['consultations']} consultation{'s' if p['consultations'] != 1 else ''}</small>" if p["consultations"] else ""
    return (f'<div class="reg patient"><div class="who">{html.escape(p["name"])}<small>{html.escape(patient_meta(p))}</small></div>'
            f'<div>{tags(p)}</div><div class="when seen num">{seen}{count}</div></div>')


STEPS = [
    ("transcription", "Write down the conversation", "Hindi, English or both"),
    ("diarization", "See who said what", "Doctor, patient or attendant"),
    ("redaction", "Hide personal details", "Names, phone numbers and IDs"),
    ("soap_note", "Write the note", "From the conversation, with names hidden"),
    ("review", "You check and approve", "Nothing is final before that"),
]


def steps_html(done=None, active=None, times=None, details=None):
    done, times, details = done or set(), times or {}, details or {}
    rows = []
    for i, (key, title, detail) in enumerate(STEPS, 1):
        state = "done" if key in done else "active" if key == active else "pending"
        took = "" if key not in times else f"{times[key]:.0f} s" if times[key] >= 1 else "under 1 s"
        rows.append(f'<div class="step {state}"><div class="mark">{"✓" if state == "done" else i}</div>'
                    f'<div><div class="title">{title}</div><div class="detail">{html.escape(details.get(key, detail))}</div></div>'
                    f'<div class="took num">{took}</div></div>')
    return "".join(rows)


def transcript(utterances, links=True):
    """utterances: dicts with speaker/start/text. Each line has an id, so that sources_view can link to it (links=False for a second copy)."""
    out = []
    for i, u in enumerate(utterances):
        kind = " patient" if u["speaker"] != "Doctor" else ""
        out.append(f'<div class="turn{kind}"{f' id="said-{i}"' if links else ""}><div class="who">{html.escape(u["speaker"])}'
                   f'<small class="num">{clock(u["start"])}</small></div><p>{html.escape(u["text"])}</p></div>')
    write_html("".join(out))


def sources_view(utterances, note, found):
    """Each line of the note opens to show the words it comes from; the time jumps to that place in the conversation."""
    groups = {}
    for heading, text in sources.note_lines(note):
        source = found.get(text)
        lines = source["lines"] if source else []
        label = html.escape(" ".join(text.split()))
        if not lines:
            hint = "Not found in the conversation. Check it." if source else "New or changed since the search."
            groups.setdefault(heading, []).append(f'<div class="unsaid{"" if source else " new"}">{label}<small>{hint}</small></div>')
            continue
        quotes = "".join(f'<div class="quote"><a href="#said-{i}">{html.escape(utterances[i]["speaker"])}, {clock(utterances[i]["start"])}</a>'
                         f'<p>{html.escape(utterances[i]["text"])}</p></div>' for i in lines)
        missing = sources.missing_numbers(text, [utterances[i]["text"] for i in lines])
        hint = ("The conversation says the opposite. Check it." if source["denied"] else
                f'{", ".join(missing)} {"was" if len(missing) == 1 else "were"} not said in this part. Check it.' if missing else "")
        summary = f"{label}<small>{hint}</small>" if hint else label
        groups.setdefault(heading, []).append(f'<details{" class=check" if hint else ""}><summary>{summary}</summary>{quotes}</details>')
    write_html('<dl class="facts said">' + "".join(f"<dt>{heading}</dt><dd>{''.join(rows)}</dd>" for heading, rows in groups.items()) + "</dl>")


def clock(seconds):
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def recording_length(seconds):
    seconds = seconds or 0
    return f"{seconds / 60:.0f} minute recording" if seconds >= 90 else f"{seconds:.0f} second recording"


def _parse(stamp):
    try:
        return datetime.fromisoformat(str(stamp))
    except ValueError:
        return None


def day(stamp):
    """'Today', '4 Dec', or '4 Dec 2025' for other years."""
    then = _parse(stamp)
    if then is None:
        return ""
    if then.date() == date.today():
        return "Today"
    return f"{then.day} {then:%b}" + (f" {then.year}" if then.year != date.today().year else "")


def clock_time(stamp):
    then = _parse(stamp)
    return f"{then:%H:%M}" if then else ""


def visit_date(stamp):
    """'2026-12-05 22:49:00' -> '5 Dec 2026'."""
    then = _parse(stamp)
    return f"{then.day} {then:%b %Y}" if then else str(stamp or "")[:10]


# ---------- Note view ----------
def _facts(rows):
    """rows: [(label, value or list)]; empty ones are left out."""
    out = []
    for label, value in rows:
        values = value if isinstance(value, list) else [value]
        values = [html.escape(str(v)) for v in values if v]
        if values:
            out.append(f'<dt>{label}</dt><dd>{"".join(f"<div>{v}</div>" for v in values)}</dd>')
    return f'<dl class="facts">{"".join(out)}</dl>' if out else '<div class="soft">Nothing recorded.</div>'


def med_line(m):
    how = ", ".join(html.escape(x) for x in (m.get("frequency"), m.get("duration"), m.get("instructions")) if x)
    return html.escape(export.med_title(m)), how


def soap_view(n, patient, draft=False):
    """The note to read. A medicine the patient is allergic to is marked; a draft also says which parts are empty."""
    s, o, a, p = n["subjective"], n["objective"], n["assessment"], n["plan"]
    allergies = safety.allergy_list(patient.get("allergies") or "", s["allergies"])
    meds = ""
    for m in p["medications"]:
        title, how = med_line(m)
        clash = '<em class="tag allergy">Patient is allergic</em>' if safety.conflicts(allergies, [m]) else ""
        meds += f'<div class="med"><b>{title}</b>{clash}{f"<br><span>{how}</span>" if how else ""}</div>'
    plan = _facts([("Investigations", p["investigations"]), ("Advice", p["advice"]), ("Follow-up", p["follow_up"])])
    if meds:
        meds = f'<dl class="facts" style="margin-bottom:8px"><dt>Medicines</dt><dd>{meds}</dd></dl>'
        plan = "" if "<dl" not in plan else plan
    write_html(
        f'<div class="complaint">{html.escape(n["chief_complaint"])}</div>'
        '<h3 class="soap">Subjective</h3>'
        + _facts([("History", s["history_of_present_illness"]), ("Symptoms", s["symptoms"]), ("Duration", s["duration"]),
                  ("Past history", s["past_history"]), ("Already taking", s["current_medications"]), ("Allergies", s["allergies"])])
        + '<h3 class="soap">Objective</h3>' + _facts([("Vitals", o["vitals"]), ("Examination", o["examination_findings"])])
        + '<h3 class="soap">Assessment</h3>'
        + _facts([("Diagnosis", a["provisional_diagnosis"]), ("Other possibilities", a["differential_diagnosis"])])
        + '<h3 class="soap">Plan</h3>' + meds + plan
    )
    empty = [label for label, value in (
        ("allergies", s["allergies"]), ("past history", s["past_history"]), ("examination", o["examination_findings"]),
        ("diagnosis", a["provisional_diagnosis"]), ("medicines", p["medications"]), ("follow-up", p["follow_up"])) if not value]
    if draft and empty:
        write_html(f'<div class="left-empty"><b>Empty in this note:</b> {", ".join(empty)}. Check that nothing is missing.</div>')


def stamp(consultation):
    write_html(f'<div style="text-align:right"><span class="stamp"><b>Approved</b>{visit_date(consultation["reviewed_at"])}<br>'
               f'{html.escape(DOCTOR_NAME)}</span></div>')


def rx_preview(n, patient, when):
    """The prescription as it will print (same content as export.prescription_pdf)."""
    esc = html.escape
    degree = f'<span class="degree">{esc(DOCTOR_DEGREE)}</span>' if DOCTOR_DEGREE else ""
    reg = f"Reg. no. {esc(DOCTOR_REG_NO)}" if DOCTOR_REG_NO else "Sample doctor" if DEMO_MODE else "Add DOCTOR_REG_NO in .env"
    meds = "".join(f'<li><b>{title}</b>{f"<div>{how}</div>" if how else ""}</li>'
                   for title, how in map(med_line, n["plan"]["medications"]))
    meds = f'<ol class="rx-meds">{meds}</ol>' if meds else '<div class="soft">No medicines prescribed.</div>'
    allergies = safety.allergy_list(patient.get("allergies") or "", n["subjective"]["allergies"])
    who = f"<b>{esc(patient['name'])}</b>" + (f", {esc(patient_meta(patient, phone=False))}" if patient_meta(patient, phone=False) else "")
    lines = [("C/o", n["chief_complaint"]), ("O/E", ", ".join(n["objective"]["vitals"])),
             ("Dx", ", ".join(n["assessment"]["provisional_diagnosis"]))]
    after = [("Investigations", ", ".join(n["plan"]["investigations"])), ("Advice", "<br>".join(map(esc, n["plan"]["advice"]))),
             ("Review", n["plan"]["follow_up"])]
    write_html(
        f'<div class="rx"><div class="rx-head"><div><b>{esc(DOCTOR_NAME)}</b>{degree}{reg}</div>'
        f'<div><b>{esc(CLINIC_NAME)}</b>{esc(CLINIC_ADDRESS)}</div></div>'
        f'<div class="rx-patient"><div>{who}</div><div class="num">{visit_date(when)}</div></div>'
        + (f'<div class="rx-allergy">Allergies: {esc(", ".join(allergies))}</div>' if allergies else "")
        + '<div style="margin-top:10px">' + "".join(f"<div><b>{k}:</b> {esc(v)}</div>" for k, v in lines if v) + "</div>"
        + f'<div class="rx-symbol">Rx</div>{meds}'
        + "".join(f'<div class="rx-line"><b>{k}:</b> {v if k == "Advice" else esc(v)}</div>' for k, v in after if v)
        + '<div class="rx-sign"><span>Signature</span></div></div>'
    )


# ---------- Note editor ----------
def note_editor(n, key, submit_label="Approve note"):
    """Editable form for the note. Returns the doctor's SOAPNote when submitted and valid, else None."""
    s, o, a, p = n["subjective"], n["objective"], n["assessment"], n["plan"]

    def section(title):
        write_html(f'<h3 class="soap">{title}</h3>')

    def lines(where, label, items):
        return where.text_area(label, "\n".join(items), height="content", placeholder="One per line")

    with st.form(f"note-{key}", border=False):
        cc = st.text_input("Chief complaint", n["chief_complaint"])
        section("Subjective")
        hpi = st.text_area("History of present illness", s["history_of_present_illness"], height="content")
        col1, col2 = st.columns(2)
        symptoms = lines(col1, "Symptoms", s["symptoms"])
        duration = col2.text_input("Duration", s.get("duration") or "")
        col1, col2, col3 = st.columns(3)
        allergies = lines(col1, "Allergies", s["allergies"])
        current_meds = lines(col2, "Already taking", s["current_medications"])
        past = lines(col3, "Past history", s["past_history"])
        section("Objective")
        col1, col2 = st.columns(2)
        vitals = lines(col1, "Vitals", o["vitals"])
        exam = lines(col2, "Examination", o["examination_findings"])
        section("Assessment")
        col1, col2 = st.columns(2)
        diagnosis = lines(col1, "Diagnosis", a["provisional_diagnosis"])
        differential = lines(col2, "Other possibilities", a["differential_diagnosis"])
        section("Plan")
        meds = st.data_editor(
            pd.DataFrame(p["medications"] or [], columns=MED_COLUMNS).fillna(""),
            num_rows="dynamic", hide_index=True, width="stretch", key=f"meds-{key}",
            column_config={c: st.column_config.TextColumn("Medicine" if c == "name" else c.title(),
                                                          width="medium" if c == "name" else "small") for c in MED_COLUMNS},
        )
        col1, col2 = st.columns(2)
        investigations = lines(col1, "Investigations", p["investigations"])
        advice = lines(col2, "Advice", p["advice"])
        follow_up = st.text_input("Follow-up", p.get("follow_up") or "")
        submitted = st.form_submit_button(submit_label, type="primary", icon=":material/check:")

    if not submitted:
        return None
    try:
        return SOAPNote.model_validate({
            "chief_complaint": cc.strip(),
            "subjective": {"history_of_present_illness": hpi.strip(), "symptoms": _list(symptoms),
                           "duration": duration.strip() or None, "past_history": _list(past),
                           "current_medications": _list(current_meds), "allergies": _list(allergies)},
            "objective": {"vitals": _list(vitals), "examination_findings": _list(exam)},
            "assessment": {"provisional_diagnosis": _list(diagnosis), "differential_diagnosis": _list(differential)},
            "plan": {"medications": _meds(meds), "investigations": _list(investigations), "advice": _list(advice),
                     "follow_up": follow_up.strip() or None},
        })
    except ValidationError:
        logging.getLogger("cliniscan.ui").exception("The note from the form isn't valid.")
        st.error("The note couldn't be saved. Check that the chief complaint is filled in and every medicine has a name, then try again.")
        return None


def _list(text):
    return [line.strip(" -•\t") for line in text.splitlines() if line.strip(" -•\t")]


def _meds(df):
    meds = []
    for row in df.fillna("").to_dict("records"):
        row = {k: str(row.get(k, "")).strip() or None for k in MED_COLUMNS}
        if row["name"]:
            meds.append(row)
    return meds


# ---------- Downloads ----------
def pdf_buttons(consultation, patient):
    """Note and prescription PDFs. Until the note is approved they carry a DRAFT mark."""
    col1, col2 = st.columns(2)
    with col1:
        _pdf_button("Note PDF", export.note_pdf, "note", consultation, patient, "pdf-note")
    with col2:
        prescription_button(consultation, patient, "pdf-rx")


def prescription_button(consultation, patient, key):
    _pdf_button("Prescription PDF", export.prescription_pdf, "prescription", consultation, patient, key)


def _pdf_button(label, make, kind, consultation, patient, key):
    visit = visit_date(consultation["created_at"])
    remark = saved_text() if "note" in consultation["saved"] else ""
    who = re.sub(r"[^\w-]+", "_", patient["name"]).strip("_") or "patient"
    st.download_button(label, make(consultation["soap"], patient, visit, bool(consultation["reviewed"]), remark), icon=":material/download:",
                       file_name=f"{kind}_{who}_{visit.replace(' ', '')}.pdf", mime="application/pdf", key=key, width="stretch")
