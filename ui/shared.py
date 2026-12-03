"""Pieces shared by the Streamlit pages: cached models, sidebar, small HTML renderers, note editor."""

import html
from datetime import datetime

import pandas as pd
import streamlit as st

from app.core.config import DOCTOR_DEGREE, DOCTOR_NAME, DOCTOR_REG_NO
from app.db import repository
from app.db.database import init_db
from app.schemas.soap import SOAPNote
from app.services import diarization, export, rag, redaction, transcription

PAGES = {}  # filled by streamlit_app.py so pages can link to each other

LANGUAGES = {"Hinglish": "hi", "English": "en", "Auto": None}
PRIVACY = {"Cloud, masked": "gemini", "Local only": "ollama"}
MED_COLUMNS = ["name", "dose", "frequency", "duration", "instructions"]

LOGO = ('<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.2" '
        'stroke-linecap="round" aria-hidden="true"><path d="M3 12h3l2-6 4 12 2-6h7"></path></svg>')


# ---------- Cached resources ----------
@st.cache_resource
def whisper_model():
    return transcription.load_model()


@st.cache_resource
def diarization_pipeline():
    """(pipeline, error). The app still works without speaker labels."""
    try:
        return diarization.load_pipeline(), None
    except Exception as e:
        return None, str(e)


@st.cache_resource
def phi_analyzer():
    return redaction.load_analyzer()


@st.cache_resource
def embedder():
    return rag.Embedder()


@st.cache_resource
def database():
    init_db()
    return True


# ---------- Settings kept across pages ----------
def settings():
    """Language and privacy choices, kept in session state so every page sees the same values."""
    st.session_state.setdefault("language_label", "Hinglish")
    st.session_state.setdefault("privacy_label", "Cloud, masked")
    return {
        "language": LANGUAGES[st.session_state["language_label"]],
        "provider": PRIVACY[st.session_state["privacy_label"]],
    }


def settings_controls():
    # Widgets without a key keep no state of their own, so the choice survives page switches.
    settings()
    col1, col2 = st.columns(2)
    language = col1.segmented_control("Language", list(LANGUAGES), default=st.session_state["language_label"],
                                      help="Hinglish gives Roman script with English medical terms. "
                                           "English translates Hindi speech.")
    privacy = col2.segmented_control("Privacy", list(PRIVACY), default=st.session_state["privacy_label"],
                                     help="Cloud sends only masked text to Gemini. Local needs Ollama running.")
    if language:
        st.session_state["language_label"] = language
    if privacy:
        st.session_state["privacy_label"] = privacy


def current_patient():
    pid = st.session_state.get("patient_id")
    patient = repository.get_patient(pid) if pid else None
    if pid and not patient:
        st.session_state.pop("patient_id", None)
    return patient


def sidebar():
    with st.sidebar:
        mode = "Local only" if st.session_state.get("privacy_label") == "Local only" else "Cloud, masked"
        text = ("Nothing leaves this computer." if mode == "Local only"
                else "Names, phones and IDs are masked before any text leaves this computer.")
        st.markdown(f'<div class="side-box"><b>Privacy: {mode}</b>{text}</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="doctor"><span class="avatar">{initials(DOCTOR_NAME)}</span>'
            f'<div><b>{html.escape(DOCTOR_NAME)}</b><small>{html.escape(DOCTOR_DEGREE or "Clinician")}</small></div></div>',
            unsafe_allow_html=True,
        )


# ---------- Small renderers ----------
MASK_NAMES = {"PERSON": ("name", "names"), "PHONE": ("phone number", "phone numbers"), "PLACE": ("place", "places"),
              "EMAIL": ("email", "emails"), "AADHAAR": ("Aadhaar number", "Aadhaar numbers"), "PAN": ("PAN", "PANs"),
              "ABHA": ("ABHA ID", "ABHA IDs"), "ID": ("hospital ID", "hospital IDs"), "PINCODE": ("PIN code", "PIN codes")}


def masked_summary(counts):
    parts = [f"{n} {MASK_NAMES.get(k, (k.lower(), k.lower()))[n != 1]}" for k, n in sorted(counts.items())]
    return ", ".join(parts) or "nothing that needed masking"


def card(key):
    """A white bordered card (styled through its st-key-card-* class)."""
    return st.container(border=True, key=f"card-{key}")


def initials(name):
    parts = [p for p in (name or "").replace("Dr.", "").split() if p[:1].isalpha()]
    return "".join(p[0] for p in parts[:2]).upper() or "?"


def patient_meta(p):
    bits = [str(p["age"]) if p.get("age") is not None else None, {"M": "Male", "F": "Female"}.get(p.get("sex"), p.get("sex"))]
    if p.get("phone"):
        bits.append(p["phone"][:-5] + " •••••" if len(p["phone"]) > 6 else p["phone"])
    return " · ".join(b for b in bits if b)


def tags(p):
    chips = [f'<span class="chip">{html.escape(c.strip())}</span>' for c in (p.get("conditions") or "").split(",") if c.strip()]
    chips += [f'<span class="chip warn">Allergy: {html.escape(a.strip())}</span>'
              for a in (p.get("allergies") or "").split(",") if a.strip()]
    return "".join(chips)


def header(eyebrow, title, sub=""):
    st.markdown(
        f'<div class="eyebrow">{html.escape(eyebrow)}</div><div class="page-title">{html.escape(title)}</div>'
        + (f'<div class="muted" style="margin-top:4px">{html.escape(sub)}</div>' if sub else ""),
        unsafe_allow_html=True,
    )


def patient_banner(p, extra=""):
    st.markdown(
        f'<div class="row"><span class="avatar lg">{initials(p["name"])}</span><div class="grow">'
        f'<div style="font-size:22px;font-weight:700;letter-spacing:-0.01em">{html.escape(p["name"])}</div>'
        f'<div class="muted">{html.escape(patient_meta(p))}{html.escape(extra)}</div>'
        f'<div style="margin-top:6px">{tags(p)}</div></div></div>',
        unsafe_allow_html=True,
    )


def stats(items):
    """items: [(label, value, sub)]"""
    cells = "".join(
        f'<div class="stat"><div class="label">{html.escape(a)}</div><div class="value">{html.escape(str(b))}</div>'
        f'<div class="sub">{html.escape(c)}</div></div>' for a, b, c in items
    )
    st.markdown(f'<div class="stats">{cells}</div>', unsafe_allow_html=True)


STEPS = [
    ("transcription", "Transcribe", "Whisper, Hindi + English medical terms"),
    ("diarization", "Who said what", "Find speakers, label Doctor and Patient"),
    ("redaction", "Mask identifiers", "Hide names, phones and IDs from the AI"),
    ("soap_note", "Write draft note", "SOAP note from the masked transcript"),
    ("review", "You review and save", "Nothing is final until you approve it"),
]


def steps_html(done=None, active=None, times=None, details=None):
    done, times, details = done or set(), times or {}, details or {}
    rows = []
    for i, (key, title, detail) in enumerate(STEPS, 1):
        state = "done" if key in done else "active" if key == active else "pending"
        mark = "✓" if state == "done" else str(i)
        t = f"<span>{times[key]:.1f} s</span>" if key in times else ""
        rows.append(f'<div class="step {state}"><div class="mark">{mark}</div><div style="flex-grow:1">'
                    f'<div class="title">{title}{t}</div><div class="detail">{html.escape(details.get(key, detail))}</div>'
                    f'</div></div>')
    return "".join(rows)


def transcript(utterances):
    """utterances: objects or dicts with speaker/start/end/text."""
    out = []
    for u in utterances:
        get = u.get if isinstance(u, dict) else lambda k, u=u: getattr(u, k)
        who = get("speaker")
        kind = {"Doctor": "", "Patient": " patient"}.get(who, " other")
        out.append(f'<div class="bubble{kind}"><span class="who">{html.escape(who)}</span>'
                   f'<span class="t">{_clock(get("start"))}</span><div class="text">{html.escape(get("text"))}</div></div>')
    st.markdown("".join(out), unsafe_allow_html=True)


def _clock(seconds):
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def time_ago(stamp):
    try:
        then = datetime.fromisoformat(stamp)
    except (TypeError, ValueError):
        return stamp or ""
    if then.date() == datetime.now().date():
        return "today " + then.strftime("%H:%M")
    return then.strftime("%d %b")


def visit_time(stamp):
    try:
        return datetime.fromisoformat(stamp).strftime("%d %b %Y, %H:%M")
    except (TypeError, ValueError):
        return stamp or ""


def month_year(stamp):
    try:
        return datetime.fromisoformat(stamp).strftime("%b %Y")
    except (TypeError, ValueError):
        return ""


# ---------- Note view ----------
def soap_view(note):
    n = note if isinstance(note, dict) else note.model_dump()
    s, o, a, p = n["subjective"], n["objective"], n["assessment"], n["plan"]
    st.markdown(f'<div class="cc"><div class="eyebrow">Chief complaint</div><div>{html.escape(n["chief_complaint"])}</div></div>',
                unsafe_allow_html=True)
    st.markdown("**Subjective**")
    st.markdown(s["history_of_present_illness"])
    _bullets("Symptoms", s["symptoms"])
    if s.get("duration"):
        st.markdown(f"*Duration:* {s['duration']}")
    _bullets("Past history", s["past_history"])
    _bullets("Current medications", s["current_medications"])
    _bullets("Allergies", s["allergies"])
    st.markdown("**Objective**")
    if not (o["vitals"] or o["examination_findings"]):
        st.caption("Not recorded.")
    _bullets("Vitals", o["vitals"])
    _bullets("Examination", o["examination_findings"])
    st.markdown("**Assessment**")
    if not (a["provisional_diagnosis"] or a["differential_diagnosis"]):
        st.caption("Not recorded.")
    _bullets("Provisional diagnosis", a["provisional_diagnosis"])
    _bullets("Differential diagnosis", a["differential_diagnosis"])
    st.markdown("**Plan**")
    if p["medications"]:
        meds = pd.DataFrame(p["medications"], columns=MED_COLUMNS).fillna("")
        st.dataframe(meds.rename(columns=str.title), hide_index=True, width="stretch")
    _bullets("Investigations", p["investigations"])
    _bullets("Advice", p["advice"])
    if p.get("follow_up"):
        st.markdown(f"*Follow-up:* {p['follow_up']}")


def _bullets(title, items):
    if items:
        st.markdown(f"*{title}:*\n" + "\n".join(f"- {x}" for x in items))


def rx_preview(note, patient, when):
    n = note if isinstance(note, dict) else note.model_dump()
    doctor = html.escape(DOCTOR_NAME + (f", {DOCTOR_DEGREE}" if DOCTOR_DEGREE else ""))
    reg = f"Reg. no. {html.escape(DOCTOR_REG_NO)}" if DOCTOR_REG_NO else "Set DOCTOR_REG_NO in .env"
    meds = "".join(
        f'<div class="rx-med"><span><b>{html.escape(m["name"])}</b> {html.escape(m.get("dose") or "")}</span>'
        f'<span>{html.escape(" · ".join(x for x in (m.get("frequency"), m.get("duration")) if x))}</span></div>'
        for m in n["plan"]["medications"]
    ) or '<div class="muted">No medicines prescribed.</div>'
    dx = ", ".join(n["assessment"]["provisional_diagnosis"]) or "—"
    advice = "<br>".join(html.escape(x) for x in n["plan"]["advice"])
    follow = html.escape(n["plan"].get("follow_up") or "")
    st.markdown(
        f'<div class="rx"><div class="rx-head"><div><b>{doctor}</b>{reg}</div>'
        f'<div style="text-align:right">{html.escape(str(when)[:10])}<br>{html.escape(patient["name"])}, '
        f'{html.escape(patient_meta(patient))}</div></div>'
        f'<div style="font-size:13px;margin-top:10px"><b>Dx:</b> {html.escape(dx)}</div>'
        f'<div class="rx-symbol">Rx</div>{meds}'
        + (f'<div style="font-size:13px;margin-top:10px"><b>Advice:</b><br>{advice}</div>' if advice else "")
        + (f'<div style="font-size:13px;margin-top:6px"><b>Review:</b> {follow}</div>' if follow else "")
        + '<div style="text-align:right;margin-top:24px;font-size:12px;color:#5E6E6A">Signature ________________</div></div>',
        unsafe_allow_html=True,
    )


# ---------- Note editor ----------
def note_editor(note, key, submit_label="Approve and save"):
    """Editable form for the note. Returns the doctor's SOAPNote when submitted and valid, else None."""
    n = note if isinstance(note, dict) else note.model_dump()
    s, o, a, p = n["subjective"], n["objective"], n["assessment"], n["plan"]
    with st.form(f"note-{key}", border=False):
        cc = st.text_input("Chief complaint", n["chief_complaint"])
        st.markdown("**Subjective**")
        hpi = st.text_area("History of present illness", s["history_of_present_illness"], height=100)
        col1, col2 = st.columns(2)
        symptoms = col1.text_area("Symptoms (one per line)", _lines(s["symptoms"]))
        duration = col2.text_input("Duration", s.get("duration") or "")
        past = col2.text_area("Past history", _lines(s["past_history"]), height=68)
        col1, col2 = st.columns(2)
        current_meds = col1.text_area("Current medications", _lines(s["current_medications"]))
        allergies = col2.text_area("Allergies", _lines(s["allergies"]))
        st.markdown("**Objective**")
        col1, col2 = st.columns(2)
        vitals = col1.text_area("Vitals", _lines(o["vitals"]))
        exam = col2.text_area("Examination", _lines(o["examination_findings"]))
        st.markdown("**Assessment**")
        col1, col2 = st.columns(2)
        diagnosis = col1.text_area("Provisional diagnosis", _lines(a["provisional_diagnosis"]))
        differential = col2.text_area("Differential diagnosis", _lines(a["differential_diagnosis"]))
        st.markdown("**Plan**")
        meds = st.data_editor(
            pd.DataFrame(p["medications"] or [], columns=MED_COLUMNS).fillna(""),
            num_rows="dynamic", hide_index=True, width="stretch", key=f"meds-{key}",
            column_config={c: st.column_config.TextColumn(c.title()) for c in MED_COLUMNS},
        )
        col1, col2 = st.columns(2)
        investigations = col1.text_area("Investigations", _lines(p["investigations"]))
        advice = col2.text_area("Advice", _lines(p["advice"]))
        follow_up = st.text_input("Follow-up", p.get("follow_up") or "")
        submitted = st.form_submit_button(submit_label, type="primary")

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
    except Exception as e:
        st.error(f"Couldn't save the note: {e}")
        return None


def _lines(items):
    return "\n".join(items)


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
def _date(when):
    return when.strftime("%d %b %Y") if isinstance(when, datetime) else str(when)[:10]


def pdf_button(note, patient, when, reviewed, key, label="Download note (PDF)"):
    visit = _date(when)
    st.download_button(label, export.note_pdf(note, patient, visit, reviewed),
                       file_name=f"note_{patient['name'].replace(' ', '_')}_{visit.replace(' ', '')}.pdf",
                       mime="application/pdf", key=f"pdf-{key}", width="stretch")


def rx_button(note, patient, when, reviewed, key, label="Prescription (PDF)"):
    visit = _date(when)
    st.download_button(label, export.prescription_pdf(note, patient, visit, reviewed),
                       file_name=f"rx_{patient['name'].replace(' ', '_')}_{visit.replace(' ', '')}.pdf",
                       mime="application/pdf", key=f"rx-{key}", width="stretch")
