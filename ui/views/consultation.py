import hashlib
import html
import os
import tempfile
import time

import streamlit as st

import shared
from app.db import repository
from app.services import pipeline

settings = shared.settings()
patient = shared.current_patient()

# ---------- Choose the patient first ----------
if not patient:
    shared.header("New consultation", "Who is the patient?")
    with shared.card("pick"):
        patients = repository.list_patients()
        col1, col2 = st.columns([3, 1], vertical_alignment="bottom")
        pick = col1.selectbox("Patient", [p["id"] for p in patients], index=None, placeholder="Search by name",
                              format_func=lambda i: next(f"{p['name']} · {shared.patient_meta(p)}" for p in patients if p["id"] == i))
        if col2.button("Continue", type="primary", disabled=pick is None, width="stretch"):
            st.session_state["patient_id"] = pick
            st.rerun()
        if st.button("Add a new patient", icon=":material/person_add:"):
            st.session_state["open_add_patient"] = True
            st.switch_page(shared.PAGES["patients"])
    st.stop()

# ---------- Patient + settings ----------
with shared.card("patient"):
    col1, col2 = st.columns([5, 1], vertical_alignment="center")
    with col1:
        shared.patient_banner(patient)
    if col2.button("Change", width="stretch"):
        st.session_state.pop("patient_id")
        st.rerun()
    shared.settings_controls()
settings = shared.settings()

model = shared.whisper_model()
diarizer, diarization_error = shared.diarization_pipeline()
analyzer = shared.phi_analyzer()

left, right = st.columns([3, 2], gap="medium")
with left, shared.card("record"):
    st.markdown('<p class="card-title">Record the consultation</p>', unsafe_allow_html=True)
    st.caption("Speak normally with the patient. Mixing Hindi and English is fine. Audio is deleted once the note is written.")
    intake = st.session_state.setdefault("intake", 0)
    tab_record, tab_upload = st.tabs(["Record", "Upload audio"])
    audio = None
    with tab_record:
        recorded = st.audio_input("Record", key=f"rec-{intake}", label_visibility="collapsed")
        audio = recorded or audio
    with tab_upload:
        uploaded = st.file_uploader("Audio file", type=["wav", "mp3", "m4a"], key=f"up-{intake}",
                                    label_visibility="collapsed")
        audio = uploaded or audio
    if diarization_error:
        st.warning("Speaker labels are off: the diarization model isn't available (see the README for the "
                   "Hugging Face setup). Everything else works.", icon=":material/info:")

with right, shared.card("steps"):
    st.markdown('<p class="card-title">After you stop</p>', unsafe_allow_html=True)
    steps_box = st.empty()
    steps_box.markdown(shared.steps_html(), unsafe_allow_html=True)

if audio is None:
    st.stop()

audio_bytes = audio.getvalue()
key = "|".join([hashlib.sha256(audio_bytes).hexdigest()[:16], str(settings["language"]), settings["provider"],
                str(patient["id"])])
processed = st.session_state.setdefault("processed", {})
if key in processed:
    st.success("This recording is already processed.")
    if st.button("Open the note", type="primary"):
        st.session_state["review_id"] = processed[key]
        st.switch_page(shared.PAGES["review"])
    st.stop()

# ---------- Run the pipeline, showing each step ----------
progress = {"done": set(), "times": {}, "details": {}, "active": None, "t0": time.perf_counter()}
STEP_OF = {"transcription": "transcription", "diarization": "diarization", "roles": "diarization",
           "redaction": "redaction", "soap_note": "soap_note", "review": "review"}


def on_stage(name):
    step = STEP_OF.get(name)
    if step is None or step == progress["active"]:
        return
    now = time.perf_counter()
    if progress["active"]:
        prev = progress["active"]
        progress["done"].add(prev)
        progress["times"][prev] = progress["times"].get(prev, 0) + now - progress["t0"]
    progress["active"], progress["t0"] = step, now
    steps_box.markdown(shared.steps_html(progress["done"], step, progress["times"], progress["details"]),
                       unsafe_allow_html=True)


suffix = os.path.splitext(getattr(audio, "name", "") or "")[1] or ".wav"
with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
    f.write(audio_bytes)
    path = f.name
start = time.perf_counter()
try:
    result = pipeline.process_audio(
        path, model, diarizer, language=settings["language"], analyzer=analyzer, provider=settings["provider"],
        known_names=[patient["name"]], on_stage=on_stage,
    )
finally:
    os.remove(path)

if not result.utterances:
    steps_box.markdown(shared.steps_html(), unsafe_allow_html=True)
    st.warning("No speech detected in this recording. Try again closer to the microphone.")
    st.stop()

progress["details"]["redaction"] = f"Hidden from the AI: {shared.masked_summary(result.redaction.counts)}"
if result.speaker_count:
    progress["details"]["diarization"] = f"{result.speaker_count} speakers, Doctor and Patient labelled"
on_stage("soap_note")
pipeline.generate_note(result, provider=settings["provider"])
on_stage("review")

consultation_id = repository.save_consultation(
    patient["id"], result, language=settings["language"], llm_provider=settings["provider"],
    note_seconds=time.perf_counter() - start,
)
processed[key] = consultation_id
st.session_state["review_id"] = consultation_id
st.session_state["intake"] += 1
if result.note_error:
    st.error(f"The transcript is saved, but the note couldn't be written: {html.escape(result.note_error)}")
    if st.button("Open the visit", type="primary"):
        st.switch_page(shared.PAGES["review"])
    st.stop()
st.switch_page(shared.PAGES["review"])
