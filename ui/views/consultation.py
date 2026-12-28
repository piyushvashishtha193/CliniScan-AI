import hashlib
import logging
import os
import tempfile
import time

import streamlit as st

import shared
from app.api.models import models
from app.core.config import LIGHT_MODE
from app.db import repository
from app.services import llm, pipeline


class DemoAudio:
    """Looks like an uploaded file, so the demo clip goes through the same path."""

    def __init__(self, path, language="en", transcript=None):
        self.name, self._bytes = path.name, path.read_bytes()
        self.language, self.transcript = language, transcript

    def getvalue(self):
        return self._bytes


def demo_visit(intake, sex):
    """Light version: this server is too small for the speech models, so there are two visits, already turned into text."""
    clip, transcript, language, about = shared.DEMO_VISITS["M" if sex == "M" else "F"]
    shared.sheet_title("Demo visit", about)
    st.audio(str(clip))
    st.info("**This recording was processed earlier.** Whisper and pyannote turned it into text and separated the two voices "
            "on a laptop, because this free server is too small for them. Everything after that runs live when you press "
            "the button: hiding personal details, finding out who the doctor is, and writing the note.",
            icon=":material/history:")
    if st.button("Write the note from this visit", type="primary", icon=":material/play_circle:", key=f"demo-{intake}"):
        st.session_state["use_demo"] = intake
    return DemoAudio(clip, language, transcript) if st.session_state.get("use_demo") == intake else None


def consent_box(key, language):
    """Nobody is recorded without having agreed. The tick is asked again for every visit."""
    agreed = st.checkbox("**The patient agreed to be recorded**", key=key)
    ask = ("May we record this visit? An AI writes the note from it. Names and phone numbers are hidden first, and the recording "
           "is deleted afterwards." if language == "en" else
           "Kya hum yeh baatcheet record kar sakte hain? Isse AI note likhta hai. Naam aur phone number pehle chhupa diye jaate hain, "
           "aur recording baad mein delete ho jaati hai.")
    if not agreed:
        st.caption(f'Ask first, then tick the box to start. You could say: "{ask}"')
    return agreed


models.warm_up()  # in the background, while the doctor picks the patient and talks
patient = shared.open_patient("patient_id")

# ---------- Choose the patient first ----------
if not patient:
    shared.header("New consultation", "Choose the patient first, so the visit goes into the right record." if LIGHT_MODE else
                  "Choose the patient before you record, so the visit goes into the right record.")
    with shared.card("pick"):
        patients = {p["id"]: p for p in repository.list_patients()}
        if patients:
            col1, col2 = st.columns([4, 1], vertical_alignment="bottom")
            pick = col1.selectbox("Patient", list(patients), index=None, placeholder="Search by name",
                                  format_func=lambda i: ", ".join(x for x in (patients[i]["name"], shared.patient_meta(patients[i])) if x))
            col2.button("Continue", type="primary", disabled=pick is None, width="stretch", on_click=shared.go,
                        args=("consultation", pick))
        else:
            shared.sheet_title("No patients yet", "Add the first one to start.")
        if st.button("Add a new patient", icon=":material/person_add:", type="tertiary" if patients else "primary"):
            shared.add_patient(then="consultation")
    st.stop()

# ---------- Patient and settings ----------
col1, col2 = st.columns([5, 1.2], vertical_alignment="center")
with col1:
    shared.header(patient["name"], shared.patient_meta(patient), f'<div class="head-tags">{shared.tags(patient)}</div>')
col2.button("Change patient", width="stretch", on_click=shared.close, args=("consultation",))

left, right = st.columns([7, 5], gap="medium")
with left, shared.card("record"):
    intake = st.session_state.setdefault("intake", 0)  # a new number clears the recorder after each visit
    agreed = False
    if LIGHT_MODE:
        settings = shared.settings()
        audio = demo_visit(intake, patient["sex"])
    else:
        shared.sheet_title("Record the visit", "Talk as you normally would. The recording is deleted once the note is written.")
        shared.settings_controls()
        settings = shared.settings()
        agreed = consent_box(f"consent-{patient['id']}-{intake}", settings["language"])
        tab_record, tab_upload = st.tabs(["Record", "Upload a file"])
        with tab_record:
            audio = st.audio_input("Record", key=f"rec-{intake}", label_visibility="collapsed", disabled=not agreed)
        with tab_upload:
            uploaded = st.file_uploader("Audio file", type=["wav", "mp3", "m4a", "ogg", "webm"], key=f"up-{intake}",
                                        label_visibility="collapsed", disabled=not agreed)
            audio = (uploaded or audio) if agreed else None  # also if the tick is taken away again
            if shared.DEMO_CLIP.exists():
                if st.button("Use the demo recording", icon=":material/play_circle:", key=f"demo-{intake}"):
                    st.session_state["use_demo"] = intake
                st.caption("A 75 second mock consultation in English, from PriMock57 (CC BY 4.0).")
            if st.session_state.get("use_demo") == intake and audio is None:
                audio = DemoAudio(shared.DEMO_CLIP)

# In the light version the first two steps are finished before the visitor arrives.
earlier = {"transcription": "Done earlier, on a laptop", "diarization": "Done earlier, on a laptop"} if LIGHT_MODE else {}
with right, shared.card("steps"):
    shared.sheet_title("What happens next")
    steps_box = st.empty()
    steps_box.markdown(shared.steps_html(set(earlier), details=earlier), unsafe_allow_html=True)

problem = llm.problem(settings["provider"])
if problem:
    st.warning(f"{problem} You can still record: the conversation is saved, and the note can be written later.",
               icon=":material/info:")
if models.diarizer_error:
    st.warning("Doctor and patient can't be told apart right now, because the speaker model didn't load. The README has the "
               "Hugging Face setup. Everything else works.", icon=":material/info:")

if audio is None:
    st.stop()

# The demo clip in the full app is English: transcribing it as Hindi would translate it.
language = audio.language if isinstance(audio, DemoAudio) else settings["language"]
audio_bytes = audio.getvalue()
key = "|".join([hashlib.sha256(audio_bytes).hexdigest()[:16], str(language), settings["provider"], str(patient["id"])])
processed = st.session_state.setdefault("processed", {})
failed = st.session_state.setdefault("failed", {})

if key in processed and repository.get_consultation(processed[key]):
    st.success("This recording is already in the patient's record.")
    st.button("Open the note", type="primary", on_click=shared.go, args=("review", processed[key]))
    st.stop()

if key in failed:  # wait for the doctor, instead of trying again on every click
    st.error(f"Couldn't process this recording: {failed[key]}", icon=":material/error:")
    st.caption("Check that the file plays, or try a WAV or MP3 file.")
    st.button("Try again", type="primary", on_click=failed.pop, args=(key, None))
    st.stop()

# ---------- Run the pipeline, showing each step ----------
progress = {"done": set(earlier), "times": {}, "active": None, "t0": time.perf_counter()}


def on_stage(name):
    step = "diarization" if name == "roles" else name
    if name == "roles" and LIGHT_MODE:
        return  # the voices were separated earlier; only the names Doctor and Patient are decided now
    if step == progress["active"] or step not in {k for k, *_ in shared.STEPS}:
        return
    now, previous = time.perf_counter(), progress["active"]
    if previous:
        progress["done"].add(previous)
        progress["times"][previous] = progress["times"].get(previous, 0) + now - progress["t0"]
    progress["done"].discard(step)
    progress["active"], progress["t0"] = step, now
    steps_box.markdown(shared.steps_html(progress["done"], step, progress["times"], earlier), unsafe_allow_html=True)


notice = st.info("Writing the note. Keep this page open until the note appears." if models.ready else
                 "Getting ready. This takes a little longer the first time. Keep this page open." if LIGHT_MODE else
                 "Getting the speech models ready. This takes a little longer the first time. Keep this page open.",
                 icon=":material/hourglass_top:")
suffix = os.path.splitext(audio.name or "")[1] or ".wav"
with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
    f.write(audio_bytes)
    path = f.name
try:
    if LIGHT_MODE:
        analyzer = models.analyzer
    else:
        whisper, diarizer, analyzer = models.whisper, models.diarizer, models.analyzer
    notice.info("Writing the note. Keep this page open until the note appears.", icon=":material/hourglass_top:")
    start = progress["t0"] = time.perf_counter()
    if LIGHT_MODE:
        result = pipeline.run_transcript(audio.transcript, analyzer=analyzer, provider=settings["provider"],
                                         patient_name=patient["name"], on_stage=on_stage)
    else:
        result = pipeline.run_consultation(
            path, whisper, diarizer, language=language, analyzer=analyzer, provider=settings["provider"],
            patient_name=patient["name"], on_stage=on_stage,
        )
    if not result.utterances:
        raise ValueError("no speech was heard in it")
except Exception as e:  # unreadable audio, out of memory, ...
    logging.getLogger("cliniscan.ui").exception("Processing failed.")
    failed[key] = str(e)
    st.rerun()
finally:
    os.remove(path)

consultation_id = repository.save_consultation(
    patient["id"], result, language=language, llm_provider=settings["provider"],
    # Without the speech models the time would look far too good, so the light version doesn't keep it.
    note_seconds=None if LIGHT_MODE else time.perf_counter() - start,
    consent=agreed and not isinstance(audio, DemoAudio),
)
processed[key] = consultation_id
st.session_state["intake"] += 1
shared.close("consultation")  # the next visit starts by choosing a patient again
shared.go("review", consultation_id)
st.rerun()
