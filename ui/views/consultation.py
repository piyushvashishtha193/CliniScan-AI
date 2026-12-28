import hashlib
import logging
import os
import tempfile
import time

import streamlit as st

import shared
from app.api.models import models
from app.core.config import DEMO_MODE, LIGHT_MODE
from app.db import repository
from app.services import llm, pipeline


class DemoAudio:
    """Looks like an uploaded file, so the demo clip goes through the same path."""

    def __init__(self, path, language="en", transcript=None):
        self.name, self._bytes = path.name, path.read_bytes()
        self.language, self.transcript = language, transcript

    def getvalue(self):
        return self._bytes


def demo_visit(intake, patient):
    """Light version: this server is too small for the speech models, so the visits are already turned into text."""
    clip, transcript, language, about = shared.demo_visit(patient)
    shared.sheet_title("Demo visit", about)
    st.audio(str(clip))
    if st.button("Write the note from this visit", type="primary", icon=":material/play_circle:", key=f"demo-{intake}"):
        st.session_state["use_demo"] = intake
    box = st.empty()
    if st.session_state.get("use_demo") != intake:
        box.info("**This recording was processed earlier.** Whisper and pyannote turned it into text and separated the two voices "
                 "on a laptop, because this free server is too small for them. Everything after that runs live when you press "
                 "the button: hiding personal details, finding out who the doctor is, and writing the note.",
                 icon=":material/history:")
        return None, box
    # On a phone the steps are further down, so say here that something is happening
    box.info("**Writing the note.** This usually takes 10 to 30 seconds.", icon=":material/hourglass_top:")
    return DemoAudio(clip, language, transcript), box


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
    shared.choose_patient("consultation", "New consultation",
                          "Choose the patient first, so the visit goes into the right record." if LIGHT_MODE else
                          "Choose the patient before you record, so the visit goes into the right record.")
    st.stop()

# ---------- Patient and settings ----------
shared.chosen_patient("consultation", patient, "Play the demo visit, then press the button to get its note." if LIGHT_MODE else
                      "Ask for consent and tick the box, then record the visit or upload a recording.")

left, right = st.columns([7, 5], gap="medium")
with left, shared.card("record"):
    intake = st.session_state.setdefault("intake", 0)  # a new number clears the recorder after each visit
    agreed, box = False, None
    if LIGHT_MODE:
        settings = shared.settings()
        audio, box = demo_visit(intake, patient)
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

problem = None if DEMO_MODE else llm.problem(settings["provider"])  # a visitor can't do anything about it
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

if box and (key in processed or key in failed):
    box.empty()  # nothing is running
if key in processed and repository.get_consultation(processed[key]):
    st.success("This recording is already in the patient's record.")
    st.button("Open the note", type="primary", on_click=shared.go, args=("review", processed[key]))
    st.stop()

if key in failed:  # wait for the doctor, instead of trying again on every click
    st.error(failed[key], icon=":material/error:")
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
        failed[key] = "No speech was heard in this recording."
except Exception:  # unreadable audio, out of memory, ...
    logging.getLogger("cliniscan.ui").exception("Processing failed.")
    failed[key] = "This recording couldn't be processed."
finally:
    os.remove(path)
if key in failed:
    st.rerun()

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
