import hashlib
import html
import os
import sys
import tempfile
from pathlib import Path

import streamlit as st

# Streamlit puts ui/ on the import path, not the repo root. Add the root so
# `app` (the backend package) can be imported. Run from the repo root:
#   streamlit run ui/streamlit_app.py
UI_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(UI_DIR.parent))

from app.core.logging import setup_logging  # noqa: E402
from app.services import transcription  # noqa: E402
from app.services.notes import generate_clinical_summary  # noqa: E402

setup_logging()

st.set_page_config(page_title="CliniScan AI", page_icon="🩺", layout="centered")

# ---------- Styling ----------
st.markdown(f"<style>{(UI_DIR / 'styles.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

# ---------- Header ----------
st.markdown('<p class="brand-title">🩺 CliniScan AI</p>', unsafe_allow_html=True)
st.markdown('<p class="brand-sub">AI-powered clinical documentation, generated from your voice.</p>', unsafe_allow_html=True)
st.markdown("""
<div class="waveform">
    <span style="animation-delay:0s"></span><span style="animation-delay:0.1s"></span>
    <span style="animation-delay:0.2s"></span><span style="animation-delay:0.3s"></span>
    <span style="animation-delay:0.4s"></span><span style="animation-delay:0.5s"></span>
    <span style="animation-delay:0.6s"></span><span style="animation-delay:0.7s"></span>
    <span style="animation-delay:0.8s"></span><span style="animation-delay:0.9s"></span>
</div>
""", unsafe_allow_html=True)

# ---------- Model ----------
@st.cache_resource
def load_model():
    return transcription.load_model()

model = load_model()

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("**Consultation settings**")
    language_label = st.selectbox(
        "Consultation language",
        list(transcription.LANGUAGES),
        index=list(transcription.LANGUAGES).index("Hindi / Hinglish"),
        help="Hindi / Hinglish gives a Roman-script transcript with English medical terms. "
             "English translates Hindi speech into English.",
    )
    language = transcription.LANGUAGES[language_label]

# ---------- Intake ----------
st.markdown('<p class="section-label">Consultation Intake</p>', unsafe_allow_html=True)

tab_upload, tab_record = st.tabs(["📁 Upload Audio", "🎙️ Record Live"])

audio_source = None

with tab_upload:
    uploaded_file = st.file_uploader("Upload consultation audio", type=["wav", "mp3", "m4a"], label_visibility="collapsed")
    if uploaded_file is not None:
        audio_source = uploaded_file

with tab_record:
    recorded_audio = st.audio_input("Record consultation")
    if recorded_audio is not None:
        audio_source = recorded_audio


def run_pipeline(audio_bytes, suffix, language):
    """Transcribe + summarise. Results are cached per audio + settings so
    Streamlit reruns (any widget click) don't redo the whole pipeline."""
    key = f"{hashlib.sha256(audio_bytes).hexdigest()}|{language}"
    cache = st.session_state.setdefault("results", {})
    if key in cache:
        return cache[key]

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(audio_bytes)
        temp_audio_path = temp_file.name
    try:
        with st.spinner("Transcribing consultation..."):
            result = transcription.transcribe(model, temp_audio_path, language=language,
                                             initial_prompt=transcription.MEDICAL_PROMPT)
    finally:
        os.remove(temp_audio_path)

    summary, error = None, None
    if result.text.strip():
        try:
            with st.spinner("Generating clinical summary..."):
                summary = generate_clinical_summary(result.text)
        except Exception as e:
            error = str(e)

    cache[key] = (result, summary, error)
    return cache[key]


# ---------- Transcription ----------
if audio_source is not None:
    audio_bytes = audio_source.getvalue()
    suffix = os.path.splitext(getattr(audio_source, "name", "") or "")[1] or ".wav"

    st.audio(audio_bytes)

    result, clinical_summary, summary_error = run_pipeline(audio_bytes, suffix, language)

    # Display transcript
    st.markdown(
        '<p class="section-label">Transcript</p>',
        unsafe_allow_html=True
    )
    st.caption(
        f"Language: {result.language} ({result.language_probability:.0%}) · "
        f"{result.duration:.0f}s of audio · transcribed in {result.seconds_taken:.1f}s"
    )

    if not result.segments:
        st.warning("No speech detected in this audio.")

    for segment in result.segments:
        st.markdown(
            f"""
            <div class="transcript-card">
                <span class="transcript-time">
                    {segment.start:.1f}s – {segment.end:.1f}s
                </span>
                <span class="transcript-text">
                    {html.escape(segment.text)}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Display AI summary
    st.markdown(
        '<p class="section-label">Clinical Summary</p>',
        unsafe_allow_html=True,
    )

    if summary_error:
        st.error(f"Couldn't generate the summary: {summary_error}")
    elif clinical_summary:
        st.markdown(clinical_summary)
