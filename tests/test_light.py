"""The light version for Streamlit Community Cloud: no speech models, demo visit from a saved transcript."""

import io
import json
import re
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.services import cloud_listening, llm, pipeline, rag

ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPT = ROOT / "samples" / "demo_transcript.json"
HINGLISH = ROOT / "samples" / "demo_hinglish.json"
RAMESH = ROOT / "samples" / "demo_ramesh.json"


@pytest.fixture
def fake_llm(monkeypatch):
    prompts = []

    def generate(prompt, stage="llm", **kwargs):
        prompts.append(prompt)
        if stage == "llm_roles":
            return '{"SPEAKER_00": "Doctor", "SPEAKER_01": "Patient"}'
        return json.dumps({"chief_complaint": "Diarrhoea", "subjective": {"history_of_present_illness": "Three days"},
                           "objective": {}, "assessment": {}, "plan": {}})

    monkeypatch.setattr(llm, "generate", generate)
    return prompts


def test_everything_after_the_transcript_runs(fake_llm):
    stages = []
    result = pipeline.run_transcript(TRANSCRIPT, on_stage=stages.append)
    assert stages == ["redaction", "roles", "soap_note"]
    assert {u.speaker for u in result.utterances} == {"Doctor", "Patient"}
    assert result.note.chief_complaint == "Diarrhoea" and result.transcription.duration == 75


def test_names_in_a_saved_transcript_are_masked(fake_llm, tmp_path):
    saved = json.loads(TRANSCRIPT.read_text(encoding="utf-8"))
    saved["utterances"][1]["text"] = "Mera naam Sunita Sharma hai, number 98290 45127."
    path = tmp_path / "t.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    result = pipeline.run_transcript(path, patient_name="Anita Rao")
    assert "<PERSON_1>" in result.labelled_text() and "Sunita Sharma" in result.labelled_text(redacted=False)
    assert not any(secret in prompt for prompt in fake_llm for secret in ("Sunita", "Sharma", "98290"))


def test_hinglish_visit_hides_the_name_and_the_phone_number(fake_llm):
    said = json.loads(HINGLISH.read_text(encoding="utf-8"))["utterances"]
    assert "sunita varma" in " ".join(u["text"] for u in said)  # Whisper's spelling
    result = pipeline.run_transcript(HINGLISH, patient_name="Sunita Verma")
    assert result.redaction.counts == {"PERSON": 1, "PHONE": 1}  # and no everyday word is taken for a name
    [phone] = [v for tag, v in result.redaction.mapping.items() if tag.startswith("<PHONE")]
    assert not any(secret in prompt for prompt in fake_llm for secret in ("sunita", "varma", phone))
    assert "130 by 80" in fake_llm[-1] and "etformin 500" in fake_llm[-1]  # medical numbers stay


def test_ramesh_has_no_allergy_and_his_name_is_hidden(fake_llm):
    result = pipeline.run_transcript(RAMESH, patient_name="Ramesh Gupta")
    assert result.note.subjective.allergies == []  # "koi allergy nahi hai", and then the prescription
    assert result.redaction.counts == {"PERSON": 1} and "amesh" not in " ".join(fake_llm)
    assert all(said in fake_llm[-1] for said in ("156 bata 94", "amlodipine", "telmisartan 40 mg", "creatinine aur potassium"))


@pytest.fixture
def light_page(fake_llm, monkeypatch, tmp_path):
    """Opens the consultation page of the light version on a patient, and gives the running app."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    from app.api import models
    from app.core import config
    from app.db import database, repository
    from app.services import transcription

    for module in (config, models):
        monkeypatch.setattr(module, "LIGHT_MODE", True)
    monkeypatch.setattr(models.Models, "warm_up", lambda self: None)
    monkeypatch.setattr(models.Models, "analyzer", None)
    monkeypatch.setattr(transcription, "load_model", lambda *a: pytest.fail("the light version must not load Whisper"))
    monkeypatch.setattr(llm, "problem", lambda provider: None)
    monkeypatch.setattr(database, "DB_PATH", str(tmp_path / "ui.db"))
    database.init_db()

    def open_page(name, sex="F", **state):
        patient = repository.create_patient(name, 40, sex)
        app = AppTest.from_file(str(ROOT / "ui" / "streamlit_app.py"), default_timeout=20)
        for key, value in {"patient_id": patient, "go_to": "consultation", "intake": 0, **state}.items():
            app.session_state[key] = value
        app.run()
        assert not app.exception, app.exception
        return app, patient

    return open_page


def text_of(app):
    return " ".join(x.value for x in (*app.markdown, *app.info, *app.warning, *app.error, *app.caption, *app.success))


def visits(patient):
    from app.db import repository

    return [repository.get_consultation(c["id"]) for c in repository.list_consultations(patient)]


@pytest.mark.parametrize("name, sex, about, language", [
    ("Sunita Verma", "F", "consultation with Sunita Verma, 70 seconds", "hi"), ("Ramesh Gupta", "M", "consultation with Ramesh Gupta, 70 seconds", "hi"),
    ("Aarav Mehta", "M", "in English", "en"),
    ("Asha Rao", "F", "consultation with Sunita Verma", "hi"), ("Ravi Rao", "M", "in English", "en"),  # new patients: chosen by sex
    ("Asha Rao", "Other", "consultation with Sunita Verma", "hi"), ("Asha Rao", None, "consultation with Sunita Verma", "hi")])
def test_a_sample_visit_gives_a_note(light_page, name, sex, about, language):
    new = name in ("Asha Rao", "Ravi Rao")
    app, _ = light_page(name, sex)
    assert bool(app.get("audio_input")) == new  # a new patient starts with the microphone, never with somebody else's visit
    app, patient = light_page(name, sex, use_demo=None, **{"how-2-0": "Use a sample"})
    page = text_of(app)
    assert "turned into text earlier" in page and about in page and not app.get("audio_input") and not app.get("file_uploader") and not app.tabs
    assert (f"goes into the record of {name}" in page) == new
    assert "Write the note" in {b.label for b in app.button}
    app.session_state["use_demo"] = app.session_state["intake"]  # what the button does; AppTest goes back to Home on a click
    app.session_state["how-2-0"] = "Use a sample"
    app.session_state["go_to"] = "consultation"
    app.run()
    assert not app.exception, app.exception
    [visit] = visits(patient)
    assert visit["soap"]["chief_complaint"] == "Diarrhoea" and visit["language"] == language and not visit["consent_at"]


def recording(seconds=3.0, volume=0.3, rate=16000):
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((np.sin(np.arange(int(seconds * rate)) / 9) * volume * 32767).astype("<i2").tobytes())
    return out.getvalue()


HEARD = {"language": "hi", "lines": [
    {"start": 0, "speaker": "Doctor", "text": "Namaste, kya takleef hai?"},
    {"start": 1, "speaker": "Patient", "text": "Mera naam Asha Rao hai."}, {"start": 1.5, "speaker": "Patient", "text": "दो दिन से बुखार है."},
    {"start": 1.2, "speaker": "Doctor", "text": "Dolo 650, din mein do baar."}, {"start": 99, "speaker": "Patient", "text": " "}]}


@pytest.fixture
def gemini_hears(monkeypatch, fake_llm):
    """Gemini's answer to the recording: a dict, a string, or an error. Returns the calls, and the prompts of the later steps are in fake_llm."""
    calls, note = [], llm.generate

    def hears(answer):
        def generate(prompt, stage="llm", **kwargs):
            if stage != "listening":
                assert "audio" not in kwargs
                return note(prompt, stage, **kwargs)
            calls.append(kwargs)
            if isinstance(answer, Exception):
                raise answer
            return answer if isinstance(answer, str) else json.dumps(answer)

        monkeypatch.setattr(llm, "generate", generate)
        return calls

    return hears


def test_own_recording_becomes_a_masked_note(gemini_hears, fake_llm):
    calls, stages = gemini_hears(HEARD), []
    result = pipeline.run_cloud_recording(recording(), patient_name="Asha Rao", on_stage=stages.append)
    assert stages == ["transcription", "redaction", "soap_note"] and result.role_method == "cloud" and result.speaker_count == 2
    assert [u.speaker for u in result.utterances] == ["Doctor", "Patient", "Doctor"]  # two lines of one person are one turn
    assert "do din se bukhaar" in result.utterances[1].text.lower()
    times = [t for u in result.utterances for t in (u.start, u.end)]
    assert times == sorted(times) and times[-1] == pytest.approx(3)  # never backwards, never after the end
    assert len(calls) == 1 and calls[0]["provider"] == "gemini" and calls[0]["audio"][:4] == b"RIFF"
    assert len(fake_llm) == 1 and "Asha" not in fake_llm[0] and "<PERSON_1>" in fake_llm[0]


def test_long_recordings_are_cut_and_silence_is_not_sent(gemini_hears):
    calls = gemini_hears(HEARD)
    short, seconds = cloud_listening.shorten(recording(100, rate=8000))
    assert seconds == 90 and len(short) == pytest.approx(90 * 8000 * 2, abs=100)
    assert cloud_listening.shorten(recording(3))[1] == 3
    result = pipeline.run_cloud_recording(recording(volume=0.002))
    assert result.utterances == [] and not calls


@pytest.mark.parametrize("answer", ["Sure! Here it is: {oops", {"lines": [{"speaker": "Nurse", "text": "Hello"}]}, {"text": "Hello"}, []])
def test_an_unusable_transcript_is_an_error_and_not_a_note(gemini_hears, answer):
    gemini_hears(answer)
    with pytest.raises(llm.AIError):
        pipeline.run_cloud_recording(recording())


def test_the_recording_goes_to_gemini_but_not_into_the_trace(monkeypatch, tmp_path):
    asked = {}

    class Client:
        class models:  # noqa: N801
            @staticmethod
            def generate_content(model, contents, config):
                asked.update(contents=contents, config=config)
                return SimpleNamespace(text='{"lines": []}', usage_metadata=None)

    monkeypatch.setattr(llm, "_get_client", lambda: Client)
    traced = []
    monkeypatch.setattr(llm, "_trace", lambda *a, **k: traced.append(repr((a, k))))
    wav = recording()
    assert cloud_listening.listen(wav)[1] == []
    text, audio = asked["contents"]
    assert "word for word" in text["text"] and audio == {"inline_data": {"data": wav, "mime_type": "audio/wav"}}
    assert asked["config"]["http_options"]["timeout"] == cloud_listening.TIMEOUT * 1000
    assert traced and "RIFF" not in "".join(traced)


@pytest.fixture
def microphone(monkeypatch):
    streamlit = pytest.importorskip("streamlit")

    def record(wav):
        def audio_input(*args, disabled=False, **kwargs):
            return None if disabled else SimpleNamespace(name="audio.wav", getvalue=lambda: wav)

        monkeypatch.setattr(streamlit, "audio_input", audio_input)

    return record


def test_visitor_records_a_visit(light_page, gemini_hears, microphone):
    gemini_hears(HEARD)
    microphone(recording())
    app, patient = light_page("Asha Rao")
    assert "your recording goes to Google" in text_of(app) and "then tick the box" in text_of(app) and not visits(patient)
    assert "Mera naam Asha Rao hai." in text_of(app)  # the lines to read aloud, with the patient's name, so there is no wrong-patient warning
    app, patient = light_page("Asha Rao", **{"consent-2-0": True})
    [visit] = visits(patient)
    assert visit["soap"] and visit["consent_at"] and visit["role_method"] == "cloud" and visit["language"] == "hi"
    assert app.session_state["own_recordings"] == 1
    page = text_of(app)
    assert "Written down by Google" in page and "Gemini heard the recording itself" in page


def test_a_recording_that_was_cut_says_so(light_page, gemini_hears, microphone):
    gemini_hears(HEARD)
    for patient, seconds in enumerate((100, 60), 1):
        microphone(recording(seconds, rate=8000))
        app, _ = light_page(f"Asha Rao {seconds}", **{f"consent-{patient}-0": True})
        assert ("longer than 90 seconds" in text_of(app)) == (seconds > 90)


@pytest.mark.parametrize("answer, wav, message", [
    (llm.AIError(), recording(), "The AI can't listen right now"), (HEARD, recording(volume=0), "No speech was heard"),
    (HEARD, b"not a recording", "couldn't be processed")])
def test_visitor_is_told_what_went_wrong(light_page, gemini_hears, microphone, answer, wav, message):
    gemini_hears(answer)
    microphone(wav)
    app, patient = light_page("Asha Rao", **{"consent-1-0": True})
    assert message in text_of(app) and not visits(patient)
    assert "Use a sample" in str(app.get("button_group"))  # and the way out is on the same page


def test_a_visitor_cannot_use_up_the_free_limit(light_page, gemini_hears, microphone):
    calls = gemini_hears(HEARD)
    microphone(recording())
    app, patient = light_page("Asha Rao", own_recordings=5, **{"consent-1-0": True})
    assert "please use a sample now" in text_of(app) and not calls and not visits(patient)


def test_onnx_embedder_gives_unit_vectors_in_order():
    class Tokenizer:
        def encode_batch(self, texts):
            return [SimpleNamespace(ids=[len(t)], attention_mask=[1], type_ids=[0]) for t in texts]

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]

        def run(self, _, inputs):
            assert set(inputs) == {"input_ids", "attention_mask"}  # only what the model asks for
            ids = inputs["input_ids"].astype("float32")
            return [np.stack([ids, np.ones_like(ids)], axis=-1)]

    embedder = rag.OnnxEmbedder()
    embedder._session, embedder._tokenizer = Session(), Tokenizer()
    vectors = embedder.encode("x" * n for n in range(1, 40))  # more than one batch
    assert vectors.shape == (39, 2) and np.allclose(np.linalg.norm(vectors, axis=1), 1)
    assert np.all(np.diff(vectors[:, 0]) > 0)


def test_long_reports_are_refused_on_a_small_server(tmp_path, monkeypatch):
    fpdf = pytest.importorskip("fpdf")
    pdf = fpdf.FPDF()
    for _ in range(3):
        pdf.add_page()
    pdf.output(str(tmp_path / "long.pdf"))
    monkeypatch.setattr(rag, "MAX_REPORT_PAGES", 2)
    with pytest.raises(rag.ReportError, match="This PDF has 3 pages, and only 2 can be read here. Save the pages you need"):
        rag.read_report(tmp_path / "long.pdf")


def test_light_requirements_match_the_full_ones():
    def pins(name):
        lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
        return dict(re.match(r"([\w.-]+)\s*(==\S+|@ \S+)", line).groups() for line in lines if re.match(r"[\w.-]+\s*(==|@ )", line))

    light, full = pins("ui/requirements.txt"), pins("requirements.txt")
    assert {k: v for k, v in light.items() if full.get(k) != v} == {}
    text = (ROOT / "ui" / "requirements.txt").read_text(encoding="utf-8")
    assert not re.search(r"^(torch|faster-whisper|pyannote|sentence-transformers)", text, re.MULTILINE)
