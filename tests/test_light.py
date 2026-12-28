"""The light version for Streamlit Community Cloud: no speech models, demo visit from a saved transcript."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.services import llm, pipeline, rag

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


@pytest.mark.parametrize("name, sex, about, language", [
    ("Sunita Verma", "F", "visit of Sunita Verma in Hinglish", "hi"), ("Ramesh Gupta", "M", "visit of Ramesh Gupta in Hinglish", "hi"),
    ("Aarav Mehta", "M", "in English", "en"),
    ("Asha Rao", "F", "visit of Sunita Verma", "hi"), ("Ravi Rao", "M", "in English", "en"),  # new patients: chosen by sex
    ("Asha Rao", "Other", "in Hinglish", "hi"), ("Asha Rao", None, "in Hinglish", "hi")])
def test_page_offers_only_the_demo_visit(fake_llm, monkeypatch, tmp_path, name, sex, about, language):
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
    patient = repository.create_patient(name, 40, sex)

    app = AppTest.from_file(str(ROOT / "ui" / "streamlit_app.py"), default_timeout=20)
    app.session_state["patient_id"] = patient
    app.session_state["go_to"] = "consultation"
    app.run()
    assert not app.exception, app.exception
    assert "processed earlier" in " ".join(i.value for i in app.info)
    assert not app.get("audio_input") and not app.get("file_uploader") and not app.tabs

    page = " ".join(m.value for m in app.markdown)
    assert about in page and not app.get("button_group")  # the voice fits the patient, and there is nothing to switch
    assert "Write the note from this visit" in {b.label for b in app.button}
    app.session_state["use_demo"] = app.session_state["intake"]  # what the button does; AppTest goes back to Home on a click
    app.session_state["go_to"] = "consultation"
    app.run()
    assert not app.exception, app.exception
    [visit] = repository.list_consultations(patient)
    assert visit["soap"]["chief_complaint"] == "Diarrhoea"
    assert repository.get_consultation(visit["id"])["language"] == language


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
