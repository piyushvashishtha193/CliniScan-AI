import json
from types import SimpleNamespace

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from app.api import jobs, main  # noqa: E402
from app.db import database  # noqa: E402
from app.services import diarization, llm, rag  # noqa: E402
from app.services.diarization import SpeakerTurn  # noqa: E402
from tests.test_rag import REPORT_A, FakeEmbedder  # noqa: E402
from tests.test_transcription import FakeModel, fake_segment  # noqa: E402


class RunNow:
    """Stand-in for the thread pool: runs the job straight away."""
    def submit(self, fn, *args):
        fn(*args)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", str(tmp_path / "api.db"))
    monkeypatch.setattr(database, "INDEX_DIR", str(tmp_path / "idx"))
    monkeypatch.setattr(jobs, "_executor", RunNow())
    whisper = FakeModel([
        fake_segment(0.0, 1.5, "Kya hua?", [(0.0, 0.7, " Kya"), (0.7, 1.5, " hua?")]),
        fake_segment(2.0, 4.0, "Mera naam Ramesh hai, fever hai.", [
            (2.0, 2.3, " Mera"), (2.3, 2.6, " naam"), (2.6, 3.0, " Ramesh"), (3.0, 3.2, " hai,"),
            (3.2, 3.6, " fever"), (3.6, 4.0, " hai.")]),
    ])
    monkeypatch.setattr(main, "models", SimpleNamespace(whisper=whisper, diarizer=object(), analyzer=None,
                                                        embedder=FakeEmbedder()))
    monkeypatch.setattr(diarization, "diarize", lambda p, path: [SpeakerTurn(0, 1.8, "SPEAKER_00"),
                                                               SpeakerTurn(1.9, 4.2, "SPEAKER_01")])

    def fake_llm(prompt, stage="llm", **kwargs):
        if stage == "llm_roles":
            return '{"SPEAKER_00": "Doctor", "SPEAKER_01": "Patient"}'
        if stage == "llm_rag":
            return json.dumps({"answer": "HbA1c is 7.8%.", "citations": [1]})
        return json.dumps({"chief_complaint": "Fever", "subjective": {"history_of_present_illness": "<PERSON_1> has fever"},
                           "objective": {}, "assessment": {}, "plan": {}})

    monkeypatch.setattr(llm, "generate", fake_llm)
    monkeypatch.setattr(rag, "read_report", lambda path: REPORT_A)
    with TestClient(main.app) as c:
        yield c


def test_consultation_flow(client):
    patient = client.post("/patients", json={"name": "Ramesh Sharma", "age": 45, "sex": "M"}).json()

    r = client.post("/consultations", data={"patient_id": patient["id"], "consent": True, "language": "hi", "provider": "gemini"},
                    files={"audio": ("visit.wav", b"RIFF....", "audio/wav")})
    assert r.status_code == 202
    job = client.get(r.json()["status_url"]).json()
    assert job["status"] == "done", job

    c = client.get(f"/consultations/{job['consultation_id']}").json()
    assert [u["speaker"] for u in c["transcript"]] == ["Doctor", "Patient"]
    assert "Ramesh" not in c["redacted_transcript"]
    assert c["soap"]["subjective"]["history_of_present_illness"] == "Ramesh Sharma has fever"  # "Ramesh" shares the patient's full-name tag

    history = client.get(f"/patients/{patient['id']}/consultations").json()
    assert len(history) == 1
    assert client.get("/patients").json()[0]["consultations"] == 1


def test_report_upload_and_question(client):
    patient = client.post("/patients", json={"name": "Ramesh Sharma"}).json()
    r = client.post(f"/patients/{patient['id']}/reports", files={"report": ("lab.pdf", b"%PDF", "application/pdf")})
    assert r.status_code == 201 and r.json()["chunks"] >= 1

    answer = client.post(f"/patients/{patient['id']}/ask", json={"question": "HbA1c kitna hai?"}).json()
    assert answer["answer"] == "HbA1c is 7.8%."
    assert answer["sources"][0]["filename"] == "lab.pdf"


def test_validation_errors(client):
    assert client.get("/patients/999").status_code == 404
    assert client.post("/patients", json={"name": ""}).status_code == 422
    patient = client.post("/patients", json={"name": "A B"}).json()
    bad_type = client.post("/consultations", data={"patient_id": patient["id"], "consent": True},
                           files={"audio": ("notes.txt", b"x", "text/plain")})
    assert bad_type.status_code == 415
    bad_provider = client.post("/consultations", data={"patient_id": patient["id"], "consent": True, "provider": "openai"},
                               files={"audio": ("a.wav", b"x", "audio/wav")})
    assert bad_provider.status_code == 422
    assert client.get("/jobs/nope").status_code == 404


def test_consent_swap_sources_and_names(client, monkeypatch):
    patient = client.post("/patients", json={"name": "Sunita Verma"}).json()
    audio = {"audio": ("a.wav", b"x", "audio/wav")}
    refused = client.post("/consultations", data={"patient_id": patient["id"]}, files=audio)
    assert refused.status_code == 422 and "consent" in refused.json()["detail"]

    r = client.post("/consultations", data={"patient_id": patient["id"], "consent": True}, files=audio)
    cid = client.get(r.json()["status_url"]).json()["consultation_id"]
    c = client.get(f"/consultations/{cid}").json()
    assert c["consent_at"] and c["other_name"] == "Ramesh"  # the record is Sunita Verma's

    c = client.post(f"/consultations/{cid}/swap-speakers", json={}).json()
    assert [u["speaker"] for u in c["transcript"]] == ["Patient", "Doctor"] and c["role_method"] == "doctor"
    assert c["redacted_transcript"].startswith("Patient: ")

    monkeypatch.setattr(llm, "generate", lambda *a, **k: '{"items": [{"item": 1, "lines": [2]}]}')
    assert client.post(f"/consultations/{cid}/sources").json()["sources"]["Fever"] == {"lines": [1], "denied": False}

    assert client.post(f"/consultations/{cid}/sources?provider=ollama").status_code == 422  # too unreliable

    def busy(*a, **k):
        raise llm.AIError

    monkeypatch.setattr(llm, "generate", busy)
    refused = client.post(f"/consultations/{cid}/swap-speakers", json={})
    assert refused.status_code == 503 and refused.json()["detail"].endswith("weren't swapped. " + llm.BUSY)
    assert client.get(f"/consultations/{cid}").json()["transcript"][0]["speaker"] == "Patient"  # unchanged


def test_failed_job_is_reported(client, monkeypatch):
    from app.services import transcription

    def boom(*a, **k):
        raise RuntimeError("corrupt audio")
    monkeypatch.setattr(transcription, "transcribe", boom)
    patient = client.post("/patients", json={"name": "X Y"}).json()
    r = client.post("/consultations", data={"patient_id": patient["id"], "consent": True}, files={"audio": ("a.wav", b"x", "audio/wav")})
    job = client.get(r.json()["status_url"]).json()
    assert job["status"] == "failed" and job["error"] == "This recording couldn't be processed. The log says why."


def test_health_and_metrics(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert isinstance(client.get("/metrics/latency").json(), dict)


def test_review_pdf_edit_and_delete(client):
    patient = client.post("/patients", json={"name": "Ramesh Sharma", "age": 45}).json()
    r = client.post("/consultations", data={"patient_id": patient["id"], "consent": True}, files={"audio": ("a.wav", b"x", "audio/wav")})
    cid = client.get(r.json()["status_url"]).json()["consultation_id"]
    c = client.get(f"/consultations/{cid}").json()
    assert c["reviewed"] is False

    note = c["soap"] | {"chief_complaint": "Fever, edited by doctor"}
    reviewed = client.put(f"/consultations/{cid}/note", json=note).json()
    assert reviewed["reviewed"] is True and reviewed["soap"]["chief_complaint"] == "Fever, edited by doctor"

    pdf = client.get(f"/consultations/{cid}/pdf")
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")

    assert client.patch(f"/patients/{patient['id']}", json={"name": "Ramesh K Sharma", "age": 46}).json()["age"] == 46

    report = client.post(f"/patients/{patient['id']}/reports", files={"report": ("lab.pdf", b"%PDF", "application/pdf")}).json()
    assert client.delete(f"/patients/{patient['id']}/reports/{report['report_id']}").status_code == 204
    assert client.delete(f"/consultations/{cid}").status_code == 204
    assert client.get(f"/consultations/{cid}").status_code == 404
    assert client.delete(f"/patients/{patient['id']}").status_code == 204
    assert client.get(f"/patients/{patient['id']}").status_code == 404


def test_prescription_and_patient_summary(client, monkeypatch):
    from app.services import notes

    patient = client.post("/patients", json={"name": "Ramesh Sharma", "allergies": "Sulfa drugs"}).json()
    assert patient["allergies"] == "Sulfa drugs"
    r = client.post("/consultations", data={"patient_id": patient["id"], "consent": True}, files={"audio": ("a.wav", b"x", "audio/wav")})
    cid = client.get(r.json()["status_url"]).json()["consultation_id"]
    c = client.get(f"/consultations/{cid}").json()
    assert c["masked"] and c["note_seconds"] is not None

    rx = client.get(f"/consultations/{cid}/prescription")
    assert rx.status_code == 200 and rx.content.startswith(b"%PDF")

    def nothing(*a, **k):
        raise notes.NothingToTell("nothing to tell")

    monkeypatch.setattr(notes, "generate_patient_summary", lambda *a, **k: "Aaram kijiye.")
    # Instructions are only written from an approved note
    assert client.post(f"/consultations/{cid}/patient-summary", json={"language": "hinglish"}).status_code == 409
    client.put(f"/consultations/{cid}/note", json=c["soap"])
    out = client.post(f"/consultations/{cid}/patient-summary", json={"language": "hinglish"}).json()
    assert out["patient_summary"] == "Aaram kijiye."
    assert client.post(f"/consultations/{cid}/patient-summary", json={"language": "tamil"}).status_code == 422

    with monkeypatch.context() as m:
        m.setattr(notes, "generate_patient_summary", nothing)
        assert client.post(f"/consultations/{cid}/patient-summary", json={"language": "hinglish"}).status_code == 409

    # Saving the same note keeps them; changing the note clears them
    client.put(f"/consultations/{cid}/note", json=c["soap"])
    assert client.get(f"/consultations/{cid}").json()["patient_summary"] == "Aaram kijiye."
    changed = {**c["soap"], "chief_complaint": "Changed"}
    assert client.put(f"/consultations/{cid}/note", json=changed).json()["patient_summary"] is None


def test_api_key(client, monkeypatch):
    from app.api import main

    monkeypatch.setattr(main, "API_KEY", "secret")
    assert client.get("/health").status_code == 200
    assert client.get("/patients").status_code == 401
    assert client.get("/patients", headers={"X-API-Key": "secret"}).status_code == 200


def test_ask_after_all_reports_deleted(client, monkeypatch, tmp_path):
    from app.services import rag

    class Embedder:
        def encode(self, texts):
            import numpy as np
            return np.ones((len(texts), 4), dtype="float32") / 2

    monkeypatch.setattr(main_models(), "_embedder", Embedder())
    patient = client.post("/patients", json={"name": "Asha Verma"}).json()
    monkeypatch.setattr(rag, "read_report", lambda path: [rag.Page(1, "Haemoglobin 11.2 g/dL")])
    report = client.post(f"/patients/{patient['id']}/reports", files={"report": ("r.pdf", b"%PDF", "application/pdf")}).json()
    client.delete(f"/patients/{patient['id']}/reports/{report['report_id']}")
    r = client.post(f"/patients/{patient['id']}/ask", json={"question": "Hb?"})
    assert r.status_code == 200 and r.json()["answer"].startswith("No reports")


def main_models():
    from app.api.models import models
    return models


def test_approving_through_the_api_checks_and_records_allergies(client):
    patient = client.post("/patients", json={"name": "Asha Verma", "allergies": "Penicillin"}).json()
    r = client.post("/consultations", data={"patient_id": patient["id"], "consent": True}, files={"audio": ("a.wav", b"x", "audio/wav")})
    cid = client.get(r.json()["status_url"]).json()["consultation_id"]
    note = client.get(f"/consultations/{cid}").json()["soap"]
    note["plan"]["medications"] = [{"name": "Augmentin 625"}]
    note["subjective"]["allergies"] = ["Sulfa drugs"]
    out = client.put(f"/consultations/{cid}/note", json=note).json()
    assert out["allergy_warnings"] == ["Augmentin 625: patient is allergic to Penicillin (penicillin group)"] and out["unknown_allergies"] == []
    assert client.get(f"/patients/{patient['id']}").json()["allergies"] == "Penicillin, Sulfa drugs"
