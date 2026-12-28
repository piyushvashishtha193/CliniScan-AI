import hashlib
import json

import numpy as np
import pytest

from app.db import repository
from app.db.database import init_db
from app.services import llm, rag

faiss = pytest.importorskip("faiss")


class FakeEmbedder:
    """Bag-of-words hashing: deterministic, no model download."""

    def encode(self, texts):
        out = np.zeros((len(texts), 256), dtype="float32")
        for i, text in enumerate(texts):
            for w in rag._words(text):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


REPORT_A = [rag.Page(1, "Patient: Ramesh Sharma\nCollected : 12 Nov 2026\nHaemoglobin 11.2 g/dL 13.0-17.0\nPlatelets 2.1 lakh/cumm"),
            rag.Page(2, "HbA1c 7.8 % 4.0-5.6\nFasting glucose 156 mg/dL")]
REPORT_B = [rag.Page(1, "Patient: Sunita Verma\nTSH 6.2 uIU/mL 0.4-4.0")]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    db, idx = tmp_path / "t.db", tmp_path / "idx"
    init_db(db)
    a = repository.create_patient("Ramesh Sharma", db_path=db)
    b = repository.create_patient("Sunita Verma", db_path=db)
    reports = {"a.pdf": REPORT_A, "b.pdf": REPORT_B}
    monkeypatch.setattr(rag, "read_report", lambda path: reports[path])
    emb = FakeEmbedder()
    rag.ingest_report(a, "a.pdf", "a.pdf", emb, db_path=db, index_dir=idx)
    rag.ingest_report(b, "b.pdf", "b.pdf", emb, db_path=db, index_dir=idx)
    return db, idx, a, b, emb


def test_chunking_keeps_whole_lines():
    pages = [rag.Page(1, "\n".join(f"Test{i} {i}.0 mg/dL" for i in range(100)))]
    chunks = rag.chunk_pages(pages, max_chars=200, overlap_lines=1)
    assert len(chunks) > 1
    assert all(line.startswith("Test") for _, text in chunks for line in text.splitlines())
    assert chunks[0][1].splitlines()[-1] == chunks[1][1].splitlines()[0]  # overlap


def test_retrieval_is_per_patient(setup):
    db, idx, a, b, emb = setup
    hits = rag.retrieve(b, "What is the HbA1c?", emb, db_path=db, index_dir=idx)
    assert hits and all(h["filename"] == "b.pdf" for h in hits)  # never patient A's report
    hits = rag.retrieve(a, "HbA1c value", emb, db_path=db, index_dir=idx)
    assert "HbA1c 7.8" in hits[0]["text"]


def test_answer_cites_sources_and_redacts(setup, monkeypatch):
    db, idx, a, b, emb = setup
    seen = {}

    def fake_llm(prompt, **kwargs):
        seen["prompt"] = prompt
        return json.dumps({"answer": "HbA1c is 7.8% (ref 4.0-5.6) for <PERSON_1>.", "citations": [1]})

    monkeypatch.setattr(llm, "generate", fake_llm)
    answer = rag.answer_question(a, "Ramesh ka HbA1c kitna hai?", emb, known_names=["Ramesh Sharma"],
                                 db_path=db, index_dir=idx)

    assert "Ramesh" not in seen["prompt"]  # neither in the excerpts nor in the question
    assert "a.pdf" not in seen["prompt"]   # file names often carry the patient's name
    assert answer.sent.startswith("Question: <PERSON_1> ka HbA1c kitna hai?") and answer.sent.split("\n\n", 1)[1] in seen["prompt"]
    assert "Ramesh" not in answer.sent and answer.masked["PERSON"] == 1  # what the page shows is what was sent
    assert answer.text.endswith("for Ramesh Sharma.")
    assert answer.sources and answer.sources[0]["filename"] == "a.pdf"
    assert "date 12 Nov 2026, page 2" in seen["prompt"]  # printed on page 1 only, needed on every excerpt


def test_report_date():
    assert rag.report_date("Collected : 12 Nov 2026") == "12 Nov 2026"
    assert rag.report_date("Reported on 05.12.2026 10:30") == "05.12.2026"
    assert rag.report_date("Sample ID: 23/4567\nHaemoglobin 11.2 g/dL 13.0 - 17.0") is None


def test_no_reports(tmp_path):
    answer = rag.answer_question(99, "anything", FakeEmbedder(), db_path=tmp_path / "x.db", index_dir=tmp_path)
    assert "No reports" in answer.text


def test_hindi_report_is_romanized_and_masked():
    from app.services.redaction import Redactor

    text = rag._one_script("रोगी का नाम : सुनीता शर्मा(cid:15)\nदि(cid:18)नांक : 12/11/2026\nहीमोग्लोबिन 11.2 g/dL")
    assert text == "rogi ka naam : sunita sharma\ndinaank : 12/11/2026\nhaemoglobin 11.2 g/dL"
    assert rag.report_date(text) == "12/11/2026"
    for known in (["Sunita Sharma"], []):  # also when the record has a different spelling
        assert "sunita" not in Redactor(known_names=known).redact_many([text])[0]


def test_hindi_question_is_romanized_before_it_is_masked_and_sent(setup, monkeypatch):
    db, idx, a, b, emb = setup
    seen = {}
    monkeypatch.setattr(llm, "generate", lambda prompt, **k: seen.update(p=prompt) or '{"answer": "7.8", "citations": [1]}')
    rag.answer_question(a, "रमेश शर्मा का HbA1c कितना है?", emb, known_names=["Ramesh Sharma"], db_path=db, index_dir=idx)
    assert "रमेश" not in seen["p"] and "ramesh" not in seen["p"].lower()
