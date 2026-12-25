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


REPORT_A = [(1, "Patient: Ramesh Sharma\nHaemoglobin 11.2 g/dL 13.0-17.0\nPlatelets 2.1 lakh/cumm"),
            (2, "HbA1c 7.8 % 4.0-5.6\nFasting glucose 156 mg/dL")]
REPORT_B = [(1, "Patient: Sunita Verma\nTSH 6.2 uIU/mL 0.4-4.0")]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    db, idx = tmp_path / "t.db", tmp_path / "idx"
    init_db(db)
    a = repository.create_patient("Ramesh Sharma", db_path=db)
    b = repository.create_patient("Sunita Verma", db_path=db)
    reports = {"a.pdf": REPORT_A, "b.pdf": REPORT_B}
    monkeypatch.setattr(rag, "extract_pages", lambda path: reports[path])
    emb = FakeEmbedder()
    rag.ingest_report(a, "a.pdf", "a.pdf", emb, db_path=db, index_dir=idx)
    rag.ingest_report(b, "b.pdf", "b.pdf", emb, db_path=db, index_dir=idx)
    return db, idx, a, b, emb


def test_chunking_keeps_whole_lines():
    pages = [(1, "\n".join(f"Test{i} {i}.0 mg/dL" for i in range(100)))]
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
    answer = rag.answer_question(a, "HbA1c kitna hai?", emb, known_names=["Ramesh Sharma"], db_path=db, index_dir=idx)

    assert "Ramesh Sharma" not in seen["prompt"]
    assert answer.text.endswith("for Ramesh Sharma.")
    assert answer.sources and answer.sources[0]["filename"] == "a.pdf"


def test_question_is_masked_before_llm(setup, monkeypatch):
    db, idx, a, b, emb = setup
    seen = {}

    def fake_llm(prompt, **kwargs):
        seen["prompt"] = prompt
        return json.dumps({"answer": "HbA1c is 7.8% for <PERSON_1>.", "citations": [1]})

    monkeypatch.setattr(llm, "generate", fake_llm)
    answer = rag.answer_question(a, "Ramesh Sharma ka HbA1c kitna hai? Phone 9876543210", emb,
                                 known_names=["Ramesh Sharma"], db_path=db, index_dir=idx)

    assert "Ramesh" not in seen["prompt"]
    assert "9876543210" not in seen["prompt"]
    assert "HbA1c kitna hai?" in seen["prompt"]
    assert "a.pdf" not in seen["prompt"]
    assert answer.text == "HbA1c is 7.8% for Ramesh Sharma."


def test_no_reports(tmp_path):
    answer = rag.answer_question(99, "anything", FakeEmbedder(), db_path=tmp_path / "x.db", index_dir=tmp_path)
    assert "No reports" in answer.text
