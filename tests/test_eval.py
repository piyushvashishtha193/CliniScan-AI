import json
from pathlib import Path

import pytest

from eval import metrics, primock
from eval.run_eval import markdown_table, write_section

TEXTGRID = '''File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 10
tiers? <exists>
size = 1
item []:
    item [1]:
        class = "IntervalTier"
        name = "Doctor"
        xmin = 0
        xmax = 10
        intervals: size = 3
        intervals [1]:
            xmin = 0
            xmax = 1.5
            text = ""
        intervals [2]:
            xmin = 1.5
            xmax = 4.2
            text = "Hello, <UNSURE>how</UNSURE> can I help?"
        intervals [3]:
            xmin = 4.2
            xmax = 10
            text = ""
'''


def test_normalise_and_wer():
    assert metrics.normalise("Hello, <UNSURE>how</UNSURE> can I help?") == "hello how can i help"
    assert metrics.wer("Fever for three days.", "fever for three days") == 0.0
    assert metrics.wer("fever for three days", "fever for two days") == pytest.approx(0.25)


def test_parse_textgrid(tmp_path):
    path = tmp_path / "x.TextGrid"
    path.write_text(TEXTGRID)
    assert primock.parse_textgrid(path, "Doctor") == [(1.5, 4.2, "Doctor", "Hello, <UNSURE>how</UNSURE> can I help?")]


def test_load_primock_layout(tmp_path):
    for d in ("audio", "transcripts", "notes"):
        (tmp_path / d).mkdir()
    (tmp_path / "audio" / "day1_consultation01_doctor.wav").touch()
    (tmp_path / "transcripts" / "day1_consultation01_doctor.TextGrid").write_text(TEXTGRID)
    (tmp_path / "transcripts" / "day1_consultation01_patient.TextGrid").write_text(
        TEXTGRID.replace("Hello, <UNSURE>how</UNSURE> can I help?", "I have a fever").replace("1.5", "5").replace("4.2", "7"))
    (tmp_path / "notes" / "day1_consultation01.json").write_text(json.dumps({"note": "Fever", "highlights": ["fever"]}))

    [c] = primock.load(tmp_path)
    assert [role for _, _, role, _ in c.utterances] == ["Doctor", "Patient"]
    assert c.reference_dialogue.endswith("Patient: I have a fever")
    assert c.highlights == ["fever"]


def test_role_accuracy_catches_swapped_labels():
    reference = [(0, 2, "Doctor"), (2, 4, "Patient")]
    assert metrics.role_accuracy([(0, 2, "Doctor"), (2, 4, "Patient")], reference) == 1.0
    assert metrics.role_accuracy([(0, 2, "Patient"), (2, 4, "Doctor")], reference) == 0.0
    assert metrics.role_accuracy([(0, 3, "Doctor"), (3, 4, "Patient")], reference) == 0.75


def test_faithfulness():
    facts = [{"fact": "a", "supported": True}, {"fact": "b", "supported": False}, {"fact": "c", "supported": True},
             {"fact": "d", "supported": True}]
    assert metrics.faithfulness(facts) == (0.75, 1)


def test_results_section_is_replaced(tmp_path, monkeypatch):
    import eval.run_eval as run_eval
    doc = tmp_path / "EVALUATION.md"
    doc.write_text("# Eval\n")
    monkeypatch.setattr(run_eval, "EVAL_DOC", Path(doc))
    write_section("primock", "old")
    write_section("primock", markdown_table({"wer": 0.123, "consultations": 5}))
    text = doc.read_text()
    assert "old" not in text and "| wer | 12.3% |" in text and text.count("primock:start") == 1


def test_rag_eval_runs_end_to_end(tmp_path, monkeypatch):
    import json

    import pytest

    for module in ("faiss", "rapidocr", "pypdfium2"):
        pytest.importorskip(module)
    from app.services import llm
    from eval import rag_eval
    from tests.test_rag import FakeEmbedder

    monkeypatch.setattr(llm, "generate", lambda *a, **k: json.dumps({"answer": "Not found in the uploaded reports.", "citations": []}))
    rows, (values, exact, total) = rag_eval.run(FakeEmbedder(), "gemini", tmp_path)
    assert len(rows) == 30 and values == total and exact > 0
    absent = [r for r in rows if r["expected"] == rag_eval.NOT_FOUND]
    assert all(r["correct"] for r in absent) and not any(r["correct"] for r in rows if r not in absent)


def test_wer_without_fillers():
    reference, heard = "Um, OK. Uh, I've had diarrhoea <UNSURE>for</UNSURE> three days.", "Okay, I've had diarrhea for two days."
    assert metrics.wer(reference, heard, metrics.meaning) == 1 / 7  # only "two" for "three"
    assert metrics.wer(reference, heard) > 0.5
