"""
What people see when the AI fails: Gemini's limit (429), overload (503), no answer in time, or an answer that isn't valid, on every AI step.

In the demo the visits and sample reports have results that were saved earlier (services/saved.py). Everywhere else one sentence asks to
try again. The error itself is never shown.
"""

import html
import json
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("streamlit")
httpx = pytest.importorskip("httpx")

from app.core import config  # noqa: E402
from app.db import repository  # noqa: E402
from app.db.demo import THROAT  # noqa: E402
from app.schemas.soap import SOAPNote  # noqa: E402
from app.services import llm, notes, pipeline, rag, roles, saved, sources  # noqa: E402
from tests.test_notes import VALID  # noqa: E402
from tests.test_rag import FakeEmbedder  # noqa: E402
from tests.test_sources import NOTE, TALK  # noqa: E402
from tests.test_ui import demo, open_page, page_text, press, visit  # noqa: E402, F401

VISIT_LINE = "The AI is busy right now, so this is what it wrote for this consultation earlier."
REPORT_LINE = "The AI is busy right now, so this is what it wrote for this report earlier."
QUESTIONS = ["HbA1c kitna hai?", "Is haemoglobin low?", "Vitamin D kitna hai?"]
RAW = ("RESOURCE_EXHAUSTED", "UNAVAILABLE", "timed out", "Traceback", "Error", '{"', "validation")


class ApiError(Exception):
    def __init__(self, code, status):
        super().__init__(f"{code} {status}. {{'error': ...}}")
        self.code = code


FAILURES = {"429": ApiError(429, "RESOURCE_EXHAUSTED"), "503": ApiError(503, "UNAVAILABLE"),
            "timeout": httpx.ReadTimeout("The read operation timed out"), "invalid": '{"answer": "HbA1c is 7'}


@pytest.fixture(params=FAILURES)
def busy(request, monkeypatch):
    """Gemini fails in one of four ways. Gives the list of models that were asked."""
    asked, failure = [], FAILURES[request.param]

    def gemini(prompt, json_mode, schema, model):
        asked.append(model)
        if isinstance(failure, str):
            return failure
        raise failure

    monkeypatch.setattr(llm, "_gemini", gemini)
    # Only for llm: without time.sleep anywhere, AppTest would wait for the page at full speed and leave no time for the page
    monkeypatch.setattr(llm, "time", SimpleNamespace(sleep=lambda s: None, perf_counter=time.perf_counter))
    return asked


@pytest.fixture
def light_demo(demo, monkeypatch):  # noqa: F811
    from app.api.models import Models

    monkeypatch.setattr(config, "DEMO_MODE", True)
    monkeypatch.setattr(config, "LIGHT_MODE", True)
    monkeypatch.setattr(Models, "analyzer", None)
    monkeypatch.setattr(Models, "embedder", FakeEmbedder())


def everything(app):
    kinds = (app.markdown, app.error, app.warning, app.info, app.caption, app.text, app.code)
    text = " ".join(str(e.value) for kind in kinds for e in kind)
    assert not app.exception and not [raw for raw in RAW if raw in text]
    return text


def lines(text):
    return text.count(f'<div class="saved-line">{VISIT_LINE}</div>')


def write_note(patient):
    """New consultation -> "Write the note" -> the page of the visit."""
    app = open_page()
    app.session_state["patient_id"] = 1 + ["Sunita Verma", "Ramesh Gupta", "Aarav Mehta"].index(patient)
    app.switch_page("views/consultation.py")
    app.session_state["go_to"] = "consultation"
    app.run()
    press(app, "Write the note")
    app.switch_page("views/review.py")
    app.run()
    return app


# ---------- Without the demo: one sentence, whatever went wrong ----------
STEPS = {
    "note": lambda: notes.generate_soap_note("Doctor: Hello"),
    "note again": lambda: pipeline.note_from_saved(TALK),
    "sources": lambda: sources.find_sources(TALK, NOTE),
}


@pytest.mark.parametrize("step", STEPS)
def test_every_step_fails_with_one_sentence(busy, step, caplog):
    with pytest.raises(llm.AIError) as error:
        STEPS[step]()
    assert str(error.value) == "The AI is busy right now. Please try again in a few minutes."
    assert caplog.records  # the details are in the log


def test_speakers_are_guessed_if_the_ai_fails(busy):
    talk = pipeline.load_transcript("samples/demo_ramesh.json")[1]
    found, method = roles.label_roles(talk)
    assert method == "heuristic" and set(found.values()) == {"Doctor", "Patient"}


def test_instructions(busy):
    note = VALID | {"plan": VALID["plan"] | {"follow_up": "After 1 week"}}
    try:
        text = notes.generate_patient_summary(note, ["Asha"], "english")
    except llm.AIError as e:
        assert str(e) == llm.BUSY
    else:  # an answer that isn't valid: the doctor's own words, never the broken text
        assert text.startswith("Dear Asha,") and "Follow-up: After 1 week" in text and "{" not in text


@pytest.mark.parametrize("path, body", [("/patients/{p}/ask", {"question": "Hb?"}), ("/consultations/{c}/sources", None)])
def test_the_api_gives_the_same_sentence(busy, visit, monkeypatch, path, body):  # noqa: F811
    from fastapi.testclient import TestClient

    from app.api import main
    from app.api.models import Models

    monkeypatch.setattr(Models, "analyzer", None)
    monkeypatch.setattr(Models, "embedder", FakeEmbedder())
    monkeypatch.setattr(rag, "retrieve", lambda *a, **k: [{"report_id": 1, "dated": "today", "page": 1, "text": "Hb 11", "filename": "a.pdf"}])
    reply = TestClient(main.app).post(path.format(p=visit[0], c=visit[1]), json=body)
    assert (reply.status_code, reply.json()) == (503, {"detail": llm.BUSY})


# ---------- Demo: the three visits ----------
@pytest.mark.parametrize("patient", ["Sunita Verma", "Ramesh Gupta", "Aarav Mehta"])
def test_a_demo_visit_shows_its_saved_note_with_the_line(busy, light_demo, patient):
    app = write_note(patient)
    text, earlier = everything(app), saved._file()["visits"][patient]
    assert lines(text) == 1 and "Earlier result" in text and f"{patient}</h1>" in text
    assert html.escape(earlier["note"]["chief_complaint"]) in text and not app.text_input  # the note to read, not the form
    assert "Speakers labelled by AI." in text and "isn't written yet" not in text
    assert len(busy) <= 2 * (llm.MAX_ATTEMPTS + 2 * llm.FALLBACK_ATTEMPTS)  # not the whole round again for the note


def test_the_other_steps_of_a_demo_visit(busy, light_demo):
    app, earlier = write_note("Ramesh Gupta"), saved._file()["visits"]["Ramesh Gupta"]
    press(app, "Find where each line was said")
    text = everything(app)
    assert lines(text) == 2 and "Not found in the conversation" not in text and '<div class="quote">' in text
    press(app, "Approve note")
    press(app, "Write instructions")
    text = everything(app)
    assert lines(text) == 3 and "Namaste Ramesh Gupta," in text and earlier["instructions"]["hinglish"].splitlines()[0] in text
    app.session_state[f"sumlang-{app.session_state['review_id']}"] = "English"
    app.run()
    press(app, "Write again")
    text = everything(app)
    assert "Dear Ramesh Gupta," in text and earlier["instructions"]["english"].splitlines()[0] in text


def test_changed_work_never_gets_a_saved_result(busy, light_demo):
    app = write_note("Ramesh Gupta")
    press(app, "Edit note")
    app.text_input[0].input("Headache")  # the visitor's own words
    press(app, "Save and approve")
    note = repository_note(app)
    note["plan"]["advice"] = ["Rest"]
    set_note(app, note)
    app.run()
    for button in ("Find where each line was said", "Write instructions"):
        press(app, button)
        assert llm.BUSY in [w.value for w in app.warning]
        assert lines(everything(app)) == 1  # only for the note
        assert button in {b.label for b in app.button}


def folder(app):
    import sys

    return next((sys.modules["shared"].DEMO_DIR / app.session_state["visitor"]).glob("*.db"))


def repository_note(app):
    return repository.get_consultation(app.session_state["review_id"], db_path=folder(app))["soap"]


def set_note(app, note):
    repository.update_note(app.session_state["review_id"], SOAPNote.model_validate(note), db_path=folder(app))


def test_another_conversation_has_no_saved_note(busy, light_demo):
    app = open_page("review", review_id=2)  # the sore throat visit that is there from the start
    press(app, "Swap Doctor and Patient")
    press(app, "Swap Doctor and Patient", "Swap and write the note again")
    assert "Nothing was changed. " + llm.BUSY in [w.value for w in app.warning] and VISIT_LINE not in everything(app)
    app = open_page("review", review_id=1)  # the old visit about the knee
    press(app, "Find where each line was said")
    assert llm.BUSY in [w.value for w in app.warning] and VISIT_LINE not in everything(app)


def test_sunitas_draft_has_the_steps_after_the_note(busy, light_demo):
    app, earlier = open_page("review", review_id=2), saved._file()["drafts"]["Sunita's draft"]
    press(app, "Find where each line was said")
    assert lines(everything(app)) == 1 and '<div class="quote">' in everything(app)
    press(app, "Approve note")
    press(app, "Approve anyway")
    press(app, "Write instructions")
    text = everything(app)
    assert lines(text) == 2 and "Namaste Sunita Verma," in text and earlier["instructions"]["hinglish"].splitlines()[0] in text


def test_sunitas_changed_draft_has_no_saved_steps(busy, light_demo):
    app = open_page()
    press(app, "See an allergy warning")
    app.switch_page("views/review.py")
    note = repository_note(app)
    note["plan"]["medications"][0] |= {"name": "Azithromycin 500", "dose": "500 mg"}
    set_note(app, note)  # and approved
    app.run()
    for button in ("Find where each line was said", "Write instructions"):
        press(app, button)
        assert llm.BUSY in [w.value for w in app.warning] and VISIT_LINE not in everything(app)


def test_nothing_is_saved_outside_the_demo(busy, visit):  # noqa: F811
    result = pipeline.run_transcript("samples/demo_ramesh.json", patient_name="Ramesh Gupta")
    assert result.note is None and result.saved == [] and result.role_method == "heuristic" and result.note_error == llm.BUSY
    assert saved.answer("sample_lab_report.pdf", QUESTIONS[0]) is None
    app = open_page("review", review_id=visit[1])
    press(app, "Find where each line was said")
    assert [w.value for w in app.warning] == [llm.BUSY] and "wrote for this consultation earlier" not in everything(app)


# ---------- Demo: the sample reports ----------
@pytest.fixture
def lab(light_demo, monkeypatch):
    """Lab reports of Ramesh with samples that need no OCR: the text is what the AI was sent."""
    real = rag.read_report

    def read(path, on_wait=None):
        name = getattr(path, "name", str(path))
        return real(path) if name == "sample_lab_report.pdf" else [rag.Page(1, saved._file()["reports"][name][QUESTIONS[0]]["sources"][0]["text"])]

    monkeypatch.setattr(rag, "read_report", read)
    app = open_page()
    press(app, "Ask about a lab report")
    app.switch_page("views/reports.py")
    return app


@pytest.mark.parametrize("sample, filename", [("Digital report", "sample_lab_report.pdf"), ("Unclear scan", "sample_lab_report_scan.pdf"),
                                              ("Hindi scan", "sample_lab_report_hindi_scan.pdf")])
def test_the_example_questions_have_saved_answers(busy, lab, sample, filename):
    press(lab, sample)
    if sample != "Digital report":  # printed for someone else
        press(lab, sample, "Save it here anyway")
    for question in QUESTIONS:
        press(lab, question)
        text = everything(lab)
        assert REPORT_LINE in text and saved._file()["reports"][filename][question]["answer"].split()[0] in text


def test_the_visitors_own_question_and_report_get_the_sentence(busy, lab):
    press(lab, "Digital report")
    lab.text_input(key="report_question").input("Platelets kitne hain?").run()
    assert [w.value for w in lab.warning] == [llm.BUSY] and REPORT_LINE not in everything(lab)
    press(lab, "Unclear scan")
    press(lab, "Unclear scan", "Save it here anyway")
    press(lab, QUESTIONS[0])  # an example question, but about two reports together
    assert [w.value for w in lab.warning] == [llm.BUSY] and REPORT_LINE not in everything(lab)


def test_a_file_with_the_name_of_a_sample_is_not_a_sample(busy, light_demo):
    app = open_page()
    rid, _ = repository.add_report(2, "sample_lab_report.pdf", 1, [(1, "HbA1c 5.1 %")], db_path=folder(app))
    app = open_page("reports", reports_patient_id=2, visitor=app.session_state["visitor"])
    app.session_state["report_question"] = QUESTIONS[0]
    app.run()
    assert REPORT_LINE not in everything(app) and "7.8" not in everything(app)


def test_a_corrected_scan_is_not_the_sample_any_more(busy, lab, monkeypatch):
    monkeypatch.setattr(rag, "read_report", lambda path, on_wait=None: [rag.Page(1, "HbA1c 7.8 %", scanned=True, image=b"x")])
    lab.session_state["scan-sample_lab_report_scan.pdf-1"] = "HbA1c 5.1 %"  # typed in the dialog
    press(lab, "Unclear scan")
    press(lab, "Unclear scan", "Save report")
    press(lab, QUESTIONS[0])
    assert [w.value for w in lab.warning] == [llm.BUSY] and REPORT_LINE not in everything(lab)


def test_a_new_answer_has_no_line(lab, monkeypatch):
    monkeypatch.setattr(llm, "_gemini", lambda *a: json.dumps({"answer": "HbA1c is 7.8 %.", "citations": [1]}))
    press(lab, "Digital report")
    press(lab, QUESTIONS[0])
    text = everything(lab)
    assert "HbA1c is 7.8 %." in text and "busy" not in text


# ---------- The 429 rule and the saved file ----------
@pytest.mark.parametrize("failure, demo_mode, tries", [("429", True, [1, 1, 1]), ("429", False, [3, 2, 2]),
                                                       ("timeout", True, [1, 1, 1]), ("timeout", False, [1, 1, 2]), ("503", True, [3, 2, 2])])
def test_the_demo_does_not_ask_the_same_model_again(monkeypatch, failure, demo_mode, tries):
    asked, waits = [], []

    def limit(prompt, json_mode, schema, model):
        asked.append(model)
        raise FAILURES[failure]

    monkeypatch.setattr(config, "DEMO_MODE", demo_mode)
    monkeypatch.setattr(llm, "GEMINI_MODEL", "main")
    monkeypatch.setattr(llm, "GEMINI_FALLBACK_MODELS", ["second", "third"])
    monkeypatch.setattr(llm, "_gemini", limit)
    monkeypatch.setattr(llm, "time", SimpleNamespace(sleep=waits.append, perf_counter=time.perf_counter))
    with pytest.raises(llm.AIError):
        llm.generate("hi", provider="gemini")
    assert [asked.count(m) for m in ("main", "second", "third")] == tries and bool(waits) == (max(tries) > 1)


def test_a_setup_problem_is_only_named_outside_the_demo(monkeypatch):
    monkeypatch.setattr(llm, "GEMINI_API_KEY", "")
    monkeypatch.setattr(llm, "_client", None)
    with pytest.raises(llm.AIError, match="API key is missing"):
        llm.generate("hi", provider="gemini")
    monkeypatch.setattr(config, "DEMO_MODE", True)
    with pytest.raises(llm.AIError, match="busy right now"):
        llm.generate("hi", provider="gemini")


def test_the_saved_results_fit_the_samples(monkeypatch):
    """Run eval/demo_saved.py again if this fails: a transcript, a sample or a question was changed."""
    monkeypatch.setattr(config, "DEMO_MODE", True)
    file = saved._file()
    assert list(file["visits"]) == ["Sunita Verma", "Ramesh Gupta", "Aarav Mehta"] and len(file["reports"]) == 3
    for v in file["visits"].values():
        assert set(v["speakers"].values()) == {"Doctor", "Patient"} and set(v["sources"]) == {t for _, t in sources.note_lines(v["note"])}
    draft = file["drafts"]["Sunita's draft"]
    assert draft["note"] == SOAPNote.model_validate(THROAT["note"]).model_dump() and set(draft["instructions"]) == {"hinglish", "english"}
    assert draft["conversation"] == saved.fingerprint([{"speaker": s, "text": t} for s, t in THROAT["talk"]])
    assert set(draft["sources"]) == {t for _, t in sources.note_lines(draft["note"])}
    for answers in file["reports"].values():
        assert list(answers) == QUESTIONS and "7.8" in answers[QUESTIONS[0]]["answer"] and "11.2" in answers[QUESTIONS[1]]["answer"]
        assert "Not found" in answers[QUESTIONS[2]]["answer"]
