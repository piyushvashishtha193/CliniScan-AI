"""Open every page of the Streamlit app with fake data and no models, and check nothing crashes."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from app.db import database, repository  # noqa: E402
from app.schemas.soap import SOAPNote  # noqa: E402
from tests.test_notes import VALID  # noqa: E402
from tests.test_pipeline import make_result  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "ui" / "streamlit_app.py")


@pytest.fixture
def visit(tmp_path, monkeypatch):
    from app.api.models import Models

    monkeypatch.setattr(database, "DB_PATH", str(tmp_path / "ui.db"))
    monkeypatch.setattr(Models, "warm_up", lambda self: None)
    database.init_db()
    patient = repository.create_patient("Asha Verma", 40, "F", "98290 45127", allergies="Penicillin")
    return patient, repository.save_consultation(patient, make_result(), language="hi", note_seconds=30)


def open_page(page=None, **state):
    app = AppTest.from_file(APP, default_timeout=20)
    for key, value in state.items():
        app.session_state[key] = value
    if page:
        app.session_state["go_to"] = page
    app.run()
    assert not app.exception, app.exception
    if page:
        app.switch_page(f"views/{page}.py")  # stay on this page after a click, like the browser does
    return app


def page_text(app):
    return " ".join(m.value for m in app.markdown)


def test_home_lists_todays_visit(visit):
    assert "Asha Verma" in page_text(open_page())


def test_first_run_guide(visit):
    repository.delete_consultation(visit[1])
    assert "Your first consultation" in page_text(open_page())


def test_pages_with_something_open(visit):
    patient, cid = visit
    assert "Allergic to Penicillin" in page_text(open_page("patients", profile_id=patient))
    assert "Record the visit" in page_text(open_page("consultation", patient_id=patient))
    assert "Conversation" in page_text(open_page("review", review_id=cid))


def test_a_note_from_the_local_model_carries_a_warning(visit):
    patient, cid = visit
    assert "small local model" not in " ".join(w.value for w in open_page("review", review_id=cid).warning)
    local = repository.save_consultation(patient, make_result(), language="hi", llm_provider="ollama")
    assert "small local model" in " ".join(w.value for w in open_page("review", review_id=local).warning)


def test_pages_with_nothing_open(visit):
    assert "Asha Verma" in page_text(open_page("patients"))
    assert "Asha Verma" in page_text(open_page("review"))
    assert "Choose the patient" in page_text(open_page("consultation"))


def test_approved_note_shows_the_stamp(visit):
    repository.approve_note(visit[1], SOAPNote.model_validate(VALID))
    assert 'class="stamp"' in page_text(open_page("review", review_id=visit[1]))


def test_allergy_clash_has_to_be_confirmed(visit):
    note = SOAPNote.model_validate(VALID).model_dump()
    note["plan"]["medications"] = [{"name": "Augmentin 625"}]
    # What the page stores when the doctor presses Approve on this note
    app = open_page("review", review_id=visit[1], **{f"check-{visit[1]}": note})
    assert "Augmentin 625: patient is allergic to Penicillin" in " ".join(e.value for e in app.error)
    assert {"Go back and change", "Approve anyway"} <= {b.label for b in app.button}


def test_a_visit_from_a_deleted_patient_does_not_break_the_page(visit):
    repository.delete_patient(visit[0])
    open_page("review", review_id=visit[1])


def test_demo_visitors_do_not_share_data(visit, tmp_path, monkeypatch):
    import sys

    open_page()  # puts ui/ on the path
    shared = sys.modules["shared"]
    monkeypatch.setattr(shared, "DEMO_MODE", True)
    monkeypatch.setattr(shared, "DEMO_DIR", tmp_path / "demo")
    monkeypatch.setattr(database, "workspace", database.workspace)  # restored after the test
    first, second = open_page("patients"), open_page("patients")
    assert "Asha Verma" not in page_text(first)  # the clinic's own database is not used
    assert "Sunita Verma" in page_text(first) and "Sunita Verma" in page_text(second)
    assert len(list((tmp_path / "demo").iterdir())) == 2


def press(app, *labels):
    """Press a button; for a button in a dialog also give the one that opens it, because AppTest reruns the whole page."""
    for label in labels:
        next(b for b in app.button if b.label == label).click()
    app.run()
    assert not app.exception, app.exception


def test_nobody_is_recorded_without_consent(visit):
    app = open_page("consultation", patient_id=visit[0])
    recorder, upload = app.get("audio_input")[0], app.get("file_uploader")[0]
    assert recorder.proto.disabled and upload.proto.disabled
    assert "Kya hum yeh baatcheet record kar sakte hain?" in " ".join(c.value for c in app.caption)
    app.checkbox[0].check().run()
    assert not app.get("audio_input")[0].proto.disabled and not app.get("file_uploader")[0].proto.disabled
    # Another patient has to be asked again
    other = open_page("consultation", patient_id=repository.create_patient("Ravi Rao"), **{f"consent-{visit[0]}-0": True})
    assert other.checkbox[0].value is False


def test_consent_is_kept_with_the_visit(visit):
    assert "agreed to be recorded" not in page_text(open_page("review", review_id=visit[1]))
    agreed = repository.save_consultation(visit[0], make_result(), consent=True)
    assert "agreed to be recorded" in page_text(open_page("review", review_id=agreed))


def test_swap_writes_the_note_again(visit, monkeypatch):
    from app.services import pipeline

    seen = []

    def write(utterances, *a, **k):
        seen.append([u["speaker"] for u in utterances])
        return SOAPNote.model_validate(VALID)

    monkeypatch.setattr(pipeline, "note_from_saved", write)
    app = open_page("review", review_id=visit[1])
    press(app, "Swap Doctor and Patient")
    press(app, "Swap Doctor and Patient", "Swap and write the note again")
    c = repository.get_consultation(visit[1])
    assert seen == [["Patient", "Doctor"]] and [u["speaker"] for u in c["transcript"]] == ["Patient", "Doctor"]
    assert c["redacted_transcript"].startswith("Patient: <PERSON_1> ji") and c["role_method"] == "doctor"
    assert c["soap"]["chief_complaint"] == VALID["chief_complaint"]


def test_a_failed_swap_changes_nothing(visit, monkeypatch):
    from app.services import pipeline

    def busy(*a, **k):
        raise RuntimeError("busy")

    monkeypatch.setattr(pipeline, "note_from_saved", busy)
    before = repository.get_consultation(visit[1])
    app = open_page("review", review_id=visit[1])
    press(app, "Swap Doctor and Patient")
    press(app, "Swap Doctor and Patient", "Swap and write the note again")
    assert "Nothing was changed" in " ".join(e.value for e in app.error)
    assert repository.get_consultation(visit[1]) == before


def test_an_approved_note_survives_a_swap(visit):
    repository.approve_note(visit[1], SOAPNote.model_validate(VALID))
    app = open_page("review", review_id=visit[1])
    press(app, "Swap Doctor and Patient")
    press(app, "Swap Doctor and Patient", "Swap the labels")
    c = repository.get_consultation(visit[1])
    assert c["reviewed"] and c["soap"]["chief_complaint"] == VALID["chief_complaint"] and c["transcript"][0]["speaker"] == "Patient"


def test_warning_when_the_patient_gives_another_name(visit):
    def warnings(said):
        result = make_result()
        result.utterances[1].text = said
        cid = repository.save_consultation(visit[0], result)
        return cid, " ".join(w.value for w in open_page("review", review_id=cid).warning)

    cid, text = warnings("Mera naam Ramesh Sharma hai, fever hai.")
    assert "Is this the right patient?" in text and "Ramesh Sharma" in text and "Asha Verma" in text
    repository.approve_note(cid, SOAPNote.model_validate(VALID))
    assert not open_page("review", review_id=cid).warning  # the doctor has decided
    assert "right patient" not in warnings("Mera naam Aasha Varma hai, fever hai.")[1]


def test_where_each_line_was_said(visit, monkeypatch):
    from app.services import sources

    local = open_page("review", review_id=visit[1], privacy_label="Local only")
    assert "needs the cloud model" in " ".join(i.value for i in local.info) and "Find where each line was said" not in {b.label for b in local.button}

    monkeypatch.setattr(sources, "find_sources", lambda *a, **k: {"Fever": {"lines": [1], "denied": False}})
    app = open_page("review", review_id=visit[1])
    press(app, "Find where each line was said")
    text = page_text(app)
    assert 'id="said-1"' in text and '<summary>Fever</summary><div class="quote"><a href="#said-1">Patient, 0:01</a>' in text
    # A line the doctor adds later is shown as new, not as made up
    note = repository.get_consultation(visit[1])["soap"]
    note["plan"]["advice"] = ["Rest"]
    repository.update_note(visit[1], SOAPNote.model_validate(note), reviewed=False)
    app = open_page("review", review_id=visit[1])
    assert "Rest<small>New or changed" in page_text(app) and "Search again for the changed lines" in {b.label for b in app.button}
    repository.set_sources(visit[1], {"Fever": {"lines": [1], "denied": True}, "Rest": {"lines": [], "denied": False}})
    text = page_text(open_page("review", review_id=visit[1]))
    assert "Rest<small>Not found in the conversation. Check it." in text and "Fever<small>The conversation says the opposite." in text


def test_the_sample_report_warns_too(visit, monkeypatch):
    """Regression: "Use a sample report" put Ramesh Sharma's report into any record without the warning."""
    from app.core import config
    from app.services import rag

    open_page()  # loads ui/shared.py with demo mode off, so the page below uses the test database
    saved = []
    monkeypatch.setattr(config, "DEMO_MODE", True)  # shows the button
    monkeypatch.setattr(rag, "add_pages", lambda patient, pages, filename, embedder: saved.append(patient))
    app = open_page("patients", profile_id=visit[0])
    press(app, "Use a sample report")
    warning = " ".join(w.value for w in app.warning)
    assert "Is this the right patient?" in warning and "Ramesh Sharma" in warning and "Asha Verma" in warning
    press(app, "Use a sample report", "Don't save")
    assert saved == []
    press(app, "Use a sample report")
    press(app, "Use a sample report", "Save it here anyway")
    assert saved == [visit[0]]

    ramesh = repository.create_patient("Ramesh Sharma")
    app = open_page("patients", profile_id=ramesh)
    press(app, "Use a sample report")
    assert saved == [visit[0], ramesh] and not app.warning  # his own report: saved straight away
