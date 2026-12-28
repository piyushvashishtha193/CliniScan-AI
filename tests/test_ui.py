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
