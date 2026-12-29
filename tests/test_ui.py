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
    assert "Record the consultation" in page_text(open_page("consultation", patient_id=patient))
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


def buttons(app):
    return {b.label for b in app.button} | {d.proto.label for d in app.get("download_button")}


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
        raise RuntimeError("tile 7 is out of memory")

    monkeypatch.setattr(pipeline, "note_from_saved", busy)
    before = repository.get_consultation(visit[1])
    app = open_page("review", review_id=visit[1])
    press(app, "Swap Doctor and Patient")
    press(app, "Swap Doctor and Patient", "Swap and write the note again")
    assert [w.value for w in app.warning] == ["Nothing was changed. The AI is busy right now. Please try again in a few minutes."]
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

    local = open_page("review", review_id=visit[1], privacy_label="Offline")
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


# ---------- Lab reports ----------
def report(patient, filename="lab.pdf", text="Haemoglobin 11.2 g/dL"):
    from app.db import database

    with database.connect() as conn:
        rid = conn.execute("INSERT INTO reports (patient_id, filename, pages) VALUES (?, ?, 1)", (patient, filename)).lastrowid
        conn.execute("INSERT INTO report_chunks (report_id, patient_id, page, text) VALUES (?, ?, 1, ?)", (rid, patient, text))
    return rid


@pytest.fixture
def answers(monkeypatch):
    """rag.answer_question without models: remembers who was asked about, and answers with that patient's number."""
    from app.services import rag

    asked = []

    def answer(patient, question, *a, **k):
        asked.append((patient, question))
        source = {"filename": "lab.pdf", "page": 1, "scanned": 0, "text": "Haemoglobin 11.2"}
        return rag.Answer(f"Answer for patient {patient}", [source], "Question: <PERSON_1> ka Hb?\n\n[1] Haemoglobin 11.2", {"PERSON": 1})

    monkeypatch.setattr(rag, "answer_question", answer)
    return asked


def test_lab_reports_is_in_the_menu_and_asks_for_the_patient_first(visit):
    import sys

    text = page_text(open_page("reports"))
    assert "Lab reports" in text and "Choose the patient whose reports" in text and "Ask about the reports" not in text
    assert list(sys.modules["shared"].PAGES)[:5] == ["home", "consultation", "review", "reports", "patients"]


def test_two_visitors_at_once_never_share_a_page(visit, monkeypatch):
    """With the pages of another run in its menu, a page can end with "This page cannot be called directly"."""
    import copy
    import sys

    import streamlit as st

    open_page()
    theirs, shown = [], []

    class Crowded(dict):
        def update(self, pages):
            super().update(pages)
            other_visitor = {k: copy.copy(p) for k, p in pages.items()}  # clicks at the same moment
            theirs.extend(other_visitor.values())
            super().update(other_visitor)

    navigation = st.navigation
    monkeypatch.setattr(sys.modules["shared"], "PAGES", Crowded())
    monkeypatch.setattr(st, "navigation", lambda pages, **k: shown.extend(pages) or navigation(pages, **k))
    assert "Asha Verma" in page_text(open_page("reports", reports_patient_id=visit[0]))  # buttons still lead to the right page
    assert shown and not {id(p) for p in shown} & {id(p) for p in theirs}


def test_without_a_report_there_is_nothing_to_ask(visit):
    app = open_page("reports", reports_patient_id=visit[0])
    text = page_text(app)
    assert "Asha Verma" in text and "Allergic to Penicillin" in text and "Change patient" in buttons(app)
    assert "Add a report first, then ask questions about it." in text and not app.text_input


def test_an_answer_shows_its_sources_and_what_the_ai_was_sent(visit, answers):
    report(visit[0])
    app = open_page("reports", reports_patient_id=visit[0])
    app.text_input(key="report_question").input("Asha ka Hb?").run()
    assert f"Answer for patient {visit[0]}" in page_text(app) and answers == [(visit[0], "Asha ka Hb?")]
    assert {"lab.pdf, page 1", "What was sent to the AI"} <= {e.label for e in app.status}  # AppTest calls an expander with an icon "status"
    assert "<PERSON_1> ka Hb?" in app.code[0].value and "1 name hidden before sending." in " ".join(c.value for c in app.caption)


def test_another_patient_starts_without_the_old_question_and_reports(visit, answers):
    other = repository.create_patient("Ravi Rao")
    report(visit[0], "asha.pdf")
    report(other, "ravi.pdf")
    app = open_page("reports", reports_patient_id=visit[0])
    app.text_input(key="report_question").input("Hb?").run()
    assert "asha.pdf" in page_text(app) and "ravi.pdf" not in page_text(app)
    press(app, "Change patient")
    assert "Choose the patient" in page_text(app) and "asha.pdf" not in page_text(app)
    app.session_state["reports_patient_id"] = other
    app.run()
    text = page_text(app)
    assert "ravi.pdf" in text and "asha.pdf" not in text and "Answer for" not in text
    assert app.text_input(key="report_question").value == "" and len(answers) == 1  # nothing was asked for Ravi


def test_the_question_is_also_cleared_when_the_page_opens_for_someone_else(visit, answers):
    """From another patient's record, without "Change patient" in between."""
    other = repository.create_patient("Ravi Rao")
    report(visit[0])
    report(other)
    app = open_page("reports", reports_patient_id=visit[0])
    app.text_input(key="report_question").input("Hb?").run()
    app.session_state["reports_patient_id"] = other
    app.run()
    assert app.text_input(key="report_question").value == "" and "Answer for" not in page_text(app) and len(answers) == 1


def test_the_record_and_the_visit_lead_to_the_reports(visit):
    report(visit[0], "asha.pdf")
    record = open_page("patients", profile_id=visit[0])
    assert "asha.pdf" in page_text(record) and not record.get("file_uploader") and not record.text_input
    press(record, "Open lab reports")
    assert record.session_state["reports_patient_id"] == visit[0] and "Ask about the reports" in page_text(record)
    app = open_page("review", review_id=visit[1])
    press(app, "Lab reports")
    assert app.session_state["reports_patient_id"] == visit[0] and "asha.pdf" in page_text(app)


def test_sample_reports_and_example_questions_are_for_the_demo_only(visit, monkeypatch, answers):
    from app.core import config

    report(visit[0], "sample_lab_report.pdf")
    samples, examples = {"Digital report", "Unclear scan", "Hindi scan"}, {"HbA1c kitna hai?", "Is haemoglobin low?", "Vitamin D kitna hai?"}
    assert not (samples | examples) & buttons(open_page("reports", reports_patient_id=visit[0]))
    monkeypatch.setattr(config, "DEMO_MODE", True)
    app = open_page("reports", reports_patient_id=visit[0])
    assert samples | examples <= buttons(app)
    assert [b.label for b in app.button if b.disabled] == ["Digital report"]  # it is already there
    press(app, "Vitamin D kitna hai?")
    assert answers == [(visit[0], "Vitamin D kitna hai?")] and app.text_input(key="report_question").value == "Vitamin D kitna hai?"


def test_the_sample_report_warns_too(visit, monkeypatch):
    """Regression: a sample put Ramesh's report into any record without the warning."""
    from app.core import config
    from app.services import rag

    open_page()  # loads ui/shared.py with demo mode off, so the page below uses the test database
    saved = []
    monkeypatch.setattr(config, "DEMO_MODE", True)  # shows the buttons
    monkeypatch.setattr(rag, "add_pages", lambda patient, pages, filename, embedder: saved.append(patient))
    app = open_page("reports", reports_patient_id=visit[0])
    press(app, "Digital report")
    warning = " ".join(w.value for w in app.warning)
    assert "Is this the right patient?" in warning and "Ramesh Gupta" in warning and "Asha Verma" in warning
    press(app, "Digital report", "Don't save")
    assert saved == []
    press(app, "Digital report")
    press(app, "Digital report", "Save it here anyway")
    assert saved == [visit[0]]

    ramesh = repository.create_patient("Ramesh Gupta")
    app = open_page("reports", reports_patient_id=ramesh)
    press(app, "Digital report")
    assert saved == [visit[0], ramesh] and not app.warning  # his own report: saved straight away


def test_the_page_says_that_your_own_file_is_welcome(visit, monkeypatch):
    from app.core import config

    full = page_text(open_page("reports", reports_patient_id=visit[0]))
    assert "Add your own report" in full and "PDF, scan or photo, up to 100 MB." in full
    assert "anyone else" not in full and "No report with you?" not in full  # a clinic adds real reports
    monkeypatch.setattr(config, "DEMO_MODE", True)
    monkeypatch.setattr(config, "MAX_REPORT_MB", 5)
    monkeypatch.setattr(config, "MAX_REPORT_PAGES", 5)
    app = open_page("reports", reports_patient_id=visit[0])
    text = page_text(app)
    parts = ["Add your own report", "PDF, scan or photo, up to 5 MB and 5 pages.", "Don't upload anyone else's report. If it is your own, cover your name first.",
             "This file is larger than 5 MB", "**No report with you?** Try one of these:"]
    assert [text.index(p) for p in parts] == sorted(text.index(p) for p in parts)
    assert app.get("file_uploader")[0].proto.max_upload_size_mb == 5
    press(app, "Add report")
    assert "Choose a PDF, scan or photo of up to 5 MB first." in " ".join(w.value for w in app.warning)


def test_a_report_that_cannot_be_read_says_what_to_do(visit, monkeypatch):
    from app.core import config
    from app.services import rag

    monkeypatch.setattr(config, "DEMO_MODE", True)

    def shown(error):
        def read(path, on_wait=None):
            raise error

        monkeypatch.setattr(rag, "read_report", read)
        app = open_page("reports", reports_patient_id=visit[0])
        press(app, "Digital report")
        return [e.value for e in app.error]

    assert shown(rag.ReportError("This PDF has 8 pages. Save fewer.")) == ["This PDF has 8 pages. Save fewer."]
    assert shown(RuntimeError("tile cannot extend outside image")) == ["This report couldn't be read. Try again, or add a clear photo of it."]


# ---------- The bar after approval ----------
@pytest.fixture
def approved(visit):
    repository.approve_note(visit[1], SOAPNote.model_validate(VALID))
    return visit


def just_approved(visit, **state):
    """The page right after the doctor pressed Approve."""
    return open_page("review", review_id=visit[1], just_approved=visit[1], **state)


def test_only_an_approved_note_has_the_bar(visit):
    draft = open_page("review", review_id=visit[1])
    assert "Note approved." not in page_text(draft) and "Next patient" not in buttons(draft)
    repository.approve_note(visit[1], SOAPNote.model_validate(VALID))
    app = just_approved(visit)
    assert "Note approved." in page_text(app) and {"Next patient", "Back to Asha Verma"} <= buttons(app)
    assert [d.proto.label for d in app.get("download_button")].count("Prescription PDF") == 2  # at the top and in the bar


def test_approving_shows_the_full_bar(visit):
    app = open_page("review", review_id=visit[1])
    press(app, "Approve note")
    assert "Note approved." in page_text(app) and "Next patient" in buttons(app)


def test_an_old_visit_only_has_the_prescription_and_the_way_back(approved):
    repository.save_consultation(repository.create_patient("Ravi Rao"), make_result())  # a draft is waiting
    app = open_page("review", review_id=approved[1])
    assert "Back to Asha Verma" in buttons(app) and [d.proto.label for d in app.get("download_button")].count("Prescription PDF") == 2
    assert "Note approved." not in page_text(app) and not {b for b in buttons(app) if b.startswith(("Next patient", "Open the next note"))}


def test_a_note_is_not_just_approved_any_more_after_leaving_it(approved):
    app = just_approved(approved)
    press(app, "Back to Asha Verma")
    assert "just_approved" not in app.session_state


def test_next_patient_starts_empty(approved):
    app = just_approved(approved, patient_id=approved[0], intake=3, use_demo=3)  # left over from the last visit
    press(app, "Next patient")
    assert "Choose the patient" in page_text(app) and "Record the visit" not in page_text(app)
    assert "patient_id" not in app.session_state
    assert app.session_state["intake"] == 4  # a new recorder, and the last demo recording doesn't start again


def test_back_to_the_patient(approved):
    repository.create_patient("Ravi Rao")
    app = just_approved(approved)
    press(app, "Back to Asha Verma")
    assert app.session_state["profile_id"] == approved[0] and "Allergic to Penicillin" in page_text(app)


def test_review_next_note_opens_the_oldest_draft(approved):
    assert not any(b.startswith("Open the next note") for b in buttons(just_approved(approved)))
    oldest = repository.save_consultation(repository.create_patient("Ravi Rao"), make_result())
    assert "Open the next note: Ravi Rao" in buttons(just_approved(approved))  # no number if it is the only one
    repository.save_consultation(repository.create_patient("Meera Joshi"), make_result())
    app = just_approved(approved)
    press(app, "Open the next note: Ravi Rao (2)")
    assert app.session_state["review_id"] == oldest
    assert "Ravi Rao" in page_text(app) and "Note approved." not in page_text(app)


def test_the_bar_is_hidden_while_editing_and_confirming(approved):
    editing = just_approved(approved, **{f"edit-{approved[1]}": True})
    assert "Save and approve" in buttons(editing) and "Next patient" not in buttons(editing)
    note = SOAPNote.model_validate(VALID).model_dump()
    note["plan"]["medications"] = [{"name": "Augmentin 625"}]
    confirming = just_approved(approved, **{f"check-{approved[1]}": note})
    assert "Approve anyway" in buttons(confirming) and "Next patient" not in buttons(confirming)


# ---------- New consultation never keeps the last patient ----------
def test_new_consultation_asks_for_the_patient_again(visit):
    """Regression: from Home it opened with the patient chosen before, so a visit could land in the wrong record."""
    app = open_page(patient_id=visit[0])  # chosen earlier, then back to Home
    press(app, "New consultation")
    assert "Choose the patient" in page_text(app) and "patient_id" not in app.session_state
    repository.approve_note(visit[1], SOAPNote.model_validate(VALID))
    app = open_page("review", patient_id=visit[0])  # "Every note is approved" has the same button
    press(app, "New consultation")
    assert "Choose the patient" in page_text(app) and "patient_id" not in app.session_state


def test_new_consultation_from_a_record_keeps_that_patient(visit):
    app = open_page("patients", profile_id=visit[0], patient_id=repository.create_patient("Ravi Rao"))
    press(app, "New consultation")
    assert app.session_state["patient_id"] == visit[0] and "Asha Verma</h1>" in page_text(app)


# ---------- One line on every page: what to do there ----------
def test_every_page_says_what_to_do(visit, monkeypatch):
    import re

    from app.core import config

    monkeypatch.setattr(config, "SHOW_SYSTEM_PAGE", True)
    patient, cid = visit

    def line(page=None, **state):
        text = page_text(open_page(page, **state))
        assert text.count("<h1") == 1
        found = re.search(r'<div class="page-todo">(.+?)</div>', text) or re.search(r'<div class="page-sub">(.+?)</div>', text)
        return found.group(1)

    assert "One note is waiting: open it to check and approve." in line()
    assert line("consultation").startswith("Choose the patient")
    assert line("consultation", patient_id=patient).startswith("Ask the patient")
    assert line("review").startswith("Open a note") and line("review", review_id=cid).startswith("Compare the note")
    assert line("reports").startswith("Choose the patient") and line("reports", reports_patient_id=patient).startswith("Add a lab report")
    assert line("patients").startswith("Find a patient") and line("patients", profile_id=patient).startswith("Open an earlier consultation")
    repository.approve_note(cid, SOAPNote.model_validate(VALID))
    assert line("review").startswith("New notes wait here") and line("review", review_id=cid).startswith("Print the prescription")
    assert "Every note is approved. Start a new consultation." in line()


# ---------- What a visitor sees first ----------
BIG_LINE = "CliniScan listens to the doctor and patient, and writes the doctor’s notes."


@pytest.fixture
def demo(visit, tmp_path, monkeypatch):
    """The public demo: made-up patients in a folder of the visitor's own."""
    import sys

    open_page()  # puts ui/ on the path
    shared = sys.modules["shared"]
    monkeypatch.setattr(shared, "DEMO_MODE", True)
    monkeypatch.setattr(shared, "DEMO_DIR", tmp_path / "demo")
    monkeypatch.setattr(database, "workspace", database.workspace)  # restored after the test


def test_the_demo_first_says_what_it_is(demo):
    app = open_page()
    blocks = [m.value for m in app.main.markdown]
    assert BIG_LINE in blocks[0] and "Hindi, English or a mix of both" in blocks[0]
    text = " ".join(blocks)
    order = [BIG_LINE, "in about 20 seconds", "<h2>The conversation", "<h2>The doctor’s notes", "A sample clinic", "made-up patients", "Good ", "s patients</h2>", "Recent patients"]
    places = [text.index(part) for part in order]
    assert places == sorted(places)
    assert text.count("This is a demo with made-up patients") == 1 and text.count("<h1") == 1
    assert [b.label for b in app.main.button if b.proto.type == "primary"] == ["Try a sample consultation"]


def test_the_full_app_has_no_introduction(visit):
    app = open_page()
    assert BIG_LINE not in page_text(app) and "A sample clinic" not in page_text(app) and "<h2>The doctor’s notes" not in page_text(app)
    assert "See how it works" not in buttons(app)
    assert 'class="page-title">Good ' in page_text(app)


def test_the_three_buttons_open_the_right_page(demo):
    app = open_page()
    press(app, "Try a sample consultation")
    assert app.session_state["current_page"] == "consultation" and "Ramesh Gupta</h1>" in page_text(app)
    app = open_page()
    press(app, "See an allergy warning")
    assert app.session_state["current_page"] == "review" and "Sunita Verma</h1>" in page_text(app)
    assert "Augmentin 625: patient is allergic to Penicillin" in " ".join(e.value for e in app.error)
    app = open_page(reports_patient_id=1)  # another patient, left open by an earlier look
    press(app, "Ask about a lab report")
    assert app.session_state["current_page"] == "reports" and "Ramesh Gupta</h1>" in page_text(app)


def test_the_digital_sample_goes_straight_into_rameshs_record(demo, monkeypatch):
    from app.core import config
    from app.services import rag

    monkeypatch.setattr(config, "DEMO_MODE", True)
    monkeypatch.setattr(rag, "add_pages", lambda patient, pages, filename, embedder:
                        repository.add_report(patient, filename, len(pages), [(1, pages[0].text)]))
    app = open_page()
    press(app, "Ask about a lab report")
    app.switch_page("views/reports.py")
    assert "HbA1c kitna hai?" not in buttons(app)
    press(app, "Digital report")
    assert not app.warning and "sample_lab_report.pdf" in page_text(app) and "HbA1c kitna hai?" in buttons(app)


def test_the_buttons_are_off_when_the_visitor_deleted_their_patients(demo, tmp_path):
    app = open_page()
    [copy] = (tmp_path / "demo").glob("*/*.db")
    for p in repository.list_patients(db_path=copy):
        repository.delete_patient(p["id"], db_path=copy)
    app.run()
    assert not app.exception
    assert [b.label for b in app.main.button if b.disabled] == ["Try a sample consultation", "See an allergy warning", "Ask about a lab report"]


def test_how_it_works_opens_from_home_and_says_the_same_numbers_as_the_readme(demo):
    from pathlib import Path

    app = open_page()
    press(app, "See how it works")
    text = page_text(app)
    assert not app.exception and "How it works</h1>" in text and "Why it is built this way" in text
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    for number in ("450 of 464", "86%", "30 of 30", "22%", "84 of 85"):
        assert number in text and number in readme, number


def test_the_example_on_home_is_what_was_really_said_and_written(demo):
    """The example is typed by hand, so it must keep matching the demo visit (as the speech model spelled it) and its saved note."""
    import json
    import re
    from pathlib import Path

    samples = Path(__file__).resolve().parents[1] / "samples"
    said = " ".join(u["text"] for u in json.loads((samples / "demo_hinglish.json").read_text(encoding="utf-8"))["utterances"])
    note = json.dumps(json.loads((samples / "saved_results.json").read_text(encoding="utf-8"))["visits"]["Sunita Verma"]["note"]).lower()
    home = page_text(open_page())
    for shown, heard in (("do hafte se", "do hafte se"), ("Metformin 500, din mein do baar", "metformin 500, din mein do baar"),
                         ("kai baar lena bhool gayi", "baar lena bul gai"), ("penicillin se", "penicillin se")):
        assert shown in home and heard in said
    for shown, written in (("2 weeks", r"(2|two) weeks|2-week"), ("missed many times", r"miss|forg"), ("Penicillin", "penicillin"),
                           ("HbA1c and fasting sugar", "hba1c"), ("After 1 week", r"(1|one) week")):
        assert shown in home and re.search(written, note), shown


def test_a_draft_opens_as_a_note_and_the_form_only_on_edit(visit):
    app = open_page("review", review_id=visit[1])
    assert '<div class="complaint">Fever</div>' in page_text(app) and "Empty in this note:" in page_text(app) and not app.text_input
    press(app, "Edit note")
    app.text_input[0].input("Changed by mistake").run()
    press(app, "Close without saving")
    assert not app.text_input and "Changed by mistake" not in page_text(app)
    press(app, "Edit note")
    assert app.text_input[0].value == "Fever"  # the old words don't come back
    app.text_input[0].input("Fever since Monday").run()
    press(app, "Save and approve")
    saved_visit = repository.get_consultation(visit[1])
    assert saved_visit["reviewed"] and saved_visit["soap"]["chief_complaint"] == "Fever since Monday"


def test_sunitas_medicine_can_be_changed_after_the_warning(demo):
    app = open_page()
    press(app, "See an allergy warning")
    app.switch_page("views/review.py")
    assert "Patient is allergic</em>" in page_text(app) and "Press Approve note" in app.error[0].value
    press(app, "Approve note")
    assert "Check before approving." in " ".join(e.value for e in app.error)
    press(app, "Go back and change")
    assert app.text_input and "Save and approve" in app.error[0].value  # the form is open, and the hint says what to do in it


def test_the_doctor_is_asked_about_an_allergy_the_check_does_not_know(visit):
    def warnings():
        return " ".join(w.value for w in open_page("review", review_id=visit[1]).warning)

    assert "Ask the patient about this allergy" not in warnings()  # Penicillin
    note = SOAPNote.model_validate(repository.get_consultation(visit[1])["soap"])
    note.subjective.allergies = ["diffen"]
    repository.update_note(visit[1], note, reviewed=False)
    assert "Ask the patient about this allergy: diffen." in warnings()


def test_a_recent_patient_is_one_click_away(visit):
    for page, key in (("consultation", "patient_id"), ("reports", "reports_patient_id")):
        app = open_page(page)
        press(app, "Asha Verma")
        assert app.session_state[key] == visit[0] and "Asha Verma</h1>" in page_text(app)


def test_the_sample_report_is_the_first_thing_to_press_in_the_demo(demo, monkeypatch):
    from app.core import config
    from app.services import rag

    monkeypatch.setattr(config, "DEMO_MODE", True)
    monkeypatch.setattr(rag, "add_pages", lambda patient, pages, filename, embedder:
                        repository.add_report(patient, filename, len(pages), [(1, pages[0].text)]))
    app = open_page()
    press(app, "Ask about a lab report")
    app.switch_page("views/reports.py")
    press(app, "Use the sample report")
    assert "HbA1c kitna hai?" in buttons(app) and "Use the sample report" not in buttons(app)
