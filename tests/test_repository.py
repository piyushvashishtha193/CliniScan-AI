from app.db import repository
from app.db.database import init_db
from tests.test_pipeline import make_result


def test_patients_and_consultations(tmp_path):
    db = tmp_path / "t.db"
    init_db(db)
    ramesh = repository.create_patient("Ramesh Sharma", 45, "M", db_path=db)
    repository.create_patient("Sunita Verma", 38, "F", db_path=db)

    consultation_id = repository.save_consultation(ramesh, make_result(), language="hi", llm_provider="gemini", db_path=db)

    saved = repository.get_consultation(consultation_id, db_path=db)
    assert saved["patient_id"] == ramesh
    assert saved["transcript"][0]["speaker"] == "Doctor"
    assert saved["soap"]["chief_complaint"] == "Fever"
    assert "<PERSON_1>" in saved["redacted_transcript"]

    patients = repository.list_patients(db_path=db)
    assert patients[0]["name"] == "Ramesh Sharma" and patients[0]["consultations"] == 1
    assert [p["name"] for p in repository.list_patients("sun", db_path=db)] == ["Sunita Verma"]
    assert len(repository.list_consultations(ramesh, db_path=db)) == 1


def test_jobs(tmp_path):
    db = tmp_path / "t.db"
    init_db(db)
    repository.create_job("abc", 1, db_path=db)
    repository.update_job("abc", status="done", stage="done", consultation_id=7, db_path=db)
    job = repository.get_job("abc", db_path=db)
    assert job["status"] == "done" and job["consultation_id"] == 7


def test_review_edit_delete(tmp_path):
    from app.schemas.soap import SOAPNote

    db, idx = tmp_path / "t.db", tmp_path / "idx"
    init_db(db)
    pid = repository.create_patient("Ramesh Sharma", db_path=db)
    idx.mkdir()
    (idx / f"patient_{pid}.faiss").write_bytes(b"x")
    result = make_result()
    edited = result.note.model_copy(update={"chief_complaint": "Fever, checked"})
    cid = repository.save_consultation(pid, result, note=edited, reviewed=True, db_path=db)
    saved = repository.get_consultation(cid, db_path=db)
    assert saved["reviewed"] == 1 and saved["reviewed_at"] and saved["soap"]["chief_complaint"] == "Fever, checked"

    repository.update_note(cid, SOAPNote.model_validate(saved["soap"] | {"chief_complaint": "Viral fever"}), db_path=db)
    assert repository.get_consultation(cid, db_path=db)["soap"]["chief_complaint"] == "Viral fever"

    repository.update_patient(pid, "Ramesh K Sharma", 46, "M", None, db_path=db)
    assert repository.get_patient(pid, db_path=db)["age"] == 46

    repository.delete_patient(pid, db_path=db, index_dir=idx)
    assert repository.get_patient(pid, db_path=db) is None
    assert repository.get_consultation(cid, db_path=db) is None  # cascaded
    assert not (idx / f"patient_{pid}.faiss").exists()


def test_old_database_gets_new_columns(tmp_path):
    import sqlite3

    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE consultations (id INTEGER PRIMARY KEY, patient_id INTEGER, transcript_json TEXT)")
    conn.close()
    init_db(db)
    conn = sqlite3.connect(db)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(consultations)")}
    assert {"reviewed", "reviewed_at"} <= columns


def test_drafts_dashboard_and_patient_fields(tmp_path):
    db = tmp_path / "t.db"
    init_db(db)
    pid = repository.create_patient("Ramesh Sharma", 45, "M", allergies="Sulfa drugs", conditions="Type 2 diabetes",
                                    db_path=db)
    assert repository.get_patient(pid, db_path=db)["allergies"] == "Sulfa drugs"

    draft = repository.save_consultation(pid, make_result(), note_seconds=12.0, db_path=db)
    done = repository.save_consultation(pid, make_result(), reviewed=True, note_seconds=8.0, db_path=db)
    assert [d["id"] for d in repository.list_drafts(db_path=db)] == [draft]
    assert repository.get_consultation(draft, db_path=db)["masked"] == {"PERSON": 1}

    stats = repository.dashboard_stats(db_path=db)
    assert stats["visits_today"] == 2 and stats["to_review"] == 1 and stats["patients"] == 1
    assert stats["masked_today"] == 2 and stats["avg_note_seconds"] == 10.0

    repository.set_patient_summary(done, "Dolo 650 din mein teen baar.", db_path=db)
    assert repository.get_consultation(done, db_path=db)["patient_summary"].startswith("Dolo")
