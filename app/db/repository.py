"""All SQL queries."""

import json
from pathlib import Path

from app.core.config import INDEX_DIR
from app.db.database import connect


# ---------- Patients ----------
def create_patient(name, age=None, sex=None, phone=None, allergies=None, conditions=None, db_path=None):
    with connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO patients (name, age, sex, phone, allergies, conditions) VALUES (?, ?, ?, ?, ?, ?)",
            (name.strip(), age, sex, phone, allergies, conditions),
        )
        return cur.lastrowid


def get_patient(patient_id, db_path=None):
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone()
        return dict(row) if row else None


def update_patient(patient_id, name, age=None, sex=None, phone=None, allergies=None, conditions=None,
                   db_path=None):
    with connect(db_path) as conn:
        conn.execute(
            "UPDATE patients SET name = ?, age = ?, sex = ?, phone = ?, allergies = ?, conditions = ? WHERE id = ?",
            (name.strip(), age, sex, phone, allergies, conditions, patient_id),
        )


def delete_patient(patient_id, db_path=None, index_dir=None):
    """Removes the patient, their consultations, reports and report index."""
    with connect(db_path) as conn:
        conn.execute("DELETE FROM patients WHERE id = ?", (patient_id,))
    index = Path(index_dir or INDEX_DIR) / f"patient_{patient_id}.faiss"
    index.unlink(missing_ok=True)


def list_patients(search="", db_path=None):
    with connect(db_path) as conn:
        rows = conn.execute(
            """SELECT p.*, COUNT(c.id) AS consultations, MAX(c.created_at) AS last_visit
               FROM patients p LEFT JOIN consultations c ON c.patient_id = p.id
               WHERE p.name LIKE ? GROUP BY p.id ORDER BY COALESCE(MAX(c.created_at), p.created_at) DESC""",
            (f"%{search.strip()}%",),
        ).fetchall()
        return [dict(r) for r in rows]


# ---------- Consultations ----------
def save_consultation(patient_id, result, language=None, llm_provider=None, note=None, reviewed=False,
                      note_seconds=None, db_path=None):
    """
    Store a pipeline.ConsultationResult. `note` is the doctor's edited version,
    if any; otherwise the AI draft is stored. Returns the new consultation id.
    """
    note = note or result.note
    transcript = [{"speaker": u.speaker, "start": u.start, "end": u.end, "text": u.text} for u in result.utterances]
    with connect(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO consultations (patient_id, language, audio_seconds, transcript_json,
                   redacted_transcript, soap_json, role_method, llm_provider, reviewed, reviewed_at,
                   masked_json, note_seconds)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CASE WHEN ? THEN datetime('now', 'localtime') END, ?, ?)""",
            (
                patient_id,
                language or result.transcription.language,
                result.transcription.duration,
                json.dumps(transcript, ensure_ascii=False),
                result.labelled_text(redacted=True),
                note.model_dump_json() if note else None,
                result.role_method,
                llm_provider,
                int(reviewed),
                int(reviewed),
                json.dumps(result.redaction.counts),
                note_seconds,
            ),
        )
        return cur.lastrowid


def update_note(consultation_id, note, reviewed=True, db_path=None):
    """Replace the note: the doctor's reviewed version, or a regenerated draft (reviewed=False)."""
    with connect(db_path) as conn:
        conn.execute(
            """UPDATE consultations SET soap_json = ?, reviewed = ?,
                   reviewed_at = CASE WHEN ? THEN datetime('now', 'localtime') END WHERE id = ?""",
            (note.model_dump_json(), int(reviewed), int(reviewed), consultation_id),
        )


def set_patient_summary(consultation_id, text, db_path=None):
    with connect(db_path) as conn:
        conn.execute("UPDATE consultations SET patient_summary = ? WHERE id = ?", (text, consultation_id))


def list_drafts(limit=20, db_path=None):
    """Notes not yet reviewed, newest first, with the patient's name."""
    with connect(db_path) as conn:
        rows = conn.execute(
            """SELECT c.*, p.name AS patient_name, p.age, p.sex FROM consultations c
               JOIN patients p ON p.id = c.patient_id
               WHERE c.reviewed = 0 ORDER BY c.created_at DESC, c.id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [_consultation(r) for r in rows]


def todays_consultations(db_path=None):
    with connect(db_path) as conn:
        rows = conn.execute(
            """SELECT c.*, p.name AS patient_name, p.age, p.sex FROM consultations c
               JOIN patients p ON p.id = c.patient_id
               WHERE date(c.created_at) = date('now', 'localtime') ORDER BY c.created_at, c.id""",
        ).fetchall()
        return [_consultation(r) for r in rows]


def dashboard_stats(db_path=None):
    today = todays_consultations(db_path=db_path)
    with connect(db_path) as conn:
        to_review = conn.execute("SELECT COUNT(*) FROM consultations WHERE reviewed = 0").fetchone()[0]
        patients = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
    times = [c["note_seconds"] for c in today if c["note_seconds"]]
    return {
        "visits_today": len(today),
        "to_review": to_review,
        "patients": patients,
        "masked_today": sum(sum(c["masked"].values()) for c in today),
        "avg_note_seconds": sum(times) / len(times) if times else None,
    }


def delete_consultation(consultation_id, db_path=None):
    with connect(db_path) as conn:
        conn.execute("DELETE FROM consultations WHERE id = ?", (consultation_id,))


def list_consultations(patient_id, db_path=None):
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM consultations WHERE patient_id = ? ORDER BY created_at DESC, id DESC", (patient_id,)
        ).fetchall()
        return [_consultation(r) for r in rows]


def get_consultation(consultation_id, db_path=None):
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM consultations WHERE id = ?", (consultation_id,)).fetchone()
        return _consultation(row) if row else None


def _consultation(row):
    d = dict(row)
    d["transcript"] = json.loads(d.pop("transcript_json"))
    d["soap"] = json.loads(d.pop("soap_json")) if d["soap_json"] else None
    d["masked"] = json.loads(d.pop("masked_json") or "{}")
    return d


# ---------- Reports (RAG) ----------
def add_report(patient_id, filename, pages, chunks, db_path=None):
    """chunks: list of (page, text). Returns (report_id, [chunk ids])."""
    with connect(db_path) as conn:
        report_id = conn.execute(
            "INSERT INTO reports (patient_id, filename, pages) VALUES (?, ?, ?)", (patient_id, filename, pages)
        ).lastrowid
        ids = [
            conn.execute(
                "INSERT INTO report_chunks (report_id, patient_id, page, text) VALUES (?, ?, ?, ?)",
                (report_id, patient_id, page, text),
            ).lastrowid
            for page, text in chunks
        ]
        return report_id, ids


def list_reports(patient_id, db_path=None):
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM reports WHERE patient_id = ? ORDER BY uploaded_at DESC, id DESC", (patient_id,)
        ).fetchall()
        return [dict(r) for r in rows]


def delete_report(report_id, db_path=None):
    """Delete a report and return its chunk ids, so they can be dropped from the index."""
    with connect(db_path) as conn:
        ids = [r["id"] for r in conn.execute("SELECT id FROM report_chunks WHERE report_id = ?", (report_id,))]
        conn.execute("DELETE FROM reports WHERE id = ?", (report_id,))
        return ids


def get_chunks(patient_id, db_path=None):
    with connect(db_path) as conn:
        rows = conn.execute(
            """SELECT ch.id, ch.page, ch.text, ch.report_id, r.filename
               FROM report_chunks ch JOIN reports r ON r.id = ch.report_id
               WHERE ch.patient_id = ? ORDER BY ch.id""",
            (patient_id,),
        ).fetchall()
        return [dict(r) for r in rows]


# ---------- Jobs (background processing) ----------
def create_job(job_id, patient_id, db_path=None):
    with connect(db_path) as conn:
        conn.execute("INSERT INTO jobs (id, status, stage, patient_id) VALUES (?, 'queued', 'queued', ?)",
                     (job_id, patient_id))


def update_job(job_id, db_path=None, **fields):
    allowed = {"status", "stage", "consultation_id", "error"}
    sets = {k: v for k, v in fields.items() if k in allowed}
    if not sets:
        return
    assignments = ", ".join(f"{k} = ?" for k in sets) + ", updated_at = datetime('now', 'localtime')"
    with connect(db_path) as conn:
        conn.execute(f"UPDATE jobs SET {assignments} WHERE id = ?", (*sets.values(), job_id))


def get_job(job_id, db_path=None):
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return dict(row) if row else None
