"""All SQL queries."""

import json
import re
from datetime import date, datetime

from app.db.database import connect, index_file
from app.services import roles
from app.services.safety import allergy_list


def _now():
    """
    Local time, always written explicitly. Databases made by the first version have a UTC
    column default, and CREATE TABLE IF NOT EXISTS never updates it.
    """
    return datetime.now().isoformat(sep=" ", timespec="seconds")


# ---------- Patients ----------
def create_patient(name, age=None, sex=None, phone=None, allergies=None, conditions=None, db_path=None):
    with connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO patients (name, age, sex, phone, allergies, conditions, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (name.strip(), age, sex, phone, allergies, conditions, _now()),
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
    index = index_file(patient_id, index_dir)
    index.unlink(missing_ok=True)


def list_patients(search="", db_path=None):
    with connect(db_path) as conn:
        rows = conn.execute(
            """SELECT p.*, COUNT(c.id) AS consultations, MAX(c.created_at) AS last_visit
               FROM patients p LEFT JOIN consultations c ON c.patient_id = p.id
               WHERE p.name LIKE ? OR REPLACE(COALESCE(p.phone, ''), ' ', '') LIKE ?
               GROUP BY p.id ORDER BY COALESCE(MAX(c.created_at), p.created_at) DESC""",
            (f"%{search.strip()}%", f"%{search.replace(' ', '')}%"),
        ).fetchall()
        return [dict(r) for r in rows]


# ---------- Consultations ----------
def save_consultation(patient_id, result, language=None, llm_provider=None, note=None, reviewed=False,
                      note_seconds=None, consent=False, db_path=None):
    """
    Store a pipeline.ConsultationResult. `consent`: the patient agreed to be recorded. `note` is the doctor's edited version,
    if any; otherwise the AI draft is stored. Returns the new consultation id.
    """
    note = note or result.note
    transcript = [{"speaker": u.speaker, "start": u.start, "end": u.end, "text": u.text} for u in result.utterances]
    with connect(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO consultations (patient_id, language, audio_seconds, transcript_json,
                   redacted_transcript, soap_json, role_method, llm_provider, reviewed, reviewed_at,
                   masked_json, note_seconds, consent_at, saved_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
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
                _now() if reviewed else None,
                json.dumps(result.redaction.counts),
                note_seconds,
                _now() if consent else None,
                json.dumps(getattr(result, "saved", [])),
                _now(),
            ),
        )
        return cur.lastrowid


def update_note(consultation_id, note, reviewed=True, llm_provider=None, saved=None, db_path=None):
    """
    Replace the note: the doctor's reviewed version, or a regenerated draft (reviewed=False, with the provider that wrote it).
    Patient instructions written from the old note are cleared if the note changed, so a
    stale dose can never be handed to the patient. saved: True or False for a note that was written again (see _mark_saved).
    """
    note_json = note.model_dump_json()
    with connect(db_path) as conn:
        conn.execute(
            """UPDATE consultations SET
                   patient_summary = CASE WHEN soap_json = ? THEN patient_summary END,
                   soap_json = ?, reviewed = ?,
                   llm_provider = COALESCE(?, llm_provider),
                   reviewed_at = ? WHERE id = ?""",
            (note_json, note_json, int(reviewed), llm_provider, _now() if reviewed else None, consultation_id),
        )
        if saved is not None:
            _mark_saved(conn, consultation_id, "note", saved)


def _mark_saved(conn, consultation_id, part, saved):
    """Remember whether a part of the visit ("speakers", "note", "sources", "instructions") is a result from an earlier run (services/saved.py)."""
    parts = json.loads(conn.execute("SELECT saved_json FROM consultations WHERE id = ?", (consultation_id,)).fetchone()[0] or "[]")
    parts = [p for p in parts if p != part] + ([part] if saved else [])
    conn.execute("UPDATE consultations SET saved_json = ? WHERE id = ?", (json.dumps(parts), consultation_id))


def approve_note(consultation_id, note, db_path=None):
    """
    The doctor's approval, used by the UI and the API: save the note as reviewed and copy
    allergies mentioned in the visit to the patient's record. Returns the allergies added.
    """
    update_note(consultation_id, note, reviewed=True, db_path=db_path)
    patient_id = get_consultation(consultation_id, db_path=db_path)["patient_id"]
    return add_allergies(patient_id, note.subjective.allergies, db_path=db_path)


def add_allergies(patient_id, allergies, db_path=None):
    """Add allergies found in a visit to the patient's record (no duplicates). Returns the ones added or made more exact."""
    patient = get_patient(patient_id, db_path=db_path)
    current = allergy_list(patient.get("allergies") or "")
    merged = allergy_list(current, allergies)
    added = [a for a in merged if a not in current]
    if added:
        with connect(db_path) as conn:
            conn.execute("UPDATE patients SET allergies = ? WHERE id = ?", (", ".join(merged), patient_id))
    return added


def swap_speakers(consultation_id, note=None, llm_provider=None, db_path=None):
    """
    Exchange Doctor and Patient in the stored conversation. `note` is the draft written again from the corrected labels; it is
    saved in the same step, so a note from the old labels is never shown as if it came from the new ones.
    """
    c = get_consultation(consultation_id, db_path=db_path)
    sent = re.sub(r"^(Doctor|Patient)(?=: )", lambda m: roles.SWAP[m.group()], c["redacted_transcript"] or "", flags=re.MULTILINE)
    with connect(db_path) as conn:
        conn.execute("UPDATE consultations SET transcript_json = ?, redacted_transcript = ?, role_method = 'doctor', sources_json = NULL WHERE id = ?",
                     (json.dumps(roles.swap(c["transcript"]), ensure_ascii=False), sent, consultation_id))
        for part in ("speakers", "sources") + (("note", "instructions") if note else ()):
            _mark_saved(conn, consultation_id, part, False)
        if note:
            conn.execute("UPDATE consultations SET soap_json = ?, llm_provider = ?, reviewed = 0, reviewed_at = NULL, patient_summary = NULL WHERE id = ?",
                         (note.model_dump_json(), llm_provider, consultation_id))


def set_sources(consultation_id, sources, saved=False, db_path=None):
    with connect(db_path) as conn:
        _mark_saved(conn, consultation_id, "sources", saved)
        conn.execute("UPDATE consultations SET sources_json = ? WHERE id = ?", (json.dumps(sources, ensure_ascii=False), consultation_id))


def set_patient_summary(consultation_id, text, saved=False, db_path=None):
    with connect(db_path) as conn:
        _mark_saved(conn, consultation_id, "instructions", saved)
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


def count_drafts(db_path=None):
    with connect(db_path) as conn:
        return conn.execute("SELECT COUNT(*) FROM consultations WHERE reviewed = 0").fetchone()[0]


def todays_consultations(db_path=None):
    with connect(db_path) as conn:
        rows = conn.execute(
            """SELECT c.*, p.name AS patient_name, p.age, p.sex FROM consultations c
               JOIN patients p ON p.id = c.patient_id
               WHERE date(c.created_at) = ? ORDER BY c.created_at, c.id""",
            (date.today().isoformat(),),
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


def has_consultations(db_path=None):
    with connect(db_path) as conn:
        return conn.execute("SELECT 1 FROM consultations LIMIT 1").fetchone() is not None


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
    d["sources"] = json.loads(d.pop("sources_json") or "null")
    d["saved"] = json.loads(d.pop("saved_json") or "[]")
    return d


# ---------- Reports (RAG) ----------
def add_report(patient_id, filename, pages, chunks, scanned=0, db_path=None):
    """chunks: list of (page, text). scanned: pages read by OCR. Returns (report_id, [chunk ids])."""
    with connect(db_path) as conn:
        report_id = conn.execute(
            "INSERT INTO reports (patient_id, filename, pages, scanned, uploaded_at) VALUES (?, ?, ?, ?, ?)",
            (patient_id, filename, pages, scanned, _now()),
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
            """SELECT ch.id, ch.page, ch.text, ch.report_id, r.filename, r.scanned, r.uploaded_at
               FROM report_chunks ch JOIN reports r ON r.id = ch.report_id
               WHERE ch.patient_id = ? ORDER BY ch.id""",
            (patient_id,),
        ).fetchall()
        return [dict(r) for r in rows]


# ---------- Jobs (background processing) ----------
def create_job(job_id, patient_id, db_path=None):
    with connect(db_path) as conn:
        conn.execute("INSERT INTO jobs (id, status, stage, patient_id, created_at, updated_at) "
                     "VALUES (?, 'queued', 'queued', ?, ?, ?)", (job_id, patient_id, _now(), _now()))


def update_job(job_id, db_path=None, **fields):
    allowed = {"status", "stage", "consultation_id", "error"}
    sets = {k: v for k, v in fields.items() if k in allowed}
    if not sets:
        return
    assignments = ", ".join(f"{k} = ?" for k in sets) + ", updated_at = ?"
    with connect(db_path) as conn:
        conn.execute(f"UPDATE jobs SET {assignments} WHERE id = ?", (*sets.values(), _now(), job_id))


def get_job(job_id, db_path=None):
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return dict(row) if row else None


def fail_unfinished_jobs(db_path=None):
    """Mark jobs left queued/running by a restart as failed. Returns how many."""
    with connect(db_path) as conn:
        cur = conn.execute(
            """UPDATE jobs SET status = 'failed', error = 'Server restarted before the job finished',
                   updated_at = ? WHERE status IN ('queued', 'running')""",
            (_now(),),
        )
        return cur.rowcount
