"""SQLite connection and schema."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path

from app.core.config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS patients (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    age         INTEGER,
    sex         TEXT,
    phone       TEXT,
    allergies   TEXT,   -- comma-separated
    conditions  TEXT,   -- comma-separated, e.g. "Type 2 diabetes, Hypertension"
    created_at  TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS consultations (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id           INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    created_at           TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    language             TEXT,
    audio_seconds        REAL,
    transcript_json      TEXT NOT NULL,   -- utterances with real text (local only)
    redacted_transcript  TEXT,            -- what was sent to the LLM
    soap_json            TEXT,            -- validated SOAP note, NULL if generation failed
    role_method          TEXT,
    llm_provider         TEXT,
    reviewed             INTEGER NOT NULL DEFAULT 0,  -- 1 once the doctor has checked/edited the note
    reviewed_at          TEXT,
    masked_json          TEXT,            -- how many identifiers of each kind were masked
    note_seconds         REAL,            -- processing time from audio to draft note
    patient_summary      TEXT             -- plain-language instructions for the patient
);

CREATE TABLE IF NOT EXISTS reports (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id   INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    filename     TEXT NOT NULL,
    uploaded_at  TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    pages        INTEGER
);

CREATE TABLE IF NOT EXISTS report_chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    report_id   INTEGER NOT NULL REFERENCES reports(id) ON DELETE CASCADE,
    patient_id  INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    page        INTEGER NOT NULL,
    text        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id               TEXT PRIMARY KEY,
    status           TEXT NOT NULL,      -- queued, running, done, failed
    stage            TEXT,
    patient_id       INTEGER,
    consultation_id  INTEGER,
    error            TEXT,
    created_at       TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    updated_at       TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE INDEX IF NOT EXISTS idx_consultations_patient ON consultations(patient_id);
CREATE INDEX IF NOT EXISTS idx_chunks_patient ON report_chunks(patient_id);
"""


@contextmanager
def connect(db_path=None):
    path = Path(db_path or DB_PATH)
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


# Columns added after the first release, for databases created before them.
MIGRATIONS = [
    ("consultations", "reviewed", "INTEGER NOT NULL DEFAULT 0"),
    ("consultations", "reviewed_at", "TEXT"),
    ("consultations", "masked_json", "TEXT"),
    ("consultations", "note_seconds", "REAL"),
    ("consultations", "patient_summary", "TEXT"),
    ("patients", "allergies", "TEXT"),
    ("patients", "conditions", "TEXT"),
]


def init_db(db_path=None):
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)
        for table, column, definition in MIGRATIONS:
            existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
            if column not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
