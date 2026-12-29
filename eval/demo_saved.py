"""
Save real AI results for the public demo, shown when the AI is busy (app/services/saved.py):

    python -m eval.demo_saved                  (everything)
    python -m eval.demo_saved "Sunita Verma"   (only this visit; or "Sunita's draft", or the file name of a report)

For each of the three demo visits: speakers, note, "Where it was said" and the instructions in both languages. The last two also for
Sunita's draft that is in the demo from the start. For each of the three sample reports: the answers to the example questions of the
Lab reports page. About 30 calls of Gemini. Nothing is written if one of them fails. Read the file before you commit it: visitors
will see it.

Run it again after a change to a prompt, a demo transcript or a sample report.
"""

import json
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

from app.api.models import models
from app.core import config
from app.db import database, demo, repository
from app.schemas.soap import SOAPNote
from app.services import llm, notes, pipeline, rag, saved, sources

SAMPLES = Path("samples")
VISITS = {"demo_hinglish.json": "Sunita Verma", "demo_ramesh.json": "Ramesh Gupta", "demo_transcript.json": "Aarav Mehta"}
DRAFTS = {"Sunita's draft": ("Sunita Verma", demo.THROAT)}
REPORTS = {"sample_lab_report.pdf": "Ramesh Gupta", "sample_lab_report_scan.pdf": "Ramesh Sharma", "sample_lab_report_hindi_scan.pdf": "Sunita Verma"}
QUESTIONS = ["HbA1c kitna hai?", "Is haemoglobin low?", "Vitamin D kitna hai?"]  # EXAMPLES in ui/views/reports.py
PAUSE = 5  # seconds between two calls: the free limit is 15 a minute


def ask(step, *args, **kwargs):
    result = step(*args, provider="gemini", **kwargs)
    time.sleep(PAUSE)
    return result


def visit(transcript, patient):
    result = ask(pipeline.run_transcript, SAMPLES / transcript, analyzer=models.analyzer, patient_name=patient)
    if result.role_method != "llm" or not result.note:
        raise SystemExit(f"Nothing was saved: the AI is busy ({transcript}: {result.note_error or 'speakers'}).")
    said = [{"speaker": u.speaker, "text": u.text} for u in result.utterances]
    _, heard, *_ = pipeline.load_transcript(SAMPLES / transcript)
    return {"transcript": transcript, "speakers": speakers(heard, result.utterances)} | after_the_note(said, result.note.model_dump(), patient)


def after_the_note(said, note, patient):
    return {
        "conversation": saved.fingerprint(said),
        "note": note,
        "sources": ask(sources.find_sources, said, note, patient, models.analyzer),
        "instructions": instructions(note, pipeline.names_in(said, patient, models.analyzer)),
    }


def draft(patient, ready):
    return after_the_note([{"speaker": speaker, "text": text} for speaker, text in ready["talk"]], SOAPNote.model_validate(ready["note"]).model_dump(), patient)


def instructions(note, names):
    """In both languages, without the greeting, which has the patient's name."""
    try:
        notes.plan_items(note)
    except notes.NothingToTell:  # the English clip ends before the doctor says what to do
        return {}
    return {language: ask(notes.generate_patient_summary, note, names, language).split("\n", 1)[1] for language in notes.LANGUAGES}


def speakers(heard, labelled):
    """{label of the transcript: role}, from who speaks at the time of each voice's first words."""
    first = {}
    for h in heard:
        first.setdefault(h.speaker, h.start)
    return {label: next(u.speaker for u in labelled if u.start <= start <= u.end) for label, start in first.items()}


def answers(filename, patient):
    patient_id = repository.create_patient(patient)
    rag.add_pages(patient_id, rag.read_report(SAMPLES / filename), filename, models.embedder)
    out = {}
    for question in QUESTIONS:
        a = ask(rag.answer_question, patient_id, question, models.embedder, known_names=[patient], analyzer=models.analyzer)
        out[question] = {"answer": a.text, "sources": [{k: s[k] for k in ("page", "scanned", "text")} for s in a.sources],
                         "sent": a.sent, "masked": a.masked}
    return out


def main():
    config.DEMO_MODE = False  # only new results
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        database.workspace = lambda: folder
        database.init_db()
        start = len(llm.read_trace(10**6))
        only = sys.argv[1:]
        old = json.loads(saved.FILE.read_text(encoding="utf-8")) if only else {"models": []}
        result = {"visits": {patient: old["visits"][patient] if only and patient not in only else visit(transcript, patient)
                             for transcript, patient in VISITS.items()},
                  "drafts": {name: old["drafts"][name] if only and name not in only else draft(*ready) for name, ready in DRAFTS.items()},
                  "reports": {filename: old["reports"][filename] if only and filename not in only else answers(filename, patient)
                              for filename, patient in REPORTS.items()}}
    used = llm.read_trace(10**6)
    calls = used[:len(used) - start]
    about = {"about": "Real results of the AI for the demo visits and sample reports, made by eval/demo_saved.py. The demo shows them when the AI is busy.",
             "made_on": date.today().isoformat(), "models": sorted({c["model"] for c in calls if c["ok"]} | set(old["models"]))}
    saved.FILE.write_text(json.dumps(about | result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {saved.FILE.name} with {len(calls)} calls of {', '.join(about['models'])}.")


if __name__ == "__main__":
    main()
