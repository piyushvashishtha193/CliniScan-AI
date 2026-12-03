# Architecture

## Flow

```
audio ──► transcription ──► diarization ──► alignment ──► redaction ──► roles ──► SOAP note ──► doctor review ──► SQLite
          Faster-Whisper     pyannote        word→speaker   Presidio +    LLM      LLM (JSON,       edit + save,      + PDF
          small, int8                         by overlap     Indian regex           validated)       marked reviewed

lab report PDF ──► pdfplumber ──► line chunks ──► bge-small ──► FAISS index (one per patient)
question ──► that patient's index ──► top chunks (redacted) ──► LLM answer with cited pages
```

In the UI a finished recording is saved straight away as a **draft**; the doctor opens it from Home or *To review*, edits the note next to the transcript, and approves it. The prescription and the patient instructions are made from the approved note.

`app/services/pipeline.py` runs the consultation steps. The Streamlit UI and the FastAPI routes both call it, so they can't drift apart.

## Modules

| Path | Responsibility |
|---|---|
| `app/core/` | Settings from `.env`, logging, per-stage latency log |
| `app/services/transcription.py` | Whisper model loading (GPU with CPU fallback) and transcription with word timestamps |
| `app/services/diarization.py` | pyannote speaker turns |
| `app/services/alignment.py` | Words to speakers, merged into utterances |
| `app/services/roles.py` | Which speaker is the doctor |
| `app/services/redaction.py` | Masking identifiers, restoring them after the LLM call |
| `app/services/llm.py` | Gemini / Ollama calls, retries, call trace |
| `app/services/notes.py` | SOAP prompt and validation |
| `app/services/rag.py` | Report ingestion, retrieval, cited answers |
| `app/services/export.py` | Printable note and prescription PDFs |
| `app/db/` | SQLite schema and queries |
| `app/api/` | REST API and the background job worker |
| `ui/` | Streamlit pages: home, new consultation, review, patients |
| `eval/` | Evaluation scripts |

## Decisions

| Area | Choice | Reason | Trade-off |
|---|---|---|---|
| Speech-to-text | Faster-Whisper `small`, int8 | Runs on a 4 GB GPU; much faster than reference Whisper | `medium` is more accurate on Hindi but ~4x slower and stayed in Devanagari |
| Hinglish | `language="hi"` + a short Roman-Hinglish prompt with English drug/symptom names | Without it, drug names came out as garbled Devanagari | Can still change the meaning of short replies |
| Speaker labels | Word-level overlap with pyannote's exclusive turns | Whisper often puts a question and its answer in one segment | Overlapping speech goes to one speaker |
| Doctor vs patient | LLM reads the dialogue; fallback: most questions asked | Who speaks first isn't reliable | One extra LLM call |
| Privacy | Masking before every cloud LLM call; tags restored locally | Patient identifiers never leave the machine | spaCy's English NER is weak on Hinglish, so regex and the selected patient's name back it up |
| Local mode | Ollama `qwen2.5:3b` | Fully offline option | Clearly weaker notes than Gemini |
| Note format | Pydantic schema, JSON output, one retry on validation error | A note that can be stored, edited and checked | Free-text nuance is lost |
| Human in the loop | Every note is saved as a draft; the doctor edits and approves it next to the transcript | Clinical responsibility stays with the doctor | One more step per visit |
| Patient instructions | Generated on request from the approved note, in Hinglish or English; every name found in the transcript is masked first | Patients take home something they understand | One more LLM call |
| Report Q&A | One FAISS index per patient, whole-line chunks, small exact-match boost | No cross-patient retrieval; values stay next to test names | Scanned PDFs need EasyOCR |
| Storage | SQLite | Single clinic, zero setup | Move to Postgres for several users or machines |
| Long audio | Background job, one worker thread, state in SQLite | An HTTP request can't wait minutes; one GPU | A restart loses the running job; Celery/RQ at scale |

## Privacy

- Only masked text is sent to Gemini (transcript for roles and notes, report excerpts for Q&A). "Details and privacy" in the UI shows exactly what was sent.
- Real names are put back into the note on the local machine.
- Audio files are deleted after processing.
- Durations and dates are not masked, because they are clinical information ("3 din se").
- Only mock and public data is used.
