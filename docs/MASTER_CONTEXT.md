# CliniScan AI: Master Context

> Single source of truth for this project. Every work session starts here.
> Owner: Piyush Vashishtha · Repo: github.com/piyushvashishtha193/CliniScan-AI
> Last updated: 25 Nov 2026

---

## 1. What this is

**CliniScan AI is a multilingual AI clinical scribe for Indian outpatient consultations.**

It turns a recorded doctor–patient conversation (English, Hindi or Hinglish) into:
- a speaker-labelled transcript (Doctor / Patient)
- a structured SOAP note, stored per patient
- answers to questions about that patient's uploaded lab reports, with citations

Patient identifiers are redacted before any text leaves the machine. Every stage is measured against public benchmarks.

### Problem
Doctors in Indian OPDs see dozens of patients a day and spend a large share of that time writing notes. Most consultations are code-mixed (Hindi + English), and most scribe tools are built for English only.

### Users
- **Primary:** an outpatient doctor who records a consultation and reviews the generated note.
- **Secondary:** the same doctor checking a returning patient's history and reports.

### Positioning
This is a portfolio project for **AI Engineer / Applied AI** roles. It's not a medical device. All output is a draft for clinician review.

---

## 2. Scope

### In scope

| # | Module | Output |
|---|---|---|
| 1 | Transcription | Faster-Whisper on GPU, with English, Hindi and Hinglish support |
| 2 | Diarization | PyAnnote segments aligned to Whisper word timestamps → Doctor/Patient labels |
| 3 | PHI redaction | Names, phone numbers, IDs and addresses masked before any LLM call |
| 4 | SOAP note | LLM → JSON validated against a Pydantic schema |
| 5 | Storage | SQLite: patients, consultations, notes, reports |
| 6 | Report Q&A (RAG) | Lab report PDFs → per-patient FAISS index → cited answers |
| 7 | Evaluation | WER, DER and note faithfulness on public datasets |
| 8 | Serving | FastAPI + Docker + public demo |

### Out of scope

Disease prediction, XGBoost, LIME, LangChain, MCP, mental-health forms, patient timeline charts, and real patient data. These were cut on purpose because they don't serve the core story. Tabular ML lives in a separate portfolio project.

---

## 3. Pipeline

```
Audio (upload / record)
  → Faster-Whisper        (text + word timestamps)
  → PyAnnote              (who spoke when)
  → Alignment             (assign each word to a speaker)
  → Role labelling        (SPEAKER_00 / 01 → Doctor / Patient)
  → PHI redaction         (mask identifiers)
  → LLM                   (SOAP note as validated JSON)
  → SQLite                (store against patient)

Lab report PDF
  → pdfplumber (OCR fallback for scans)
  → chunk + embed → FAISS (per patient)
  → question → retrieve → LLM answer with citations
```

---

## 4. Tech decisions

| Area | Choice | Why |
|---|---|---|
| STT | Faster-Whisper `small`, int8 on GPU, `language="hi"` + a Roman-Hinglish medical vocabulary prompt | CTranslate2 is much faster than vanilla Whisper. `small` fits in 4 GB VRAM. The prompt gives Roman Hinglish with correct English drug/symptom names; `medium` stayed in Devanagari at ~4x the time (see `docs/EVALUATION.md`) |
| Diarization | `pyannote/speaker-diarization-community-1` | Open, state-of-the-art, runs locally |
| Alignment | Word-timestamp overlap with pyannote's *exclusive* diarization (no overlapping turns); nearest turn if a word falls in a gap | Simple and explainable; errors are measurable through DER |
| Role labelling | LLM classifies speakers from content (JSON mode, validated); fallback: speaker asking the most questions = Doctor | Speaking order isn't a reliable signal. Third speaker → Attendant |
| PHI redaction | Presidio (spaCy `en_core_web_sm`) + regex for Indian identifiers (mobile, Aadhaar, PAN, ABHA, UHID/MRN, PIN code) + Hinglish name phrases ("mera naam X hai"). Numbered tags, same value → same tag, names found once are masked everywhere, the selected patient's name is always masked. Tags are swapped back locally after the LLM call | spaCy's English NER is poor on Hinglish, so spans are trimmed at Hindi function words. Dates are not masked, because durations ("3 din se") are clinical information |
| LLM | Gemini Flash (default) · Ollama `qwen2.5:3b` (local privacy mode), chosen per consultation in the sidebar | Gemini: quality and free tier, and it only ever gets redacted text. Ollama: nothing leaves the machine; a 3B model fits 4 GB VRAM but writes weaker notes |
| Structured output | Pydantic `SOAPNote` + JSON mode; the schema is in the prompt (Gemini's `response_schema` rejects defaults) and enforced by Ollama's `format`; one retry with the validation error | The note can be stored, queried and checked |
| Storage | SQLite | Zero setup, single file, enough for one clinic |
| Embeddings | `BAAI/bge-small-en-v1.5` on CPU, plus a small exact-word bonus in ranking | Laptop-friendly. The word bonus helps with test names like HbA1c and TSH |
| Vector store | FAISS, one index file per patient; chunks are whole lines (one lab test per line) | Fast, local, no server. Per-patient indexes make cross-patient retrieval impossible |
| API | FastAPI; consultation audio is processed as a background job (one worker thread, job state in SQLite), client polls `/jobs/{id}` | Long audio can't hold an HTTP request open; one worker because jobs share one GPU. Celery/RQ would be the next step |
| UI | Streamlit (calls the services layer) | Already built and polished |
| Packaging | Docker (CPU torch, API on 8000, UI on 8501/`$PORT`) + GitHub Actions CI (ruff + pytest with fake models) | Reproducible setup and deployment. CI stays fast because tests never download models |
| Deploy | Hugging Face Spaces (Docker, CPU, demo mode) | Streamlit Cloud can't run PyAnnote + Whisper |
| Observability | Per-stage latency log + LLM call trace (stage, provider, model, seconds, sizes, errors) in `data/logs/`, shown on the System page and `/metrics/*` | Finds the slow or failing step without guessing |

### Hardware constraint
The dev machine has a **GTX 1650 with 4 GB of VRAM**. Every model choice has to fit in it. Local LLMs are limited to small quantised models. The deployed demo runs on CPU with short sample clips.

---

## 5. Evaluation

| Stage | Metric | Data | Tool |
|---|---|---|---|
| Transcription | WER | PriMock57 (mock consultation audio + transcripts) | `jiwer` |
| Diarization | DER | PriMock57 | `pyannote.metrics` |
| SOAP note | Faithfulness (% of note facts supported by transcript), hallucinated-fact count, ROUGE vs. reference | PriMock57 notes, ACI-Bench | LLM-as-judge + manual spot-check |
| Hinglish | WER, before/after improvements | Small self-recorded mock consultations (scripted, consented, no real patients) | `jiwer` |
| RAG | Faithfulness, context precision | ~30 hand-written Q&A pairs over sample reports | RAGAS |

Results go in `docs/EVALUATION.md` and the README.
**Only report numbers that were actually measured.**

---

## 6. Privacy and safety

- No real patient data, ever. Only mock and public datasets.
- PHI is redacted before any cloud LLM call. Local mode makes no network calls.
- Every note carries the line "AI-generated draft for clinician review".
- The prompt forbids inventing diagnoses, medications or findings, and the faithfulness metric checks this.
- Secrets live only in `.env`.

---

## 7. Architecture

```
cliniscan-ai/
├── app/
│   ├── core/          config, logging (per-stage latency log)
│   ├── services/      transcription, diarization, alignment, roles, redaction, llm, notes, rag,
│   │                  pipeline (runs the steps in order; UI and API both call it)
│   ├── db/            SQLite schema + repository (all SQL lives here)
│   ├── api/           FastAPI app, background jobs, shared model registry
│   └── schemas/       Pydantic models: SOAP note, API requests/responses
├── ui/                Streamlit entry (`streamlit_app.py`), `shared.py`, `views/` (consultation, patients, system), `styles.css`
├── eval/              PriMock57 + Hinglish evaluation, LLM judge, demo clip maker; results in eval/results/
├── samples/           mock lab report PDF (+ demo clip)
├── data/              database, indexes, logs, datasets; git-ignored
├── tests/             pytest, fake models only
├── docs/              master context, progress, evaluation, deploy
├── docker/start.sh    starts API + UI in the container
├── Dockerfile
├── .github/workflows/ci.yml
├── pyproject.toml     project metadata, pytest + ruff config
├── requirements.txt   full install
└── requirements-ci.txt  light install for CI
```

`llm.py` is the only file that talks to an LLM provider. `notes.py` owns the note prompt, `roles.py` the role prompt, `rag.py` the report prompt.
Run the UI from the repo root: `streamlit run ui/streamlit_app.py`. Run the API: `uvicorn app.api.main:app`.

Rule: the UI and the API both call `services/`. Neither contains model logic.

---

## 8. Current status (25 Nov 2026)

| Milestone | Code | Verified on Piyush's laptop |
|---|---|---|
| M1 Transcription | ✅ | ✅ |
| M2 Diarization + roles | ✅ | ⏳ needs a two-person recording |
| M3 PHI redaction + SOAP JSON + Ollama mode | ✅ | ⏳ |
| M4 SQLite + patient history | ✅ | ⏳ |
| M5 Evaluation | ✅ scripts | ⏳ run on PriMock57 + Hinglish clips |
| M6 Report RAG | ✅ | ⏳ |
| M7 FastAPI + jobs + Docker + CI | ✅ (Docker build not run yet) | ⏳ |
| M8 Deploy + README + demo video | 🟡 deploy guide + README draft | ⏳ |

All code is covered by unit tests with fake models (55 tests). None of M2–M7 has run end to end on real models yet.

### Known issues / risks
- Hinglish: `small` + prompt can still change meaning on short replies ("Haan paracetamol li thi" became a question). M5 measures it.
- spaCy's English NER on Hinglish: trimmed and filtered, but unusual names can still slip through. The regex layer and the patient-name list are the safety net. A recall test on scripted clips belongs in M5.
- LLM judge (Gemini) also writes the notes: possible self-preference bias. Spot-check 5 notes by hand and say so in the README.
- Background jobs run in a thread inside the API process: a job running during a restart stays "running".
- pyannote runs on CPU by default (`DIARIZATION_DEVICE`), to leave the 4 GB GPU to Whisper.
- Scanned PDFs need `pip install easyocr` (not in requirements: large).

## 9. Build plan

| # | Milestone | Done when |
|---|---|---|
| M1 | Cleanup + transcription service | Requirements fixed; `transcription.py` extracted; Whisper `small` |
| M2 | Diarization + alignment + roles | UI shows a Doctor/Patient transcript |
| M3 | PHI redaction + SOAP JSON | Validated SOAP note shown in the UI; no PHI in the LLM input |
| M4 | SQLite + history | Consultations saved and viewable per patient |
| M5 | Evaluation | WER, DER and faithfulness numbers in `docs/EVALUATION.md` |
| M6 | Report RAG | Upload a PDF, ask a question, get a cited answer; RAGAS scores |
| M7 | FastAPI + Docker + tests | `docker run` serves the API and UI |
| M8 | Deploy + README + demo video | Live link; README leads with problem, results and demo (steps in `docs/DEPLOY.md`) |

**MVP = M1–M5.** That's the point to start applying.

---

## 10. Working mode

- Claude writes the code and explains each module: what it does, why it was chosen, and what the alternatives were.
- Piyush runs it on his laptop, tests it, reads the explanation, and commits.
- One meaningful commit per working piece.
- This file is updated at the end of every milestone (section 8 status + issues).
- No new features outside section 2 without updating this file first.

---

## 11. Interview prep: questions this project must answer

1. Why Faster-Whisper over the Whisper API, and why `small`?
2. How are words matched to speakers? What happens when people talk over each other?
3. How do you tell which speaker is the doctor?
4. Why redact PHI, and how do you know redaction works?
5. Gemini vs. a local LLM: what's the trade-off?
6. How do you stop the LLM from inventing a medication?
7. What are your WER, DER and faithfulness numbers, and what improved them?
8. Why SQLite, and when would you switch to Postgres?
9. How does the RAG part avoid answering from the wrong patient's reports?
10. What was the hardest bug?

---

## 12. Portfolio context

Project 1 of 5 (in build order): **CliniScan AI** → StudyTube AI (agentic RAG over Hinglish lectures) → UPI fraud detection + MLOps → AQI forecasting for Indian cities → LoRA fine-tune vs. base model.
Shared theme with StudyTube: **AI for Indian multilingual speech.**
