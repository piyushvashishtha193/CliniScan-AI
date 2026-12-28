# CliniScan AI

A multilingual AI clinical scribe for Indian outpatient consultations.

**Live demo: https://cliniscanai.streamlit.app/** (a light version with made-up patients; it may take a minute to wake up)

Doctors in Indian OPDs see dozens of patients a day, and most consultations switch between Hindi and English mid-sentence. CliniScan takes a recorded consultation in English, Hindi or Hinglish and produces:

- a transcript labelled **Doctor / Patient**
- a draft **SOAP note** the doctor checks, edits and approves
- a printable **prescription** in the usual Indian OPD format
- simple **instructions for the patient** in Hinglish or English
- answers to questions about the patient's **lab reports** (PDF, scan or phone photo) on their own page, with the source page and exactly what the AI was sent
- for every line of the note, **where it was said**: who, when and the exact words

Names, phone numbers, IDs and addresses are masked before any text reaches a cloud LLM. There is also a fully local mode: once the models are downloaded, the app contacts nothing but your own computer.
Prescribed medicines are checked against the patient's known allergies (e.g. a penicillin allergy and Augmentin), and the doctor has to confirm before approving a note with a clash.
Recording starts only after the patient's consent is ticked. If the patient in the recording, or the name on a lab report, isn't the patient whose record is open, the app warns. If the AI mixes up who is who, one button swaps Doctor and Patient and writes the note again.

> Portfolio project, not a medical device. All output is a draft for clinician review. Only mock and public data is used.

| Review a visit | Prescription |
|---|---|
| ![Review screen: transcript next to the editable note](docs/images/review.png) | ![Prescription tab](docs/images/prescription.png) |
| **Home** | **Patient record** |
| ![Home dashboard](docs/images/home.png) | ![Patient record with all visits and a list of the lab reports](docs/images/patient.png) |
| **Lab reports** | |
| ![Lab reports page: a question about a scanned Hindi report, the answer and its source](docs/images/reports.png) | |

<sub>Screenshots use made-up patients.</sub>

## How it works

```
Audio ─► Faster-Whisper (small, GPU) ─► pyannote diarization ─► word→speaker alignment
      ─► PHI redaction ─► LLM: who is the doctor? ─► LLM: SOAP note (Pydantic-validated)
      ─► real names restored locally ─► doctor reviews/edits ─► SQLite + PDF

Lab report ─► pdfplumber, or OCR + doctor's check for scans and photos ─► line chunks ─► bge-small ─► FAISS (one index per patient)
Question ─► that patient's index only ─► LLM answer citing the report pages
```

| Step | Choice | Why |
|---|---|---|
| Speech-to-text | Faster-Whisper `small`, int8, word timestamps, Roman-Hinglish medical prompt | Fits a 4 GB GPU. The prompt fixed drug names that came out garbled in Devanagari |
| Speakers | pyannote `community-1`, words assigned by time overlap | Whisper often puts a question and its answer in one segment; word level splits them |
| Roles | LLM reads the dialogue and picks the doctor; fallback: who asks the most questions | Speaking order isn't reliable |
| Script | Devanagari output converted to Roman Hinglish right after Whisper (rule-based, with Hindi schwa deletion) | One script for the masking rules, the note and the doctor |
| Privacy | Presidio + Indian identifier patterns (mobile, Aadhaar, PAN, ABHA, UHID, lab IDs) + Hinglish and Devanagari name phrases | Generic tools miss "mera naam Ramesh hai", "मेरा नाम ..." and Indian IDs |
| Safety | Allergy check of prescribed drugs by drug group and common Indian brands; instructions only from an approved note; DRAFT watermark | The places a scribe can actually hurt a patient |
| Note | Gemini (cloud) or Ollama `qwen2.5:3b` (local), JSON validated against a schema, one retry | A note you can store, query and check |
| Scanned reports | RapidOCR on the CPU, boxes put back into table rows by position, shown next to the picture before saving | Many Indian lab reports are scans or photos. A value has to stay next to its test, and a misread digit has to be caught |
| Report Q&A | Per-patient FAISS index | A question about one patient can't retrieve another patient's report |

## Results

Measured on 28 December 2026 with Whisper `small` on a GTX 1650 and `gemini-3.1-flash-lite` (a few answers came from its backup model). Everything comes from [`eval/`](eval/); each metric is explained in [docs/EVALUATION.md](docs/EVALUATION.md).

**10 mock GP consultations in English** (first 10 of PriMock57, 98 minutes)

| | Result |
|---|---|
| Words wrong, missing or added (WER) | 23.0% (16–27%) |
| The same without "um" and "uh", and with "ok" = "okay" | 16.5% (13–20%) |
| Time given to the wrong speaker, missed or added (DER) | 19.7% (13–24%) |
| Speech time with the right Doctor/Patient label | 91.9% (88–97%) |
| Facts in the note that the conversation supports | 98.4% per note; 2 of 132 facts were wrong |
| Real doctor's key points that are in the note | 96.3% |
| Speed | 1 minute of audio takes 23 seconds |

Notes were written from the reference transcripts, so these scores don't include speech-to-text mistakes. The note prompt was improved on these 10 consultations; on 20 others, 418 of 427 facts were supported. Before that, something the patient already did could become the doctor's advice ("continue vaping"): in 3 of 16 notes, now in 0 of 16. Mistakes still happen, which is why a note stays a draft until the doctor approves it. The judge is also Gemini, and it has to quote its evidence. It was checked against 5 notes that another AI model, not a clinician, had read next to the conversations.

**30 questions on lab reports**: 25 of 25 answered correctly with the right source, 5 of 5 "not found" when the value wasn't there, and 26 of 26 rows read correctly from poor scans. These are made-up reports in one simple layout, so real ones will be harder.

**Where it was said**, on the notes of those 10 consultations: all 228 lines got a place in the conversation, and 50 random ones were read and were right. Of 60 lines mixed in from other patients' notes, 46 came back as "not found" and 8 as "the conversation says the opposite". The other 6 got a source, most of them because they are true for this patient too.

**Hinglish is not measured yet.** That needs recordings of real people, and the numbers above don't say how well it works.

## Run locally

Needs Python 3.12. A CUDA GPU is optional (it falls back to CPU).

```bash
python -m venv venv
venv\Scripts\activate          # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env         # add GEMINI_API_KEY and HUGGINGFACE_TOKEN
```

Speaker labels need a Hugging Face token and the model's terms accepted at
[pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1).
Local mode needs [Ollama](https://ollama.com) with `ollama pull qwen2.5:3b`.
Your name, degree and registration number for prescriptions go in `.env` (`DOCTOR_NAME`, `DOCTOR_DEGREE`, `DOCTOR_REG_NO`, `CLINIC_NAME`).

| What | Command |
|---|---|
| Web app | `streamlit run ui/streamlit_app.py` |
| REST API (docs at `/docs`) | `uvicorn app.api.main:app` |
| Tests | `pytest -q` |
| Evaluation | `python -m eval.run_eval primock --limit 10` (see [docs/EVALUATION.md](docs/EVALUATION.md)) |
| Docker | `docker build -t cliniscan .` then `docker run -p 8501:8501 -p 8000:8000 --env-file .env cliniscan` |

A mock lab report for trying the Q&A, and poor scans in English and Hindi for the OCR, are in [`samples/`](samples/). With `samples/demo_consultation.wav` present
(make it with `python -m eval.demo_clip`), New consultation → Upload audio offers a **Use the demo recording** button.

A light version for a small free server (Streamlit Community Cloud) runs with `LIGHT_MODE=true` and `ui/requirements.txt`: the demo visit starts
from a transcript made earlier, and everything after that runs live in about 600 MB of memory. Steps: [docs/DEPLOY.md](docs/DEPLOY.md).

Set `API_KEY` in `.env` before exposing the API: every request then needs an `X-API-Key` header.

### API in short

| Method | Path | |
|---|---|---|
| `POST` / `PATCH` / `DELETE` | `/patients`, `/patients/{id}` | add, edit, delete a patient |
| `POST` | `/consultations` | upload audio (with `consent=true`) → returns a job id (processed in the background) |
| `GET` | `/jobs/{id}` | job status and current stage |
| `GET` | `/consultations/{id}` | transcript, redacted transcript, SOAP note |
| `PUT` | `/consultations/{id}/note` | save the doctor's reviewed note |
| `POST` | `/consultations/{id}/swap-speakers` | exchange Doctor and Patient, write the draft again |
| `POST` | `/consultations/{id}/sources` | where each line of the note was said |
| `GET` | `/consultations/{id}/pdf`, `/consultations/{id}/prescription` | printable note, prescription |
| `POST` | `/consultations/{id}/patient-summary` | instructions for the patient (Hinglish/English) |
| `POST` | `/patients/{id}/reports` | upload a lab report (PDF, JPG, PNG, WebP) |
| `POST` | `/patients/{id}/ask` | question → answer + cited sources |
| `GET` | `/metrics/latency`, `/metrics/llm` | per-stage timings, LLM call trace |

## Project structure

```
app/
  core/        config, logging
  services/    transcription, diarization, alignment, roles, redaction, identity, llm, notes, sources, rag, pipeline
  db/          SQLite schema and queries
  api/         FastAPI app and background jobs
  schemas/     Pydantic models (SOAP note, API)
ui/            Streamlit app: home, new consultation, review, lab reports, patients
eval/          evaluation scripts
docker/        start script and a test that uses the finished image
tests/         unit tests and a check that every page opens (fake models, run in CI)
docs/          architecture, evaluation, deploy guide
samples/       demo recording and its transcript, made-up lab reports
```

The UI and the API both call `app/services/pipeline.py`, so they always run the same steps. Design decisions and trade-offs are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Limitations

- Whisper `small` still makes mistakes on fast Hinglish, and can occasionally change the meaning of a short reply.
- Masking is not perfect. On 85 made-up clinic sentences it hadn't seen before, it hid 84 names in normal text and 78 in lower-case text (what Hindi output turns into). Of 90 unseen cities and addresses in Hindi, it hid 68 completely. Unusual names and places can slip through; the selected patient's own name is always hidden. Check it with `python -m eval.masking_eval`.
- The local mode is private, but its 3B model is not good enough for real notes: about 1 in 4 facts was wrong (31 of 131, against 3 of 156 with Gemini in the same test), including doses nobody had said. In one test it prescribed penicillin to a patient who had just said she was allergic to it. The app marks these notes with a warning, and looks for drug allergies in the conversation by rules, without an LLM.
- "Where it was said" needs the cloud model. The small local model pointed to the wrong sentence for 12 of 20 lines, so it is switched off in local mode.
- The name check only works if the patient says their name. In 57 mock consultations it caught 41 names, all correctly; in some of the others the name was never said. Names that sound almost the same can slip through.
- Background jobs run in a single worker thread inside the API process. In the Streamlit app, processing runs in the page, so leaving the page mid-way stops it.
- The allergy check covers common drug groups and brands only; it is a safety net, not an interaction database.
- No user accounts: one clinic, one doctor. In demo mode every visitor gets a separate copy with made-up patients, gone when they refresh.
- OCR reads printed English and Hindi. It does not read handwriting or other scripts (the app says so when it sees one), and it can misread a letter or a reference range on a poor scan, so the doctor compares every scan with its text before it is saved. Hindi was tested on made-up reports only.

## Author

Piyush Vashishtha · B.Tech Bioinformatics, Amity University Rajasthan (2027)
[GitHub](https://github.com/piyushvashishtha193) · [LinkedIn](https://linkedin.com/in/piyushvashishtha)
