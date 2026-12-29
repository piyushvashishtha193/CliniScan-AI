# Setup

The short version is in the [README](../README.md#how-to-run). This page has the rest: local mode, the REST API, Docker and tests.

## Settings

Everything goes in `.env` (copy it from `.env.example`).

- `GEMINI_API_KEY` for the cloud mode. In **local mode** nothing leaves your computer once the models are downloaded: it needs [Ollama](https://ollama.com) with
  `ollama pull qwen2.5:3b`.
- `HUGGINGFACE_TOKEN` for the speaker labels. Also accept the model's terms at
  [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1).
- `DOCTOR_NAME`, `DOCTOR_DEGREE`, `DOCTOR_REG_NO` and `CLINIC_NAME` are printed on prescriptions.
- `API_KEY` before exposing the API: every request then needs an `X-API-Key` header.

A CUDA GPU is optional; without one everything runs on the CPU. On a GTX 1650, 1 minute of audio takes about 30 seconds (23 with `WHISPER_MODEL_SIZE=small`).

## Commands

| What | Command |
|---|---|
| Web app | `streamlit run ui/streamlit_app.py` |
| REST API (docs at `/docs`) | `uvicorn app.api.main:app` |
| Tests | `pytest -q` |
| Evaluation | `python -m eval.run_eval primock --limit 10` (see [EVALUATION.md](EVALUATION.md)) |
| Docker | `docker build -t cliniscan .` then `docker run -p 8501:8501 -p 8000:8000 --env-file .env cliniscan` |

A mock lab report for trying the Q&A, and poor scans in English and Hindi for the OCR, are in [`samples/`](../samples/). With `samples/demo_consultation.wav` present
(make it with `python -m eval.demo_clip`), New consultation → Upload a file offers a **Use the demo recording** button.

A light version for a small free server runs with `LIGHT_MODE=true` and `ui/requirements.txt`: the sample visits start from a transcript made earlier, Gemini listens to
visits recorded there, and everything after that runs live in about 600 MB of memory. Steps: [DEPLOY.md](DEPLOY.md).

## API in short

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
