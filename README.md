# CliniScan AI

A multilingual AI clinical scribe for Indian outpatient consultations.

It takes a recorded doctor–patient conversation in English, Hindi or Hinglish and turns it into a speaker-labelled transcript and a structured clinical note. Patient identifiers are redacted before any text is sent to an LLM.

> Work in progress. Portfolio project, not a medical device. All output is a draft for clinician review. Only mock and public data is used.

## Status

| Stage | Status |
|---|---|
| Transcription (Faster-Whisper `small`, word timestamps, Hindi/English) | Done |
| Speaker diarization + Doctor/Patient labels | Next |
| PHI redaction, SOAP note as validated JSON | Planned |
| Per-patient storage (SQLite) and lab report Q&A (RAG) | Planned |
| Evaluation (WER, DER, note faithfulness) | Planned |
| FastAPI, Docker, public demo | Planned |

The full plan is in [docs/MASTER_CONTEXT.md](docs/MASTER_CONTEXT.md).

## Run locally

Needs Python 3.12. A CUDA GPU is optional (it falls back to CPU).

```bash
python -m venv venv
venv\Scripts\activate          # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env         # then add your GEMINI_API_KEY and HUGGINGFACE_TOKEN
streamlit run ui/streamlit_app.py
```

Tests: `pytest -q`

## Project structure

```
app/
  core/        config and logging (incl. per-stage latency)
  services/    transcription, diarization, llm, notes
ui/            Streamlit app and its CSS
tests/
docs/          master context and progress log
```

The UI only calls `app/services`. Model and LLM code never lives in the UI.

## Author

Piyush Vashishtha · B.Tech Bioinformatics, Amity University Rajasthan (2027)
[GitHub](https://github.com/piyushvashishtha193) · [LinkedIn](https://linkedin.com/in/piyushvashishtha)
