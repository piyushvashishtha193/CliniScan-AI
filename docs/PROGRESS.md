# CliniScan AI: Progress Log

Short, dated record of what got done. The plan lives in [MASTER_CONTEXT.md](MASTER_CONTEXT.md).

---

### Nov 2026
- 25 Nov, M3: `redaction.py` (Presidio + Indian ID/phone regex + Hinglish name phrases, consistent tags, restore after LLM), `schemas/soap.py`, `notes.py` returns a validated SOAP note with one retry, every LLM call (roles, note, report Q&A) gets redacted text only. `llm.py` gained an Ollama provider (privacy mode) and a call trace
- 25 Nov, M4: SQLite (`app/db/`): patients, consultations (real + redacted transcript, SOAP JSON), reports, jobs. Sidebar patient picker, save button, history page
- 25 Nov, M6: `rag.py`: pdfplumber (+ optional EasyOCR) → line chunks → bge-small → one FAISS index per patient → cited answers. Reports tab with sources
- 25 Nov, M7: FastAPI (`app/api/`) with background jobs for consultation audio, `/metrics/*`; Dockerfile (CPU) and GitHub Actions CI (ruff + pytest on light requirements)
- 25 Nov, M5: `eval/`: PriMock57 loader (mixes doctor + patient audio), WER, DER, role accuracy, LLM-judged note faithfulness and key-point recall; Hinglish WER/CER with vs without the prompt; results written into `EVALUATION.md`
- UI split into pages: New consultation, Patients & reports, System (latency + LLM trace)
- Dependency fixes: `pytorch-metric-learning==2.9.0` + `numpy<2.5` (Presidio vs pyannote), `pdfplumber==0.11.9` (Pillow conflict with Streamlit)
- M2: `diarization.py` (pyannote community-1, fed a decoded waveform to avoid torchcodec/FFmpeg on Windows), `alignment.py` (each word → speaker by time overlap, then merged into utterances), `roles.py` (LLM picks Doctor/Patient/Attendant as JSON, question-count fallback), `pipeline.py` (one entry point for UI and API). UI shows role-coloured transcript; the note prompt now gets "Doctor: / Patient:" lines
- Pinned `av==18.0.0`: faster-whisper 1.2.1 can't decode audio with PyAV 19, which a fresh install would pick up
- M1: Whisper logic moved out of `app.py` into `app/services/transcription.py`; model `base` → `small`, word timestamps on (needed for diarization), VAD filter, language selector in the UI
- M1: per-stage latency logging, config moved to `app/core/`, `requirements.txt` rewritten as UTF-8, Gemini client made lazy, transcription tests with a fake model
- Hinglish test on one clip: a Roman-Hinglish medical vocabulary prompt fixed drug/symptom names and switched output to Roman script; `medium` was 4x slower and stayed Devanagari. Default set to `small` + prompt + Hindi (details in `EVALUATION.md`)
- Structure aligned with section 7: UI moved to `ui/streamlit_app.py` (CSS split into `ui/styles.css`), `gemini.py` split into `llm.py` (provider) and `notes.py` (prompt), `pyproject.toml` for pytest config, README updated to the current scope
- Final scope locked in `MASTER_CONTEXT.md`: multilingual clinical scribe with diarization, PHI redaction, SOAP JSON, report RAG, evaluation, FastAPI, Docker, CI and tracing
- Cut out of scope: disease prediction, XGBoost/LIME, mental-health forms, patient timeline
- Old `ROADMAP.md` removed

### Jul 2026
- Gemini service (`app/services/gemini.py`) wired into the app: transcript → structured clinical summary
- Diarization service started: PyAnnote Community-1 pipeline loader
- Secure config via `.env` + `python-dotenv` (`app/utils/config.py`)
- Faster-Whisper on GPU (CUDA, int8_float16) with timestamped transcript
- Fixed the Windows CUDA DLL path issue for cuBLAS/cuDNN
- Audio upload + live recording in Streamlit, using temp-file handling

### Jun 2026
- Repo, Git/GitHub workflow, virtual environment, README, licence
- First Streamlit app with a custom theme and clinical UI
