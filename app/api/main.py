"""REST API. Run with `uvicorn app.api.main:app`; docs at /docs."""

import logging
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from app.api import jobs
from app.api.models import models
from app.core.config import API_KEY, LLM_PROVIDER
from app.core.logging import read_latencies, setup_logging
from app.db import repository
from app.db.database import init_db
from app.schemas.api import (
    AnswerOut,
    Consultation,
    Job,
    JobCreated,
    Patient,
    PatientIn,
    Question,
    ReportAdded,
    Source,
    SummaryRequest,
    SwapRequest,
)
from app.schemas.soap import SOAPNote
from app.services import export, identity, llm, notes, pipeline, rag, roles, safety, sources

AUDIO_TYPES = {".wav", ".mp3", ".m4a", ".mp4", ".aac", ".ogg", ".opus", ".webm"}  # WhatsApp on a computer saves audio as .mp4


@asynccontextmanager
async def lifespan(app):
    setup_logging()
    init_db()
    repository.fail_unfinished_jobs()  # jobs cut off by a restart would otherwise stay "running"
    yield


def require_key(x_api_key: str | None = Header(default=None)):
    """If API_KEY is set, every request (except /health) must send it in the X-API-Key header."""
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(401, "Missing or wrong X-API-Key header")


app = FastAPI(
    title="CliniScan AI",
    description="Multilingual clinical scribe: consultation audio → Doctor/Patient transcript → SOAP note, "
                "plus Q&A over a patient's lab reports. All output is a draft for clinician review.",
    version="0.2.0",
    lifespan=lifespan,
)
secured = [Depends(require_key)]
logger = logging.getLogger(__name__)


@app.exception_handler(llm.AIError)
def ai_failed(request, error):
    return JSONResponse({"detail": str(error)}, 503)


@app.get("/health")
def health():
    return {"status": "ok"}


# ---------- Patients ----------
@app.post("/patients", response_model=Patient, status_code=201, dependencies=secured)
def create_patient(body: PatientIn):
    patient_id = repository.create_patient(**body.model_dump())
    return repository.get_patient(patient_id)


@app.patch("/patients/{patient_id}", response_model=Patient, dependencies=secured)
def update_patient(patient_id: int, body: PatientIn):
    _patient_or_404(patient_id)
    repository.update_patient(patient_id, **body.model_dump())
    return repository.get_patient(patient_id)


@app.delete("/patients/{patient_id}", status_code=204, dependencies=secured)
def delete_patient(patient_id: int):
    """Deletes the patient with all their consultations and reports."""
    _patient_or_404(patient_id)
    repository.delete_patient(patient_id)
    return Response(status_code=204)


@app.get("/patients", response_model=list[Patient], dependencies=secured)
def list_patients(search: str = ""):
    return repository.list_patients(search)


@app.get("/patients/{patient_id}", response_model=Patient, dependencies=secured)
def get_patient(patient_id: int):
    return _patient_or_404(patient_id)


@app.get("/patients/{patient_id}/consultations", response_model=list[Consultation], dependencies=secured)
def list_consultations(patient_id: int):
    _patient_or_404(patient_id)
    return [_with_warnings(c) for c in repository.list_consultations(patient_id)]


# ---------- Consultations (background jobs) ----------
@app.post("/consultations", response_model=JobCreated, status_code=202, dependencies=secured)
async def create_consultation(
    audio: UploadFile = File(...),
    patient_id: int = Form(...),
    language: str = Form("hi", description='"hi", "en" or "auto"'),
    provider: str = Form(LLM_PROVIDER, description='"gemini" or "ollama"'),
    consent: bool = Form(False, description="true once the patient has agreed to be recorded"),
):
    patient = _patient_or_404(patient_id)
    suffix = Path(audio.filename or "").suffix.lower() or ".wav"
    if suffix not in AUDIO_TYPES:
        raise HTTPException(415, f"Unsupported audio type {suffix}")
    if language not in ("hi", "en", "auto"):
        raise HTTPException(422, 'language must be "hi", "en" or "auto"')
    if provider not in llm.PROVIDERS:
        raise HTTPException(422, f"provider must be one of {llm.PROVIDERS}")
    if not consent:
        raise HTTPException(422, "Ask the patient first, then send consent=true")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(await audio.read())
        path = f.name

    job_id = jobs.submit(path, patient, None if language == "auto" else language, provider, models, consent)
    return JobCreated(job_id=job_id, status_url=f"/jobs/{job_id}")


@app.get("/jobs/{job_id}", response_model=Job, dependencies=secured)
def get_job(job_id: str):
    job = repository.get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


@app.get("/consultations/{consultation_id}", response_model=Consultation, dependencies=secured)
def get_consultation(consultation_id: int):
    return _consultation_or_404(consultation_id)


@app.put("/consultations/{consultation_id}/note", response_model=Consultation, dependencies=secured)
def review_note(consultation_id: int, note: SOAPNote):
    """Store the doctor's checked/edited note and mark it reviewed."""
    _consultation_or_404(consultation_id)
    repository.approve_note(consultation_id, note)
    return _consultation_or_404(consultation_id)


@app.post("/consultations/{consultation_id}/swap-speakers", response_model=Consultation, dependencies=secured)
def swap_speakers(consultation_id: int, body: SwapRequest):
    """Exchange Doctor and Patient when the AI mixed them up. A draft note is written again from the corrected labels."""
    c = _consultation_or_404(consultation_id)
    if body.provider and body.provider not in llm.PROVIDERS:
        raise HTTPException(422, f"provider must be one of {llm.PROVIDERS}")
    provider, note = body.provider or LLM_PROVIDER, None
    if body.write_note_again and not c["reviewed"]:
        name = repository.get_patient(c["patient_id"])["name"]
        try:
            note = pipeline.note_from_saved(roles.swap(c["transcript"]), name, models.analyzer, provider)
        except llm.AIError as e:  # nothing has been changed yet
            raise HTTPException(503, f"Couldn't write the note again, so the labels weren't swapped. {e}") from e
    repository.swap_speakers(consultation_id, note, provider)
    return _consultation_or_404(consultation_id)


@app.post("/consultations/{consultation_id}/sources", response_model=Consultation, dependencies=secured)
def find_sources(consultation_id: int, provider: str = LLM_PROVIDER):
    """For each line of the note, the lines of the conversation that say it. Cloud model only: the small local one is too unreliable."""
    c = _consultation_or_404(consultation_id)
    if not c["soap"]:
        raise HTTPException(409, "This consultation has no note")
    if provider not in sources.PROVIDERS:
        raise HTTPException(422, f"provider must be one of {sources.PROVIDERS}")
    name = repository.get_patient(c["patient_id"])["name"]
    repository.set_sources(consultation_id, sources.find_sources(c["transcript"], c["soap"], name, models.analyzer, provider))
    return _consultation_or_404(consultation_id)


@app.get("/consultations/{consultation_id}/pdf", dependencies=secured)
def consultation_pdf(consultation_id: int):
    c = _consultation_or_404(consultation_id)
    if not c["soap"]:
        raise HTTPException(409, "This consultation has no note")
    pdf = export.note_pdf(c["soap"], repository.get_patient(c["patient_id"]), c["created_at"][:10], bool(c["reviewed"]))
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="note_{consultation_id}.pdf"'})


@app.get("/consultations/{consultation_id}/prescription", dependencies=secured)
def consultation_prescription(consultation_id: int):
    c = _consultation_or_404(consultation_id)
    if not c["soap"]:
        raise HTTPException(409, "This consultation has no note")
    pdf = export.prescription_pdf(c["soap"], repository.get_patient(c["patient_id"]), c["created_at"][:10],
                                  bool(c["reviewed"]))
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="prescription_{consultation_id}.pdf"'})


@app.post("/consultations/{consultation_id}/patient-summary", response_model=Consultation, dependencies=secured)
def patient_summary(consultation_id: int, body: SummaryRequest):
    """Plain-language instructions for the patient (Hinglish or English), saved with the visit."""
    c = _consultation_or_404(consultation_id)
    if not c["soap"]:
        raise HTTPException(409, "This consultation has no note")
    if not c["reviewed"]:
        raise HTTPException(409, "Approve the note first (PUT /consultations/{id}/note)")
    if body.provider and body.provider not in llm.PROVIDERS:
        raise HTTPException(422, f"provider must be one of {llm.PROVIDERS}")
    patient = repository.get_patient(c["patient_id"])
    names = pipeline.names_in(c["transcript"], patient["name"], models.analyzer)
    try:
        text = notes.generate_patient_summary(c["soap"], names, body.language, provider=body.provider,
                                              analyzer=models.analyzer)
    except notes.NothingToTell as e:
        raise HTTPException(409, str(e)) from e
    repository.set_patient_summary(consultation_id, text)
    return _consultation_or_404(consultation_id)


@app.delete("/consultations/{consultation_id}", status_code=204, dependencies=secured)
def delete_consultation(consultation_id: int):
    _consultation_or_404(consultation_id)
    repository.delete_consultation(consultation_id)
    return Response(status_code=204)


# ---------- Reports ----------
@app.post("/patients/{patient_id}/reports", response_model=ReportAdded, status_code=201, dependencies=secured)
async def add_report(patient_id: int, report: UploadFile = File(..., description="PDF, or a photo/scan (JPG, PNG, WebP)")):
    patient = _patient_or_404(patient_id)
    suffix = os.path.splitext(report.filename or "")[1].lower()
    if suffix != ".pdf" and suffix not in rag.IMAGE_TYPES:
        raise HTTPException(415, "Only PDF, JPG, PNG and WebP reports are supported")
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(await report.read())
        path = f.name
    try:
        # OCR takes seconds per page: run it in a worker thread so other requests aren't blocked.
        report_id, n, pages = await run_in_threadpool(rag.ingest_report, patient_id, path, report.filename, models.embedder)
    except rag.ReportError as e:
        raise HTTPException(422, str(e)) from e
    except (ValueError, OSError) as e:
        logger.exception("Reading a report failed.")
        raise HTTPException(422, "This report couldn't be read. Try again, or send a clear photo of it.") from e
    finally:
        os.remove(path)
    return ReportAdded(report_id=report_id, chunks=n, scanned_pages=sum(p.scanned for p in pages),
                       other_name=identity.report_of_someone_else("\n".join(p.text for p in pages), patient["name"]),
                       check=[row for p in pages for row in p.check], not_english=any(p.not_english for p in pages))


@app.delete("/patients/{patient_id}/reports/{report_id}", status_code=204, dependencies=secured)
def delete_report(patient_id: int, report_id: int):
    _patient_or_404(patient_id)
    if report_id not in {r["id"] for r in repository.list_reports(patient_id)}:
        raise HTTPException(404, "Report not found")
    rag.remove_report(patient_id, report_id)
    return Response(status_code=204)


@app.post("/patients/{patient_id}/ask", response_model=AnswerOut, dependencies=secured)
def ask(patient_id: int, body: Question):
    patient = _patient_or_404(patient_id)
    if body.provider and body.provider not in llm.PROVIDERS:
        raise HTTPException(422, f"provider must be one of {llm.PROVIDERS}")
    answer = rag.answer_question(patient_id, body.question, models.embedder, provider=body.provider,
                                 known_names=[patient["name"]], analyzer=models.analyzer)
    return AnswerOut(
        answer=answer.text,
        sources=[Source(filename=s["filename"], page=s["page"], text=s["text"]) for s in answer.sources],
    )


# ---------- Monitoring ----------
@app.get("/metrics/llm", dependencies=secured)
def llm_trace(limit: int = 50):
    return llm.read_trace(limit)


@app.get("/metrics/latency", dependencies=secured)
def latency():
    by_stage = {}
    for record in read_latencies():
        by_stage.setdefault(record["stage"], []).append(record["seconds"])
    return {
        stage: {"runs": len(v), "mean_seconds": round(sum(v) / len(v), 3), "last_seconds": v[-1]}
        for stage, v in by_stage.items()
    }


def _patient_or_404(patient_id):
    patient = repository.get_patient(patient_id)
    if not patient:
        raise HTTPException(404, "Patient not found")
    return patient


def _consultation_or_404(consultation_id):
    consultation = repository.get_consultation(consultation_id)
    if not consultation:
        raise HTTPException(404, "Consultation not found")
    return _with_warnings(consultation)


def _with_warnings(consultation):
    patient = repository.get_patient(consultation["patient_id"])
    note = consultation["soap"]
    consultation["allergy_warnings"] = safety.note_conflicts(note, patient) if note else []
    consultation["unknown_allergies"] = safety.unknown_allergies(safety.allergy_list(patient.get("allergies") or "", note["subjective"]["allergies"])) if note else []
    said = identity.said_by_someone_else(consultation["transcript"], patient["name"])
    consultation["other_name"] = said[0] if said else None
    return consultation
