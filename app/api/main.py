"""REST API. Run with `uvicorn app.api.main:app`; docs at /docs."""

import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile

from app.api import jobs
from app.api.models import models
from app.core.config import LLM_PROVIDER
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
)
from app.schemas.soap import SOAPNote
from app.services import export, llm, notes, pipeline, rag

AUDIO_TYPES = {".wav", ".mp3", ".m4a", ".ogg", ".webm"}


@asynccontextmanager
async def lifespan(app):
    setup_logging()
    init_db()
    yield


app = FastAPI(
    title="CliniScan AI",
    description="Multilingual clinical scribe: consultation audio → Doctor/Patient transcript → SOAP note, "
                "plus Q&A over a patient's lab reports. All output is a draft for clinician review.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok"}


# ---------- Patients ----------
@app.post("/patients", response_model=Patient, status_code=201)
def create_patient(body: PatientIn):
    patient_id = repository.create_patient(**body.model_dump())
    return repository.get_patient(patient_id)


@app.patch("/patients/{patient_id}", response_model=Patient)
def update_patient(patient_id: int, body: PatientIn):
    _patient_or_404(patient_id)
    repository.update_patient(patient_id, **body.model_dump())
    return repository.get_patient(patient_id)


@app.delete("/patients/{patient_id}", status_code=204)
def delete_patient(patient_id: int):
    """Deletes the patient with all their consultations and reports."""
    _patient_or_404(patient_id)
    repository.delete_patient(patient_id)
    return Response(status_code=204)


@app.get("/patients", response_model=list[Patient])
def list_patients(search: str = ""):
    return repository.list_patients(search)


@app.get("/patients/{patient_id}", response_model=Patient)
def get_patient(patient_id: int):
    return _patient_or_404(patient_id)


@app.get("/patients/{patient_id}/consultations", response_model=list[Consultation])
def list_consultations(patient_id: int):
    _patient_or_404(patient_id)
    return repository.list_consultations(patient_id)


# ---------- Consultations (background jobs) ----------
@app.post("/consultations", response_model=JobCreated, status_code=202)
async def create_consultation(
    audio: UploadFile = File(...),
    patient_id: int = Form(...),
    language: str = Form("hi", description='"hi", "en" or "auto"'),
    provider: str = Form(LLM_PROVIDER, description='"gemini" or "ollama"'),
):
    patient = _patient_or_404(patient_id)
    suffix = Path(audio.filename or "").suffix.lower() or ".wav"
    if suffix not in AUDIO_TYPES:
        raise HTTPException(415, f"Unsupported audio type {suffix}")
    if language not in ("hi", "en", "auto"):
        raise HTTPException(422, 'language must be "hi", "en" or "auto"')
    if provider not in llm.PROVIDERS:
        raise HTTPException(422, f"provider must be one of {llm.PROVIDERS}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(await audio.read())
        path = f.name

    job_id = jobs.submit(path, patient, None if language == "auto" else language, provider, models)
    return JobCreated(job_id=job_id, status_url=f"/jobs/{job_id}")


@app.get("/jobs/{job_id}", response_model=Job)
def get_job(job_id: str):
    job = repository.get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


@app.get("/consultations/{consultation_id}", response_model=Consultation)
def get_consultation(consultation_id: int):
    return _consultation_or_404(consultation_id)


@app.put("/consultations/{consultation_id}/note", response_model=Consultation)
def review_note(consultation_id: int, note: SOAPNote):
    """Store the doctor's checked/edited note and mark it reviewed."""
    _consultation_or_404(consultation_id)
    repository.update_note(consultation_id, note)
    return repository.get_consultation(consultation_id)


@app.get("/consultations/{consultation_id}/pdf")
def consultation_pdf(consultation_id: int):
    c = _consultation_or_404(consultation_id)
    if not c["soap"]:
        raise HTTPException(409, "This consultation has no note")
    pdf = export.note_pdf(c["soap"], repository.get_patient(c["patient_id"]), c["created_at"][:10], bool(c["reviewed"]))
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="note_{consultation_id}.pdf"'})


@app.get("/consultations/{consultation_id}/prescription")
def consultation_prescription(consultation_id: int):
    c = _consultation_or_404(consultation_id)
    if not c["soap"]:
        raise HTTPException(409, "This consultation has no note")
    pdf = export.prescription_pdf(c["soap"], repository.get_patient(c["patient_id"]), c["created_at"][:10],
                                  bool(c["reviewed"]))
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="prescription_{consultation_id}.pdf"'})


@app.post("/consultations/{consultation_id}/patient-summary", response_model=Consultation)
def patient_summary(consultation_id: int, body: SummaryRequest):
    """Plain-language instructions for the patient (Hinglish or English), saved with the visit."""
    c = _consultation_or_404(consultation_id)
    if not c["soap"]:
        raise HTTPException(409, "This consultation has no note")
    if body.provider and body.provider not in llm.PROVIDERS:
        raise HTTPException(422, f"provider must be one of {llm.PROVIDERS}")
    patient = repository.get_patient(c["patient_id"])
    names = pipeline.names_in(c["transcript"], patient["name"], models.analyzer)
    text = notes.generate_patient_summary(c["soap"], names, body.language, provider=body.provider,
                                          analyzer=models.analyzer)
    repository.set_patient_summary(consultation_id, text)
    return repository.get_consultation(consultation_id)


@app.delete("/consultations/{consultation_id}", status_code=204)
def delete_consultation(consultation_id: int):
    _consultation_or_404(consultation_id)
    repository.delete_consultation(consultation_id)
    return Response(status_code=204)


# ---------- Reports ----------
@app.post("/patients/{patient_id}/reports", response_model=ReportAdded, status_code=201)
async def add_report(patient_id: int, pdf: UploadFile = File(...)):
    _patient_or_404(patient_id)
    if not (pdf.filename or "").lower().endswith(".pdf"):
        raise HTTPException(415, "Only PDF reports are supported")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
        f.write(await pdf.read())
        path = f.name
    try:
        report_id, n = rag.ingest_report(patient_id, path, pdf.filename, models.embedder)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    finally:
        os.remove(path)
    return ReportAdded(report_id=report_id, chunks=n)


@app.delete("/patients/{patient_id}/reports/{report_id}", status_code=204)
def delete_report(patient_id: int, report_id: int):
    _patient_or_404(patient_id)
    if report_id not in {r["id"] for r in repository.list_reports(patient_id)}:
        raise HTTPException(404, "Report not found")
    rag.remove_report(patient_id, report_id)
    return Response(status_code=204)


@app.post("/patients/{patient_id}/ask", response_model=AnswerOut)
def ask(patient_id: int, body: Question):
    patient = _patient_or_404(patient_id)
    if body.provider and body.provider not in llm.PROVIDERS:
        raise HTTPException(422, f"provider must be one of {llm.PROVIDERS}")
    answer = rag.answer_question(patient_id, body.question, models.embedder,
                                 provider=body.provider, known_names=[patient["name"]])
    return AnswerOut(
        answer=answer.text,
        sources=[Source(filename=s["filename"], page=s["page"], text=s["text"]) for s in answer.sources],
    )


# ---------- Monitoring ----------
@app.get("/metrics/llm")
def llm_trace(limit: int = 50):
    return llm.read_trace(limit)


@app.get("/metrics/latency")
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
    return consultation
