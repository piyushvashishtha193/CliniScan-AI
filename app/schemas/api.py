"""API request/response models."""

from pydantic import BaseModel, Field

from app.schemas.soap import SOAPNote


class PatientIn(BaseModel):
    name: str = Field(min_length=1)
    age: int | None = Field(default=None, ge=0, le=120)
    sex: str | None = None
    phone: str | None = None
    allergies: str | None = None
    conditions: str | None = None


class Patient(PatientIn):
    id: int
    created_at: str
    consultations: int | None = None
    last_visit: str | None = None


class UtteranceOut(BaseModel):
    speaker: str
    start: float
    end: float
    text: str


class NoteSource(BaseModel):
    lines: list[int]      # indexes in transcript; empty if nobody said it
    denied: bool = False  # these lines say the opposite


class Consultation(BaseModel):
    id: int
    patient_id: int
    created_at: str
    language: str | None
    audio_seconds: float | None
    transcript: list[UtteranceOut]
    redacted_transcript: str | None
    soap: SOAPNote | None
    role_method: str | None
    llm_provider: str | None
    reviewed: bool = False
    reviewed_at: str | None = None
    masked: dict = {}
    note_seconds: float | None = None
    patient_summary: str | None = None
    allergy_warnings: list[str] = []
    unknown_allergies: list[str] = []  # names the allergy check doesn't know, so that it can't warn about them
    other_name: str | None = None    # the patient in the recording gives this name, which isn't the name in the record
    consent_at: str | None = None    # when it was confirmed that the patient agreed to be recorded
    sources: dict[str, NoteSource] | None = None  # for each line of the note, after POST .../sources


class Job(BaseModel):
    id: str
    status: str            # queued, running, done, failed
    stage: str | None      # transcription, diarization, redaction, roles, soap_note, saving, done
    patient_id: int | None
    consultation_id: int | None
    error: str | None
    created_at: str
    updated_at: str


class JobCreated(BaseModel):
    job_id: str
    status_url: str


class ReportAdded(BaseModel):
    report_id: int
    chunks: int
    scanned_pages: int = 0     # read by OCR: compare the values with the original
    check: list[str] = []      # rows OCR was unsure about
    other_name: str | None = None  # name printed on the report, if it isn't the patient's
    not_english: bool = False  # a scan has a script OCR can't read (not English or Hindi): text is missing


class Question(BaseModel):
    question: str = Field(min_length=2)
    provider: str | None = None


class Source(BaseModel):
    filename: str
    page: int
    text: str


class AnswerOut(BaseModel):
    answer: str
    sources: list[Source]


class SummaryRequest(BaseModel):
    language: str = Field(default="hinglish", pattern="^(hinglish|english)$")
    provider: str | None = None


class SwapRequest(BaseModel):
    write_note_again: bool = True  # the note depends on who the doctor is; an approved note is never written again
    provider: str | None = None
