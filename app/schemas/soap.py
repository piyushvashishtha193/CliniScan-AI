"""SOAP note schema. Empty lists mean "not discussed"."""

from pydantic import BaseModel, Field

DISCLAIMER = "AI-generated draft for clinician review."


class Medication(BaseModel):
    name: str
    dose: str | None = None
    frequency: str | None = None
    duration: str | None = None
    instructions: str | None = None


class Subjective(BaseModel):
    history_of_present_illness: str = Field(description="Short narrative of the complaint in the patient's words")
    symptoms: list[str] = []
    duration: str | None = None
    past_history: list[str] = Field(default=[], description="Past illnesses, surgeries, chronic conditions mentioned")
    current_medications: list[str] = Field(default=[], description="Medicines the patient is already taking")
    allergies: list[str] = []


class Objective(BaseModel):
    vitals: list[str] = Field(default=[], description='Only values said aloud, e.g. "BP 140/90"')
    examination_findings: list[str] = []


class Assessment(BaseModel):
    provisional_diagnosis: list[str] = Field(default=[], description="Only what the doctor said or clearly implied")
    differential_diagnosis: list[str] = []


class Plan(BaseModel):
    medications: list[Medication] = []
    investigations: list[str] = []
    advice: list[str] = []
    follow_up: str | None = None


class SOAPNote(BaseModel):
    chief_complaint: str
    subjective: Subjective
    objective: Objective
    assessment: Assessment
    plan: Plan
    disclaimer: str = DISCLAIMER

    def restore(self, redaction):
        """Swap redaction tags back to real values (local only)."""
        return SOAPNote.model_validate(_restore(self.model_dump(), redaction))


def _restore(value, redaction):
    if isinstance(value, str):
        return redaction.restore(value)
    if isinstance(value, list):
        return [_restore(v, redaction) for v in value]
    if isinstance(value, dict):
        return {k: _restore(v, redaction) for k, v in value.items()}
    return value
