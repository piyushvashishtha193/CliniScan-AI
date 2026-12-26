"""
Consultation pipeline shared by the UI and the API:
transcribe -> diarize -> align -> redact -> roles -> SOAP note.
"""

import logging
from dataclasses import dataclass, field, replace

from app.services import alignment, diarization, notes, redaction, roles, transcription

logger = logging.getLogger(__name__)


@dataclass
class ConsultationResult:
    transcription: transcription.TranscriptionResult
    utterances: list            # alignment.Utterance with real text, speaker = role
    redacted_utterances: list   # same utterances with identifiers masked; this is what the LLM sees
    redaction: redaction.Redaction
    role_method: str            # "llm", "heuristic", "single" or "none"
    speaker_count: int = 0
    turns: list = field(default_factory=list)  # raw diarization turns (for DER in evaluation)
    warnings: list = field(default_factory=list)
    note: object = None         # SOAPNote with real names restored
    note_error: str | None = None

    def labelled_text(self, redacted=True):
        """Transcript as 'Doctor: ...' lines. Redacted by default, because that's what may leave the machine."""
        source = self.redacted_utterances if redacted else self.utterances
        return "\n".join(f"{u.speaker}: {u.text}" for u in source)


def process_audio(audio_path, whisper_model, diarization_pipeline=None, language=None,
                  analyzer=None, provider=None, use_llm_roles=True, known_names=(), on_stage=None,
                  use_medical_prompt=True):
    """on_stage: optional callback called with each stage name, for progress reporting."""
    stage = on_stage or (lambda name: None)

    stage("transcription")
    result = transcription.transcribe(
        whisper_model, audio_path, language=language,
        initial_prompt=transcription.MEDICAL_PROMPT if use_medical_prompt else None,
    )
    warnings = []

    turns = []
    if diarization_pipeline is None:
        warnings.append("Speaker labels are off: the diarization model isn't loaded.")
    elif result.segments:
        stage("diarization")
        try:
            turns = diarization.diarize(diarization_pipeline, audio_path)
        except Exception as e:
            logger.exception("Diarization failed.")
            warnings.append(f"Speaker labels are off: diarization failed ({e}).")

    if turns:
        utterances = alignment.align(result.segments, turns)
    else:
        utterances = [alignment.Utterance("Speaker", s.start, s.end, s.text) for s in result.segments]

    stage("redaction")
    redactor = redaction.Redactor(analyzer, known_names=known_names)
    redacted_texts = redactor.redact_many([u.text for u in utterances])
    redacted = [replace(u, text=t) for u, t in zip(utterances, redacted_texts, strict=True)]

    method, role_map = "none", {}
    if turns:
        stage("roles")
        role_map, method = roles.label_roles(redacted, use_llm=use_llm_roles, provider=provider)
        for u, r in zip(utterances, redacted, strict=True):
            u.speaker = r.speaker = role_map.get(u.speaker, u.speaker)
        utterances, redacted = _merge_same_speaker(utterances, redacted)

    return ConsultationResult(
        transcription=result,
        utterances=utterances,
        redacted_utterances=redacted,
        redaction=redactor.result(""),
        role_method=method,
        speaker_count=len(role_map),
        turns=turns,
        warnings=warnings,
    )


def run_consultation(audio_path, whisper_model, diarization_pipeline=None, language=None, analyzer=None,
                     provider=None, patient_name="", on_stage=None):
    """The whole consultation flow used by both the UI and the API: audio -> masked transcript -> draft note."""
    stage = on_stage or (lambda name: None)
    result = process_audio(
        audio_path, whisper_model, diarization_pipeline, language=language, analyzer=analyzer, provider=provider,
        known_names=[patient_name] if patient_name else [], on_stage=stage,
    )
    if result.utterances:
        stage("soap_note")
        generate_note(result, provider=provider)
    return result


def generate_note(result, provider=None):
    """Write the SOAP note from the redacted transcript, then restore real values locally."""
    try:
        note = notes.generate_soap_note(result.labelled_text(redacted=True), provider=provider)
        result.note = note.restore(result.redaction)
        result.note_error = None
    except Exception as e:
        logger.exception("SOAP note generation failed.")
        result.note, result.note_error = None, str(e)
    return result


def note_from_saved(utterances, patient_name="", analyzer=None, provider=None):
    """Write a note again for a stored consultation (e.g. after the LLM was unavailable)."""
    redactor = redaction.Redactor(analyzer, known_names=[patient_name] if patient_name else [])
    texts = redactor.redact_many([u["text"] for u in utterances])
    dialogue = "\n".join(f"{u['speaker']}: {t}" for u, t in zip(utterances, texts, strict=True))
    return notes.generate_soap_note(dialogue, provider=provider).restore(redactor.result(""))


def names_in(utterances, patient_name="", analyzer=None):
    """Every person name the redactor finds in a stored transcript, plus the patient's own."""
    redactor = redaction.Redactor(analyzer, known_names=[patient_name] if patient_name else [])
    redactor.redact_many([u["text"] for u in utterances])
    found = [v for tag, v in redactor.mapping.items() if tag.startswith("<PERSON_")]
    return list(dict.fromkeys(([patient_name] if patient_name else []) + found))


def _merge_same_speaker(utterances, redacted):
    """After relabelling, two labels can become the same role. Merge neighbours (in both lists)."""
    merged, merged_redacted = [], []
    for u, r in zip(utterances, redacted, strict=True):
        if merged and merged[-1].speaker == u.speaker:
            for target, src in ((merged[-1], u), (merged_redacted[-1], r)):
                target.end = src.end
                target.text = f"{target.text} {src.text}"
        else:
            merged.append(u)
            merged_redacted.append(r)
    return merged, merged_redacted
