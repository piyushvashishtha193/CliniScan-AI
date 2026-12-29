"""
Consultation pipeline shared by the UI and the API:
transcribe -> diarize -> align -> redact -> roles -> SOAP note.
"""

import json
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path

from app.services import (
    alignment,
    cloud_listening,
    diarization,
    llm,
    notes,
    redaction,
    roles,
    safety,
    saved,
    transcription,
)
from app.services.romanize import join_names

logger = logging.getLogger(__name__)


@dataclass
class ConsultationResult:
    transcription: transcription.TranscriptionResult
    utterances: list            # alignment.Utterance with real text, speaker = role
    redacted_utterances: list   # same utterances with identifiers masked; this is what the LLM sees
    redaction: redaction.Redaction
    role_method: str            # "llm", "heuristic", "single", "none", or "cloud": Gemini listened to the recording itself
    speaker_count: int = 0
    turns: list = field(default_factory=list)  # raw diarization turns (for DER in evaluation)
    warnings: list = field(default_factory=list)
    note: object = None         # SOAPNote with real names restored
    note_error: str | None = None
    saved: list = field(default_factory=list)  # "speakers", "note": not from now but from an earlier run (services/saved.py)

    def labelled_text(self, redacted=True):
        """Transcript as 'Doctor: ...' lines. Redacted by default, because that's what may leave the machine."""
        source = self.redacted_utterances if redacted else self.utterances
        return "\n".join(f"{u.speaker}: {u.text}" for u in source)


def process_audio(audio_path, whisper_model, diarization_pipeline=None, language=None,
                  analyzer=None, provider=None, use_llm_roles=True, known_names=(), on_stage=None,
                  use_medical_prompt=True):
    """on_stage: optional callback called with each stage name, for progress reporting."""
    stage = on_stage or (lambda name: None)
    result, utterances, turns, warnings = listen(audio_path, whisper_model, diarization_pipeline, language, stage, use_medical_prompt)
    return _mask_and_label(result, utterances, turns, warnings, analyzer, provider, use_llm_roles, known_names, stage)


def listen(audio_path, whisper_model, diarization_pipeline=None, language=None, stage=lambda name: None, use_medical_prompt=True):
    """The heavy half: audio -> who said what, with anonymous speaker labels. Returns (transcription, utterances, turns, warnings)."""
    stage("transcription")
    result = transcription.transcribe(
        whisper_model, audio_path, language=language,
        initial_prompt=transcription.prompt_for(language) if use_medical_prompt else None,
    )
    warnings = []

    turns = []
    if diarization_pipeline is None:
        warnings.append("Speaker labels are off: the diarization model isn't loaded.")
    elif result.segments:
        stage("diarization")
        try:
            turns = diarization.diarize(diarization_pipeline, audio_path)
        except Exception:
            logger.exception("Diarization failed.")
            warnings.append("Speaker labels are off: diarization failed.")

    if turns:
        utterances = alignment.align(result.segments, turns)
    else:
        utterances = [alignment.Utterance("Speaker", s.start, s.end, s.text) for s in result.segments]
    utterances = [replace(u, text=join_names(u.text)) for u in utterances]
    return result, utterances, turns, warnings


def _mask_and_label(result, utterances, turns, warnings, analyzer, provider, use_llm_roles, known_names, stage, saved_roles=None):
    """The light half: mask identifiers, then work out who the doctor is."""
    stage("redaction")
    redactor = redaction.Redactor(analyzer, known_names=known_names)
    redacted_texts = redactor.redact_many([u.text for u in utterances])
    redacted = [replace(u, text=t) for u, t in zip(utterances, redacted_texts, strict=True)]

    method, role_map = "none", {}
    if turns:
        stage("roles")
        role_map, method = roles.label_roles(redacted, use_llm=use_llm_roles, provider=provider, saved=saved_roles)
        for u, r in zip(utterances, redacted, strict=True):
            u.speaker = r.speaker = role_map.get(u.speaker, u.speaker)
        utterances, redacted = _merge_same_speaker(utterances, redacted)

    return ConsultationResult(
        transcription=result,
        utterances=utterances,
        redacted_utterances=redacted,
        redaction=redactor.result(""),
        role_method="llm" if method == "saved" else method,
        saved=["speakers"] if method == "saved" else [],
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
    return _with_note(result, provider, stage)


def run_cloud_recording(wav, analyzer=None, patient_name="", on_stage=None):
    """run_consultation for the light version: Gemini listens instead of the speech models (services/cloud_listening.py)."""
    stage = on_stage or (lambda name: None)
    stage("transcription")
    heard, utterances = cloud_listening.listen(wav)
    result = _mask_and_label(heard, utterances, [], [], analyzer, "gemini", False, [patient_name] if patient_name else [], stage)
    result.role_method, result.speaker_count = "cloud", len({u.speaker for u in utterances})
    return _with_note(result, "gemini", stage)


def _with_note(result, provider, stage):
    if result.utterances:
        stage("soap_note")
        generate_note(result, provider=provider)
    return result


def load_transcript(path):
    """A transcript saved by eval/demo_transcript.py: the output of listen() for one recording."""
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    heard = transcription.TranscriptionResult(segments=[], language=saved["language"], duration=saved["duration"],
                                              language_probability=saved["language_probability"])
    turns = [diarization.SpeakerTurn(*turn) for turn in saved["turns"]]
    return heard, [alignment.Utterance(**u) for u in saved["utterances"]], turns, []


def run_transcript(path, analyzer=None, provider=None, patient_name="", on_stage=None):
    """
    run_consultation for a recording that was turned into text earlier: everything after that runs now. If the AI is busy in the
    public demo, the speakers and the note come from an earlier run, and result.saved says so.
    """
    stage = on_stage or (lambda name: None)
    result = _mask_and_label(*load_transcript(path), analyzer, provider, True, [patient_name] if patient_name else [], stage,
                             saved.speakers(path))
    earlier = saved.note([{"speaker": u.speaker, "text": u.text} for u in result.utterances])
    if not (result.saved and earlier):  # when the AI has just failed for the speakers, don't make the visitor wait for it again
        _with_note(result, provider, stage)
    if result.note is None and earlier:
        result.note, result.note_error = earlier, None
        result.saved.append("note")
    return result


def generate_note(result, provider=None):
    """Write the SOAP note from the redacted transcript, then restore real values locally."""
    try:
        note = notes.generate_soap_note(result.labelled_text(redacted=True), provider=provider)
        result.note = safety.add_heard_allergies(note.restore(result.redaction), [(u.speaker, u.text) for u in result.utterances])
        result.note_error = None
    except Exception as e:
        logger.exception("SOAP note generation failed.")
        result.note, result.note_error = None, str(e) if isinstance(e, llm.AIError) else llm.BUSY
    return result


def note_from_saved(utterances, patient_name="", analyzer=None, provider=None):
    """Write a note again for a stored consultation (e.g. after the LLM was unavailable)."""
    redactor = redaction.Redactor(analyzer, known_names=[patient_name] if patient_name else [])
    texts = redactor.redact_many([u["text"] for u in utterances])
    dialogue = "\n".join(f"{u['speaker']}: {t}" for u, t in zip(utterances, texts, strict=True))
    note = notes.generate_soap_note(dialogue, provider=provider).restore(redactor.result(""))
    return safety.add_heard_allergies(note, [(u["speaker"], u["text"]) for u in utterances])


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
