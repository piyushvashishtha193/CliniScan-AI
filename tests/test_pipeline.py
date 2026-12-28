from types import SimpleNamespace

from app.services import diarization, llm, pipeline
from app.services.diarization import SpeakerTurn
from tests.test_transcription import FakeModel, fake_segment


def fake_whisper():
    return FakeModel([
        fake_segment(0.0, 3.0, "Kya problem hai? Fever hai.", [(0.0, 0.5, " Kya"), (0.5, 1.0, " problem"),
                                                              (1.0, 1.4, " hai?"), (2.0, 2.5, " Fever"),
                                                              (2.5, 3.0, " hai.")]),
    ])


def make_result():
    """A finished ConsultationResult for storage tests."""
    from app.schemas.soap import SOAPNote
    from app.services.alignment import Utterance
    from app.services.redaction import Redaction
    from app.services.transcription import TranscriptionResult

    result = pipeline.ConsultationResult(
        transcription=TranscriptionResult([], "hi", 0.9, 12.0),
        utterances=[Utterance("Doctor", 0, 1, "Ramesh ji, kya hua?"), Utterance("Patient", 1, 2, "Fever hai.")],
        redacted_utterances=[Utterance("Doctor", 0, 1, "<PERSON_1> ji, kya hua?"), Utterance("Patient", 1, 2, "Fever hai.")],
        redaction=Redaction("", {"<PERSON_1>": "Ramesh"}),  # counts -> {"PERSON": 1}
        role_method="llm",
        speaker_count=2,
    )
    result.note = SOAPNote.model_validate({"chief_complaint": "Fever", "subjective": {"history_of_present_illness": "Fever"},
                                           "objective": {}, "assessment": {}, "plan": {}})
    return result


def test_full_pipeline_labels_doctor_and_patient(monkeypatch):
    monkeypatch.setattr(diarization, "diarize", lambda p, path: [
        SpeakerTurn(0.0, 1.5, "SPEAKER_00"), SpeakerTurn(1.8, 3.2, "SPEAKER_01"),
    ])
    monkeypatch.setattr(llm, "generate", lambda *a, **k: '{"SPEAKER_00": "Doctor", "SPEAKER_01": "Patient"}')

    result = pipeline.process_audio("x.wav", fake_whisper(), diarization_pipeline=object())

    assert result.labelled_text() == "Doctor: Kya problem hai?\nPatient: Fever hai."
    assert result.labelled_text(redacted=False) == result.labelled_text()
    assert result.role_method == "llm"
    assert result.warnings == []


def test_pipeline_without_diarization_still_returns_transcript():
    result = pipeline.process_audio("x.wav", fake_whisper(), diarization_pipeline=None)
    assert result.role_method == "none"
    assert result.utterances[0].text == "Kya problem hai? Fever hai."
    assert result.warnings


def test_diarization_error_becomes_warning(monkeypatch):
    def boom(p, path):
        raise RuntimeError("bad audio")
    monkeypatch.setattr(diarization, "diarize", boom)
    result = pipeline.process_audio("x.wav", fake_whisper(), diarization_pipeline=object())
    assert result.warnings == ["Speaker labels are off: diarization failed."]


def test_to_turns_sorts_by_start():
    def seg(start, end):
        return SimpleNamespace(start=start, end=end)

    annotation = SimpleNamespace(itertracks=lambda yield_label: [
        (seg(3.0, 4.0), "A", "SPEAKER_01"), (seg(0.0, 2.0), "B", "SPEAKER_00"),
    ])
    turns = diarization.to_turns(annotation)
    assert [t.speaker for t in turns] == ["SPEAKER_00", "SPEAKER_01"]


def test_llm_only_sees_redacted_text_and_note_is_restored(monkeypatch):
    import json


    whisper = FakeModel([
        fake_segment(0.0, 2.0, "Mera naam Ramesh hai.", [(0.0, 0.5, " Mera"), (0.5, 1.0, " naam"),
                                                          (1.0, 1.5, " Ramesh"), (1.5, 2.0, " hai.")]),
        fake_segment(2.5, 4.0, "Ramesh ji, kab se?", [(2.5, 3.0, " Ramesh"), (3.0, 3.3, " ji,"),
                                                       (3.3, 3.6, " kab"), (3.6, 4.0, " se?")]),
    ])
    monkeypatch.setattr(diarization, "diarize", lambda p, path: [
        SpeakerTurn(0.0, 2.2, "SPEAKER_00"), SpeakerTurn(2.3, 4.2, "SPEAKER_01"),
    ])
    prompts = []

    def fake_llm(prompt, stage="llm", **kwargs):
        prompts.append(prompt)
        if stage == "llm_roles":
            return '{"SPEAKER_00": "Patient", "SPEAKER_01": "Doctor"}'
        return json.dumps({"chief_complaint": "Visit by <PERSON_1>", "subjective": {"history_of_present_illness": "x"},
                           "objective": {}, "assessment": {}, "plan": {}})

    monkeypatch.setattr(llm, "generate", fake_llm)
    result = pipeline.process_audio("x.wav", whisper, diarization_pipeline=object())
    pipeline.generate_note(result)

    assert all("Ramesh" not in p for p in prompts)
    assert result.utterances[0].text == "Mera naam Ramesh hai."  # local copy keeps the real text
    assert result.note.chief_complaint == "Visit by Ramesh"


def test_diarization_access_errors_are_explained():
    hint = diarization._access_hint(Exception("403 Forbidden: Please enable access to public gated repositories "
                                              "in your fine-grained token settings"))
    assert "gated repos" in hint
    assert "invalid" in diarization._access_hint(Exception("401 Client Error: Invalid credentials"))


def test_a_medicine_name_in_two_words_is_joined(monkeypatch):
    """Whisper wrote "इमलोडि पीन"; the words are converted one by one, so they have to be joined in the sentence."""
    monkeypatch.setattr(diarization, "diarize", lambda p, path: [SpeakerTurn(0.0, 3.0, "SPEAKER_00")])
    words = [(0.0, 0.5, " इमलोडि"), (0.5, 1.0, " पीन"), (1.0, 1.4, " 5"), (1.4, 1.8, " मजी"), (1.8, 2.4, " लीजिए")]
    model = FakeModel([fake_segment(0.0, 2.5, "इमलोडि पीन 5 मजी लीजिए", words)])
    _, utterances, _, _ = pipeline.listen("x.wav", model, object(), language="hi")
    assert [u.text for u in utterances] == ["amlodipine 5 mg lijie"]
