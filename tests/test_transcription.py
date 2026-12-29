"""
Tests for the transcription service, using a fake model so they run
without a GPU or downloading Whisper.
"""

from types import SimpleNamespace

import pytest

from app.services import transcription


def fake_segment(start, end, text, words):
    return SimpleNamespace(
        start=start,
        end=end,
        text=text,
        words=[SimpleNamespace(start=s, end=e, word=w, probability=0.9) for s, e, w in words],
    )


class FakeModel:
    def __init__(self, segments, language="hi"):
        self.segments = segments
        self.language = language
        self.calls = []

    def transcribe(self, audio_path, **kwargs):
        self.calls.append(kwargs)
        info = SimpleNamespace(language=self.language, language_probability=0.87, duration=12.0)
        return iter(self.segments), info


def test_transcribe_returns_segments_with_words():
    model = FakeModel([
        fake_segment(0.0, 2.0, " Kya problem hai? ", [(0.0, 0.4, " Kya"), (0.4, 1.0, " problem"), (1.0, 2.0, " hai?")]),
        fake_segment(2.5, 4.0, " Sar dard hai.", [(2.5, 3.0, " Sar"), (3.0, 3.5, " dard"), (3.5, 4.0, " hai.")]),
    ])

    result = transcription.transcribe(model, "dummy.wav", language="hi")

    assert result.language == "hi"
    assert result.duration == 12.0
    assert len(result.segments) == 2
    assert result.segments[0].text == "Kya problem hai?"
    assert [w.text for w in result.segments[1].words] == ["Sar", "dard", "hai."]
    assert result.text == "Kya problem hai? Sar dard hai."
    assert result.seconds_taken >= 0


def test_transcribe_asks_for_word_timestamps_and_language():
    model = FakeModel([])
    transcription.transcribe(model, "dummy.wav", language="en")

    kwargs = model.calls[0]
    assert kwargs["word_timestamps"] is True  # diarization alignment depends on this
    assert kwargs["language"] == "en"


def test_empty_audio_gives_empty_text():
    result = transcription.transcribe(FakeModel([]), "dummy.wav")
    assert result.segments == []
    assert result.text == ""


def test_language_options():
    assert transcription.LANGUAGES["Auto-detect"] is None
    assert transcription.LANGUAGES["Hindi / Hinglish"] == "hi"


def test_initial_prompt_is_passed_through():
    model = FakeModel([])
    transcription.transcribe(model, "dummy.wav", language="hi", initial_prompt=transcription.MEDICAL_PROMPT)
    assert "paracetamol" in model.calls[0]["initial_prompt"]


def test_hinglish_gets_a_piece_of_conversation_as_prompt():
    """A list of words made Whisper translate real Hinglish into English."""
    assert transcription.prompt_for("hi") == transcription.HINGLISH_PROMPT and "Doctor saab" in transcription.HINGLISH_PROMPT
    assert transcription.prompt_for("en") == transcription.prompt_for(None) == transcription.MEDICAL_PROMPT


def test_without_a_graphics_card_the_small_model_is_used(monkeypatch):
    faster_whisper = pytest.importorskip("faster_whisper")
    asked = []

    def load(size, device, compute_type):
        asked.append((size, device))
        if device == "cuda":
            raise RuntimeError("CUDA is not available")
        return "model"

    monkeypatch.setattr(faster_whisper, "WhisperModel", load)
    monkeypatch.setattr(faster_whisper, "download_model", lambda size, local_files_only: size)
    assert transcription.load_model("medium", "cuda") == "model" and asked == [("medium", "cuda"), ("small", "cpu")]
    asked.clear()
    assert transcription.load_model("medium", "cpu") == "model" and asked == [("medium", "cpu")]  # chosen on purpose


def test_devanagari_output_is_romanized():
    model = FakeModel([fake_segment(0.0, 2.0, " मेरा नाम सुनीता है", [(0.0, 0.5, " मेरा"), (0.5, 1.0, " नाम"),
                                                                    (1.0, 1.6, " सुनीता"), (1.6, 2.0, " है")])])
    result = transcription.transcribe(model, "dummy.wav", language="hi")
    assert result.segments[0].text == "mera naam sunita hai"
    assert [w.text for w in result.segments[0].words] == ["mera", "naam", "sunita", "hai"]

    kept = transcription.transcribe(model, "dummy.wav", language="hi", roman=False)
    assert kept.segments[0].text == "मेरा नाम सुनीता है"
