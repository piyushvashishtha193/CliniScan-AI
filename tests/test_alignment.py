from app.services.alignment import align, speaker_for
from app.services.diarization import SpeakerTurn
from app.services.transcription import Segment, Word

TURNS = [
    SpeakerTurn(0.0, 2.0, "SPEAKER_00"),
    SpeakerTurn(2.2, 5.0, "SPEAKER_01"),
]


def test_word_gets_speaker_with_most_overlap():
    assert speaker_for(0.5, 1.0, TURNS) == "SPEAKER_00"
    assert speaker_for(1.9, 2.6, TURNS) == "SPEAKER_01"  # 0.1s vs 0.4s


def test_word_in_a_gap_gets_nearest_speaker():
    assert speaker_for(2.12, 2.18, TURNS) == "SPEAKER_01"
    assert speaker_for(9.0, 9.5, TURNS) == "SPEAKER_01"


def test_align_splits_one_whisper_segment_between_speakers():
    # Whisper often puts a question and its answer in one segment
    segment = Segment(0.0, 4.0, "Fever hai? Haan, teen din se.", words=[
        Word(0.2, 0.8, "Fever", 0.9), Word(0.8, 1.5, "hai?", 0.9),
        Word(2.5, 3.0, "Haan,", 0.9), Word(3.0, 3.4, "teen", 0.9), Word(3.4, 3.9, "din", 0.9),
    ])
    utterances = align([segment], TURNS)

    assert [(u.speaker, u.text) for u in utterances] == [
        ("SPEAKER_00", "Fever hai?"),
        ("SPEAKER_01", "Haan, teen din"),
    ]
    assert utterances[1].start == 2.5 and utterances[1].end == 3.9


def test_segment_without_words_is_used_whole():
    utterances = align([Segment(0.1, 1.5, "Namaste", words=[])], TURNS)
    assert utterances[0].speaker == "SPEAKER_00"
    assert utterances[0].text == "Namaste"
