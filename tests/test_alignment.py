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


def test_dangling_words_move_to_the_next_speaker():
    from types import SimpleNamespace as NS

    from app.services.alignment import align
    from app.services.diarization import SpeakerTurn

    words = [(0.0, 0.5, "Whereabouts"), (0.5, 0.7, "is"), (0.7, 0.9, "the"), (0.9, 1.2, "pain?"), (1.3, 1.5, "In"),
             (1.6, 1.8, "my"), (1.8, 2.1, "lower"), (2.1, 2.6, "abdomen.")]
    segment = NS(start=0.0, end=2.6, text="", words=[NS(start=a, end=b, text=t) for a, b, t in words])
    turns = [SpeakerTurn(0.0, 1.55, "SPEAKER_00"), SpeakerTurn(1.55, 2.6, "SPEAKER_01")]
    out = align([segment], turns)
    assert [(u.speaker, u.text) for u in out] == [("SPEAKER_00", "Whereabouts is the pain?"),
                                                  ("SPEAKER_01", "In my lower abdomen.")]
    assert out[1].start == 1.3


def test_lower_case_hinglish_words_stay_with_their_speaker():
    from types import SimpleNamespace as NS

    from app.services.alignment import align
    from app.services.diarization import SpeakerTurn

    words = [(0.0, 0.5, "dard"), (0.5, 0.9, "hai."), (1.0, 1.4, "accha"), (1.6, 2.0, "kab"), (2.0, 2.4, "se?")]
    segment = NS(start=0.0, end=2.4, text="", words=[NS(start=a, end=b, text=t) for a, b, t in words])
    out = align([segment], [SpeakerTurn(0.0, 1.5, "SPEAKER_00"), SpeakerTurn(1.5, 2.4, "SPEAKER_01")])
    assert [u.text for u in out] == ["dard hai. accha", "kab se?"]


def test_diarization_step_is_a_share_of_the_window():
    from types import SimpleNamespace as NS

    from app.services.diarization import _set_step

    pipeline = NS(segmentation_step=0.1, _segmentation=NS(duration=10.0, step=1.0))
    _set_step(pipeline, 0.2)
    assert pipeline._segmentation.step == 2.0
    _set_step(NS(), 0.2)  # another pyannote version: keep its default instead of failing
