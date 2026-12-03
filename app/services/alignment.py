"""Assign each transcribed word to a speaker turn and merge words into utterances."""

from dataclasses import dataclass


@dataclass
class Utterance:
    speaker: str
    start: float
    end: float
    text: str


def _overlap(a_start, a_end, b_start, b_end):
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def speaker_for(start, end, turns):
    best, best_overlap = None, 0.0
    for turn in turns:
        overlap = _overlap(start, end, turn.start, turn.end)
        if overlap > best_overlap:
            best, best_overlap = turn, overlap
    if best is not None:
        return best.speaker

    middle = (start + end) / 2
    nearest = min(turns, key=lambda t: min(abs(middle - t.start), abs(middle - t.end)))
    return nearest.speaker


def align(segments, turns):
    """
    segments: transcription segments (with .words)
    turns: diarization turns
    Returns utterances: consecutive words by the same speaker, merged.
    """
    words = []
    for segment in segments:
        if segment.words:
            words.extend((w.start, w.end, w.text) for w in segment.words)
        else:
            words.append((segment.start, segment.end, segment.text))

    utterances = []
    for start, end, text in words:
        speaker = speaker_for(start, end, turns) if turns else "SPEAKER_00"
        if utterances and utterances[-1].speaker == speaker:
            last = utterances[-1]
            last.end = end
            last.text = f"{last.text} {text}"
        else:
            utterances.append(Utterance(speaker, start, end, text))
    return utterances
