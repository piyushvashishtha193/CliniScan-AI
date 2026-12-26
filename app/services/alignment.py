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

    groups = []  # [speaker, [(start, end, text), ...]]
    for word in words:
        speaker = speaker_for(word[0], word[1], turns) if turns else "SPEAKER_00"
        if groups and groups[-1][0] == speaker:
            groups[-1][1].append(word)
        else:
            groups.append([speaker, [word]])

    _fix_split_sentences(groups)
    return [
        Utterance(speaker, ws[0][0], ws[-1][1], " ".join(w[2] for w in ws))
        for speaker, ws in groups if ws
    ]


SENTENCE_END = (".", "?", "!", "।")
MAX_MOVED_WORDS = 3


def _fix_split_sentences(groups):
    """
    Speaker turns from diarization often switch a word or two late, so the first words of
    the next speaker's sentence stay with the previous speaker:
        Doctor: "Whereabouts is the pain? In"   Patient: "my lower abdomen."
    If a turn ends with a capitalised, unfinished sentence and the next turn starts in lower
    case, the dangling words (at most three) move to the next turn. The capital is required:
    Roman Hinglish often has none, and there a lower-case start says nothing.
    """
    for current, nxt in zip(groups, groups[1:], strict=False):
        ws, next_ws = current[1], nxt[1]
        if not ws or not next_ws or ws[-1][2].endswith(SENTENCE_END):
            continue
        if not next_ws[0][2][:1].islower():
            continue
        cut = next((i + 1 for i in range(len(ws) - 1, -1, -1) if ws[i][2].endswith(SENTENCE_END)), None)
        if cut is None or len(ws) - cut > MAX_MOVED_WORDS or not ws[cut][2][:1].isupper():
            continue
        nxt[1] = ws[cut:] + next_ws
        current[1] = ws[:cut]
