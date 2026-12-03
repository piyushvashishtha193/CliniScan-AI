"""
PriMock57 loader (57 mock GP consultations, separate doctor/patient audio).

    git lfs install
    git clone https://github.com/babylonhealth/primock57 data/primock57
"""

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path

INTERVAL = re.compile(r'xmin = ([\d.]+)\s*\n\s*xmax = ([\d.]+)\s*\n\s*text = "(.*?)"\s*\n', re.S)


@dataclass
class Consultation:
    id: str
    doctor_audio: Path
    patient_audio: Path
    utterances: list   # [(start, end, "Doctor"/"Patient", text)], time-sorted
    note: str
    highlights: list

    @property
    def reference_text(self):
        return " ".join(text for *_, text in self.utterances)

    @property
    def reference_turns(self):
        return [(s, e, role) for s, e, role, _ in self.utterances]

    @property
    def reference_dialogue(self):
        return "\n".join(f"{role}: {text}" for _, _, role, text in self.utterances)


def parse_textgrid(path, role):
    text = Path(path).read_text(encoding="utf-8")
    return [
        (float(start), float(end), role, words.replace('""', '"').strip())
        for start, end, words in INTERVAL.findall(text)
        if words.strip()
    ]


def load(root, limit=None):
    root = Path(root)
    ids = sorted(p.name.removesuffix("_doctor.wav") for p in (root / "audio").glob("*_doctor.wav"))
    out = []
    for cid in ids[:limit]:
        utterances = (parse_textgrid(root / "transcripts" / f"{cid}_doctor.TextGrid", "Doctor")
                      + parse_textgrid(root / "transcripts" / f"{cid}_patient.TextGrid", "Patient"))
        note = json.loads((root / "notes" / f"{cid}.json").read_text(encoding="utf-8"))
        highlights = note.get("highlights") or []
        if isinstance(highlights, str):  # some files store the list as a string
            try:
                highlights = ast.literal_eval(highlights)
            except (ValueError, SyntaxError):
                highlights = [highlights]
        out.append(Consultation(
            id=cid,
            doctor_audio=root / "audio" / f"{cid}_doctor.wav",
            patient_audio=root / "audio" / f"{cid}_patient.wav",
            utterances=sorted(utterances),
            note=note.get("note", ""),
            highlights=list(highlights),
        ))
    return out


def mix_to_wav(consultation, out_path, sample_rate=16000):
    """PriMock has one file per speaker; the pipeline expects one recording, so mix them."""
    import wave

    import numpy as np
    from faster_whisper import decode_audio

    doctor = decode_audio(str(consultation.doctor_audio), sampling_rate=sample_rate)
    patient = decode_audio(str(consultation.patient_audio), sampling_rate=sample_rate)
    n = max(len(doctor), len(patient))
    mixed = np.zeros(n, dtype="float32")
    mixed[: len(doctor)] += doctor
    mixed[: len(patient)] += patient
    mixed = np.clip(mixed, -1.0, 1.0)

    with wave.open(str(out_path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes((mixed * 32767).astype("<i2").tobytes())
    return out_path
