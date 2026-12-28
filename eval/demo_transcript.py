"""
Turn the demo recordings into text with the real models and save it for the light version
(LIGHT_MODE), whose server is too small for Whisper and pyannote.

    python -m eval.demo_transcript                     (all of them)
    python -m eval.demo_transcript demo_hinglish.wav   (only one)

Only what the speech models produce is saved, with anonymous speaker labels. Masking, roles and
the note are not saved: the light version does those live.
"""

import json
import sys
from dataclasses import asdict, astuple
from datetime import date

from app.api.models import models
from app.services import diarization, pipeline, transcription

# recording: (saved transcript, Whisper model, language, source). "medium" hears Hindi better than the app's default "small"
# ("dawai se allergy" was "dabahi salar ji") but takes about four times as long.
RECORDINGS = {
    "demo_consultation.wav": ("demo_transcript.json", "small", "en",
                              "PriMock57 by Babylon Health, CC BY 4.0, https://github.com/babylonhealth/primock57"),
    "demo_hinglish.wav": ("demo_hinglish.json", "medium", "hi", "Made-up conversation with computer voices (eval/demo_hinglish_clip.py)"),
    "demo_ramesh.wav": ("demo_ramesh.json", "medium", "hi", "Made-up conversation with computer voices (eval/demo_hinglish_clip.py)"),
}


def save(name):
    out, size, language, source = RECORDINGS[name]
    audio, out = f"samples/{name}", f"samples/{out}"
    result, utterances, turns, warnings = pipeline.listen(audio, transcription.load_model(size), models.diarizer, language=language)
    if warnings or not turns:
        raise SystemExit(f"Not saved, because there are no speaker labels: {warnings}")
    saved = {
        "audio": audio,
        "source": source,
        "made_on": date.today().isoformat(),
        "models": [f"faster-whisper {size}", diarization.MODEL_ID],
        "language": result.language, "language_probability": round(result.language_probability, 3), "duration": result.duration,
        "utterances": [asdict(u) for u in utterances],
        "turns": [astuple(t) for t in turns],
    }
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(saved, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"Wrote {out}: {len(utterances)} turns, {len({u.speaker for u in utterances})} speakers.")


def main():
    for name in sys.argv[1:] or RECORDINGS:
        save(name)


if __name__ == "__main__":
    main()
