"""
Turn the demo recording into text with the real models and save it for the light version
(LIGHT_MODE), whose server is too small for Whisper and pyannote.

    python -m eval.demo_transcript

Only what the speech models produce is saved, with anonymous speaker labels. Masking, roles and
the note are not saved: the light version does those live.
"""

import json
from dataclasses import asdict, astuple
from datetime import date

from app.api.models import models
from app.core.config import WHISPER_MODEL_SIZE
from app.services import diarization, pipeline

AUDIO = "samples/demo_consultation.wav"
OUT = "samples/demo_transcript.json"


def main():
    result, utterances, turns, warnings = pipeline.listen(AUDIO, models.whisper, models.diarizer, language="en")
    if warnings or not turns:
        raise SystemExit(f"Not saved, because there are no speaker labels: {warnings}")
    saved = {
        "audio": AUDIO,
        "source": "PriMock57 by Babylon Health, CC BY 4.0, https://github.com/babylonhealth/primock57",
        "made_on": date.today().isoformat(),
        "models": [f"faster-whisper {WHISPER_MODEL_SIZE}", diarization.MODEL_ID],
        "language": result.language, "language_probability": round(result.language_probability, 3), "duration": result.duration,
        "utterances": [asdict(u) for u in utterances],
        "turns": [astuple(t) for t in turns],
    }
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(saved, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"Wrote {OUT}: {len(utterances)} turns, {len({u.speaker for u in utterances})} speakers.")


if __name__ == "__main__":
    main()
