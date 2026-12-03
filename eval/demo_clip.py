"""
Make a short demo clip from PriMock57 (CC BY 4.0) for the README and the
hosted demo, where Whisper runs on CPU and long audio would be too slow.

    python -m eval.demo_clip --data data/primock57 --id day1_consultation01 --seconds 75
"""

import argparse
import tempfile
import wave
from pathlib import Path

from eval import primock


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/primock57")
    parser.add_argument("--id", default="day1_consultation01")
    parser.add_argument("--seconds", type=int, default=75)
    parser.add_argument("--out", default="samples/demo_consultation.wav")
    args = parser.parse_args()

    [c] = [c for c in primock.load(args.data) if c.id == args.id]
    with tempfile.TemporaryDirectory() as tmp:
        full = primock.mix_to_wav(c, Path(tmp) / "full.wav")
        with wave.open(str(full)) as src, wave.open(args.out, "wb") as dst:
            dst.setparams(src.getparams())
            dst.writeframes(src.readframes(src.getframerate() * args.seconds))
    print(f"Wrote {args.out}. Credit: PriMock57 (Babylon Health), CC BY 4.0, consultation {args.id}.")


if __name__ == "__main__":
    main()
