"""Speech-to-text with Faster-Whisper. Word timestamps are kept for speaker alignment."""

import logging
import os
import sys
from dataclasses import dataclass, field

from app.core.config import ROMANIZE_HINDI, WHISPER_COMPUTE_TYPE, WHISPER_DEVICE, WHISPER_MODEL_SIZE
from app.core.logging import log_latency
from app.services.romanize import romanize

logger = logging.getLogger(__name__)

# UI label -> Whisper language code. None means Whisper detects it.
LANGUAGES = {
    "Auto-detect": None,
    "English": "en",
    "Hindi / Hinglish": "hi",
}

# Whisper copies the spelling/script of its prompt, so this pushes Hindi audio
# towards Roman Hinglish with English drug names. Whisper reads ~224 tokens max.
MEDICAL_PROMPT = (
    "Doctor aur patient ki OPD consultation. Patient ko fever, headache, sar dard, "
    "loose motion, vomiting, cough, cold, chest pain, BP, sugar, thyroid ki problem hai. "
    "Medicines: paracetamol, Dolo 650, Crocin, azithromycin, amoxicillin, pantoprazole, "
    "ORS, metformin, amlodipine, cetirizine, ibuprofen."
)


@dataclass
class Word:
    start: float
    end: float
    text: str
    probability: float


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list = field(default_factory=list)


@dataclass
class TranscriptionResult:
    segments: list
    language: str
    language_probability: float
    duration: float
    seconds_taken: float = 0.0

    @property
    def text(self):
        return " ".join(s.text for s in self.segments)


def _add_windows_cuda_paths():
    """
    On Windows, ctranslate2 can't find the cuBLAS/cuDNN DLLs that pip installs
    inside the nvidia/* packages. Put their bin folders on PATH before loading it.
    """
    if sys.platform != "win32":
        return
    try:
        import nvidia
    except ImportError:
        return
    for base in nvidia.__path__:
        for lib in ("cublas", "cudnn"):
            bin_dir = os.path.join(base, lib, "bin")
            if os.path.isdir(bin_dir) and bin_dir not in os.environ["PATH"]:
                os.environ["PATH"] = bin_dir + os.pathsep + os.environ["PATH"]


def load_model(model_size=WHISPER_MODEL_SIZE, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE_TYPE):
    """Load Whisper on the GPU, falling back to CPU if CUDA isn't usable."""
    _add_windows_cuda_paths()
    from faster_whisper import WhisperModel, download_model

    with log_latency("whisper_load"):
        try:
            model_size = download_model(model_size, local_files_only=True)  # the folder on this computer, without asking online
        except Exception:
            pass  # not downloaded yet, or already a folder: WhisperModel handles both
        if device == "cuda":
            try:
                return WhisperModel(model_size, device="cuda", compute_type=compute_type)
            except Exception:
                logger.warning("CUDA load failed, falling back to CPU.", exc_info=True)
        return WhisperModel(model_size, device="cpu", compute_type="int8")


def transcribe(model, audio_path, language=None, initial_prompt=None, roman=ROMANIZE_HINDI):
    """language: "en", "hi" or None (auto). "en" on Hindi speech translates rather than transcribes."""
    with log_latency("transcription") as timing:
        raw_segments, info = model.transcribe(
            audio_path,
            language=language,
            initial_prompt=initial_prompt,
            beam_size=5,
            word_timestamps=True,
            vad_filter=True,  # skips silence, which also cuts hallucinated text on long pauses
        )
        segments = [_to_segment(s, roman) for s in raw_segments]  # the generator does the actual work

    return TranscriptionResult(
        segments=segments,
        language=info.language,
        language_probability=info.language_probability,
        duration=info.duration,
        seconds_taken=timing["seconds"],
    )


def _to_segment(raw, roman=False):
    fix = romanize if roman else (lambda t: t)
    words = [Word(w.start, w.end, fix(w.word.strip()), w.probability) for w in (raw.words or [])]
    return Segment(start=raw.start, end=raw.end, text=fix(raw.text.strip()), words=words)
