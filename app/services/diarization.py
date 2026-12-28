"""Who spoke when, using pyannote's community-1 pipeline."""

import logging
import os
import warnings
from dataclasses import dataclass

from app.core.config import DIARIZATION_DEVICE, DIARIZATION_STEP, HUGGINGFACE_TOKEN, MAX_SPEAKERS, MIN_SPEAKERS
from app.core.logging import log_latency

logger = logging.getLogger(__name__)

MODEL_ID = "pyannote/speaker-diarization-community-1"
SAMPLE_RATE = 16000


@dataclass
class SpeakerTurn:
    start: float
    end: float
    speaker: str  # "SPEAKER_00", "SPEAKER_01", ...


def load_pipeline(device=DIARIZATION_DEVICE):
    import torch

    # We always pass a decoded waveform, so pyannote's file decoder (torchcodec) is never used;
    # its "not installed correctly" warning on Windows is noise.
    # The warning text starts with a newline, hence the \s*.
    warnings.filterwarnings("ignore", message=r"\s*torchcodec is not installed correctly")
    # Windows without Developer Mode can't make symlinks; the HF cache still works, just uses more disk.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from pyannote.audio import Pipeline

    with log_latency("diarization_load"):
        pipeline, folder = None, _local_copy()
        if folder:
            try:
                pipeline = Pipeline.from_pretrained(folder)
            except Exception:
                logger.warning("The downloaded speaker model is incomplete, downloading it again.")
        if pipeline is None:
            try:
                pipeline = Pipeline.from_pretrained(MODEL_ID, token=HUGGINGFACE_TOKEN)
            except Exception as e:
                raise RuntimeError(_access_hint(e)) from e
    if pipeline is None:
        # from_pretrained returns None (instead of raising) when the model is gated
        raise RuntimeError(
            f"Couldn't load {MODEL_ID}. Accept its terms on huggingface.co and put "
            "a valid HUGGINGFACE_TOKEN in .env."
        )
    _set_step(pipeline, DIARIZATION_STEP)
    if device == "cuda" and torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))
    return pipeline


def _local_copy():
    """The model's folder if it was downloaded before. pyannote would otherwise ask huggingface.co for updates at every start."""
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(MODEL_ID, local_files_only=True)
    except Exception:
        return None


def _set_step(pipeline, step):
    """pyannote only takes the step in the model's own config file, so it is set on the loaded pipeline."""
    windows = getattr(pipeline, "_segmentation", None)
    if windows is None or not getattr(windows, "duration", None):
        logger.warning("Couldn't set DIARIZATION_STEP on this pyannote version; using its default.")
        return
    pipeline.segmentation_step = step
    windows.step = step * windows.duration


def _access_hint(error):
    text = str(error)
    if "fine-grained" in text or "gated" in text:
        return ("Hugging Face token can't open gated models. Edit the token and tick 'Read access to contents of "
                f"all public gated repos you can access' (or use a classic Read token), and accept the terms of {MODEL_ID}.")
    if "401" in text or "Invalid" in text:
        return "Hugging Face token is invalid or expired. Make a new Read token and put it in HUGGINGFACE_TOKEN."
    if "403" in text:
        return f"No access to {MODEL_ID}. Accept its terms on huggingface.co with the account that owns the token."
    return f"Couldn't load {MODEL_ID}: {text.splitlines()[0] if text else type(error).__name__}"


def diarize(pipeline, audio_path, max_speakers=MAX_SPEAKERS, min_speakers=MIN_SPEAKERS):
    """Return the speaker turns of an audio file, in time order."""
    import torch
    from faster_whisper import decode_audio

    # Pass a waveform, not a path: paths need torchcodec + FFmpeg DLLs on Windows.
    audio = decode_audio(audio_path, sampling_rate=SAMPLE_RATE)
    waveform = torch.from_numpy(audio).unsqueeze(0)  # (channel, time)

    with log_latency("diarization"):
        output = pipeline({"waveform": waveform, "sample_rate": SAMPLE_RATE},
                          min_speakers=min(min_speakers, max_speakers), max_speakers=max_speakers)

    return to_turns(output.exclusive_speaker_diarization)


def to_turns(annotation):
    turns = [
        SpeakerTurn(start=segment.start, end=segment.end, speaker=speaker)
        for segment, _, speaker in annotation.itertracks(yield_label=True)
    ]
    return sorted(turns, key=lambda t: t.start)
