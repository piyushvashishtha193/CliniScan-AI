"""Models shared by API requests, loaded once on first use."""

import logging
import threading

from app.services import diarization, rag, redaction, transcription

logger = logging.getLogger(__name__)


class Models:
    def __init__(self):
        self._lock = threading.Lock()
        self._whisper = self._diarizer = self._analyzer = self._embedder = None
        self._diarizer_loaded = False

    @property
    def whisper(self):
        with self._lock:
            if self._whisper is None:
                self._whisper = transcription.load_model()
            return self._whisper

    @property
    def diarizer(self):
        """None if pyannote can't load (no token): the pipeline then skips speaker labels."""
        with self._lock:
            if not self._diarizer_loaded:
                try:
                    self._diarizer = diarization.load_pipeline()
                except Exception:
                    logger.warning("Diarization unavailable.", exc_info=True)
                self._diarizer_loaded = True
            return self._diarizer

    @property
    def analyzer(self):
        with self._lock:
            if self._analyzer is None:
                self._analyzer = redaction.load_analyzer()
            return self._analyzer

    @property
    def embedder(self):
        with self._lock:
            if self._embedder is None:
                self._embedder = rag.Embedder()
            return self._embedder


models = Models()
