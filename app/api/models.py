"""The heavy models, loaded once per process on first use. Shared by the API and the Streamlit app."""

import logging
import threading

from app.core.config import LIGHT_MODE
from app.services import diarization, rag, redaction, transcription

logger = logging.getLogger(__name__)


class Models:
    def __init__(self):
        self._lock = threading.Lock()
        self._whisper = self._diarizer = self._analyzer = self._embedder = None
        self._diarizer_loaded = self._analyzer_loaded = False
        self.diarizer_error = None
        self._warming = False

    @property
    def ready(self):
        """True once everything a consultation needs is loaded."""
        if LIGHT_MODE:
            return self._analyzer_loaded
        return self._whisper is not None and self._diarizer_loaded and self._analyzer_loaded

    def warm_up(self):
        """Load the consultation models in the background, so the page is usable meanwhile."""
        if self.ready or self._warming:
            return
        self._warming = True
        threading.Thread(target=self._load_all, daemon=True, name="model-warm-up").start()

    def _load_all(self):
        try:
            self.analyzer  # noqa: B018 (reading it loads it)
            if not LIGHT_MODE:  # the light version has no speech models
                self.whisper, self.diarizer  # noqa: B018
        except Exception:
            logger.exception("Loading the models failed; it will be tried again with the next recording.")
        finally:
            self._warming = False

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
                except Exception as e:
                    self.diarizer_error = str(e)
                    logger.warning("Diarization unavailable.", exc_info=True)
                self._diarizer_loaded = True
            return self._diarizer

    @property
    def analyzer(self):
        with self._lock:
            if not self._analyzer_loaded:  # load_analyzer returns None without spaCy; don't retry every call
                self._analyzer = redaction.load_analyzer()
                self._analyzer_loaded = True
            return self._analyzer

    @property
    def embedder(self):
        with self._lock:
            if self._embedder is None:
                self._embedder = rag.OnnxEmbedder() if LIGHT_MODE else rag.Embedder()
            return self._embedder


models = Models()
