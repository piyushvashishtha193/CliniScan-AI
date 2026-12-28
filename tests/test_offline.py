"""In local mode the app should not contact anyone: models on this computer are loaded without asking online first."""

import os
import sys
from types import SimpleNamespace

from app.core import config  # noqa: F401  (sets the switches below)
from app.services import rag, transcription


def test_usage_statistics_are_off():
    assert os.environ["PYANNOTE_METRICS_ENABLED"] == "false"
    assert os.environ["TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS"] == ""


def test_whisper_is_loaded_from_this_computer_when_it_is_there(monkeypatch):
    loaded = []

    def download_model(size, local_files_only=False):
        assert local_files_only
        if size == "missing":
            raise FileNotFoundError
        return f"/models/{size}"

    fake = SimpleNamespace(WhisperModel=lambda model, **k: loaded.append(model), download_model=download_model)
    monkeypatch.setitem(sys.modules, "faster_whisper", fake)
    transcription.load_model("small", device="cpu")
    transcription.load_model("missing", device="cpu")  # the first time it has to be downloaded
    assert loaded == ["/models/small", "missing"]


def test_search_model_goes_online_only_if_it_is_missing(monkeypatch):
    calls = []

    def model(name, device, local_files_only=False):
        calls.append(local_files_only)
        if local_files_only:
            raise OSError("not downloaded yet")
        return SimpleNamespace(encode=lambda texts, **k: [[1.0, 0.0]] * len(texts))

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=model))
    assert rag.Embedder("some/model").encode(["a", "b"]).shape == (2, 2)
    assert calls == [True, False]
