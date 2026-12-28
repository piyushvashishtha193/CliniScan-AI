"""
Runs inside the container, to see that the image works and not only that it builds:

    docker run --rm -i -e WHISPER_MODEL_SIZE=base cliniscan python - < docker/smoke_test.py

No keys needed: no LLM call, and the speaker model (which needs a Hugging Face token) is only imported.
"""

from pathlib import Path

from pyannote.audio import Pipeline  # noqa: F401

from app.db.demo import THROAT
from app.schemas.soap import SOAPNote
from app.services import export, rag, redaction, transcription

heard = transcription.transcribe(transcription.load_model(), "samples/demo_consultation.wav", language="en")
print("Whisper:", heard.text[:120])
assert sum(word in heard.text.lower() for word in ("three days", "toilet", "stomach", "watery", "blood")) >= 3

[page] = rag.read_report(Path("samples/sample_lab_report_scan.pdf"))
print("Scan:", str(page)[:200])
assert "HbA1c" in str(page) and "7.8" in str(page)

[page] = rag.read_report(Path("samples/sample_lab_report_hindi_scan.pdf"))
print("Hindi scan:", page.text[:200])
assert "शुगर" in page.text and "142" in page.text

masked = redaction.Redactor(redaction.load_analyzer()).redact("Mera naam Sunita Sharma hai, main Jaipur se hoon, number 9829045127")
print("Masking:", masked)
assert not any(secret in masked for secret in ("Sunita", "Sharma", "Jaipur", "98290"))

note = SOAPNote.model_validate(THROAT["note"]).model_dump()
assert rag.Embedder().encode(["HbA1c"]).shape == (1, 384)
assert bytes(export.note_pdf(note, {"name": "Test", "age": 1, "sex": "F"}, "1 Jan", reviewed=False)).startswith(b"%PDF")
print("Search model and PDF: ok")
