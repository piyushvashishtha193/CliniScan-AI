"""
Q&A over a patient's lab reports.

PDF -> pages -> line chunks -> embeddings -> one FAISS index per patient,
so a question can only ever retrieve that patient's reports.
"""

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ValidationError

from app.core.config import EMBEDDING_MODEL, INDEX_DIR
from app.core.logging import log_latency
from app.db import repository
from app.services import llm, redaction

logger = logging.getLogger(__name__)

CHUNK_CHARS = 600
CHUNK_OVERLAP_LINES = 2
TOP_K = 5
MIN_PAGE_CHARS = 30  # less text than this on a page = probably a scan


# ---------- PDF -> pages -> chunks ----------
def extract_pages(pdf_path):
    """Return [(page_number, text)]. Scanned pages go through OCR when available."""
    import pdfplumber

    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if len(text.strip()) < MIN_PAGE_CHARS:
                text = _ocr_page(page) or text
            pages.append((i, text))
    return pages


def _ocr_page(page):
    try:
        import easyocr
    except ImportError:
        logger.info("Page %s looks scanned but EasyOCR isn't installed; skipping OCR.", page.page_number)
        return ""
    reader = _ocr_reader(easyocr)
    image = np.array(page.to_image(resolution=200).original)
    return "\n".join(reader.readtext(image, detail=0, paragraph=True))


_reader = None


def _ocr_reader(easyocr):
    global _reader
    if _reader is None:
        _reader = easyocr.Reader(["en"], gpu=False)
    return _reader


def chunk_pages(pages, max_chars=CHUNK_CHARS, overlap_lines=CHUNK_OVERLAP_LINES):
    """Chunks of whole lines: lab reports are one test per line, so never split a value from its name."""
    chunks = []
    for page_no, text in pages:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        current = []
        for line in lines:
            if current and sum(len(x) + 1 for x in current) + len(line) > max_chars:
                chunks.append((page_no, "\n".join(current)))
                current = current[-overlap_lines:] if overlap_lines else []
            current.append(line)
        if current:
            chunks.append((page_no, "\n".join(current)))
    return chunks


# ---------- Embeddings + FAISS ----------
class Embedder:
    """Sentence-transformers model, loaded on first use."""

    def __init__(self, model_name=EMBEDDING_MODEL):
        self.model_name = model_name
        self._model = None

    def encode(self, texts):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            with log_latency("embedding_load"):
                self._model = SentenceTransformer(self.model_name, device="cpu")
        vectors = self._model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype="float32")


def _index_path(patient_id, index_dir=None):
    return Path(index_dir or INDEX_DIR) / f"patient_{patient_id}.faiss"


def _load_index(patient_id, dim, index_dir=None):
    import faiss

    path = _index_path(patient_id, index_dir)
    if path.exists():
        return faiss.read_index(str(path))
    # Inner product on normalised vectors = cosine similarity. IDMap keeps our chunk ids.
    return faiss.IndexIDMap(faiss.IndexFlatIP(dim))


def ingest_report(patient_id, pdf_path, filename, embedder, db_path=None, index_dir=None):
    """Extract, chunk, store and index one PDF. Returns (report_id, chunk count)."""
    import faiss

    with log_latency("rag_ingest"):
        pages = extract_pages(pdf_path)
        chunks = chunk_pages(pages)
        if not chunks:
            raise ValueError("No text found in this PDF (scanned pages need EasyOCR installed).")

        report_id, chunk_ids = repository.add_report(patient_id, filename, len(pages), chunks, db_path=db_path)
        vectors = embedder.encode([text for _, text in chunks])

        index = _load_index(patient_id, vectors.shape[1], index_dir)
        index.add_with_ids(vectors, np.asarray(chunk_ids, dtype="int64"))
        path = _index_path(patient_id, index_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(path))
    return report_id, len(chunks)


def remove_report(patient_id, report_id, db_path=None, index_dir=None):
    """Delete a report from the database and its chunks from the patient's index."""
    import faiss

    chunk_ids = repository.delete_report(report_id, db_path=db_path)
    path = _index_path(patient_id, index_dir)
    if chunk_ids and path.exists():
        index = faiss.read_index(str(path))
        index.remove_ids(np.asarray(chunk_ids, dtype="int64"))
        faiss.write_index(index, str(path))


def retrieve(patient_id, question, embedder, k=TOP_K, db_path=None, index_dir=None):
    """Top chunks from this patient's reports. Exact word matches get a small boost (helps with HbA1c, TSH...)."""
    path = _index_path(patient_id, index_dir)
    if not path.exists():
        return []
    import faiss

    index = faiss.read_index(str(path))
    query = embedder.encode([question])
    scores, ids = index.search(query, min(max(k * 3, 10), index.ntotal))

    chunks = {c["id"]: c for c in repository.get_chunks(patient_id, db_path=db_path)}
    q_words = _words(question)
    hits = []
    for score, chunk_id in zip(scores[0], ids[0], strict=True):
        chunk = chunks.get(int(chunk_id))
        if chunk is None:
            continue
        overlap = len(q_words & _words(chunk["text"])) / max(len(q_words), 1)
        hits.append({**chunk, "score": float(score) + 0.2 * overlap})
    hits.sort(key=lambda h: h["score"], reverse=True)
    return hits[:k]


def _words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2}


# ---------- Answering ----------
class _LLMAnswer(BaseModel):
    answer: str
    citations: list[int] = []


@dataclass
class Answer:
    text: str
    sources: list  # chunks that were cited: filename, page, text


ANSWER_PROMPT = """You answer a doctor's question about ONE patient's lab reports.

Use ONLY the numbered report excerpts below. Quote values with their units and
reference ranges when given. If the excerpts don't contain the answer, say
"Not found in the uploaded reports." Do not guess or use outside knowledge
about the patient. Cite the excerpts you used by number.
Keep placeholders like <PERSON_1> exactly as they are.

Reply with JSON only: {{"answer": "...", "citations": [1, 2]}}

Excerpts:
{excerpts}

Question: {question}
"""


def answer_question(patient_id, question, embedder, provider=None, known_names=(), db_path=None, index_dir=None):
    hits = retrieve(patient_id, question, embedder, db_path=db_path, index_dir=index_dir)
    if not hits:
        return Answer("No reports uploaded for this patient yet.", [])

    redactor = redaction.Redactor(known_names=known_names)
    # The question is masked together with the excerpts so both share the same tags.
    # File names stay out of the prompt: they often contain the patient's name.
    masked_question, *redacted = redactor.redact_many([question, *(h["text"] for h in hits)])
    excerpts = "\n\n".join(
        f"[{i}] (page {h['page']})\n{text}" for i, (h, text) in enumerate(zip(hits, redacted, strict=True), 1)
    )
    reply = llm.generate(
        ANSWER_PROMPT.format(excerpts=excerpts, question=masked_question),
        stage="llm_rag", json_mode=True, schema=_LLMAnswer, provider=provider,
    )
    try:
        parsed = _LLMAnswer.model_validate_json(reply.strip().removeprefix("```json").removesuffix("```"))
    except ValidationError:
        try:
            parsed = _LLMAnswer(answer=json.loads(reply).get("answer", reply))
        except Exception:
            parsed = _LLMAnswer(answer=reply)

    restored = redactor.result("").restore(parsed.answer)
    sources = [hits[i - 1] for i in dict.fromkeys(parsed.citations) if 1 <= i <= len(hits)]
    return Answer(restored, sources)
