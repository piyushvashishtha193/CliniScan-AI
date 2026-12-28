"""
Q&A over a patient's lab reports.

PDF or photo -> pages (OCR for scans) -> line chunks -> embeddings -> one FAISS index per patient,
so a question can only ever retrieve that patient's reports.
"""

import io
import logging
import re
import threading
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated

import numpy as np
from pydantic import BaseModel, StringConstraints, ValidationError

from app.core.config import EMBEDDING_MODEL, MAX_REPORT_PAGES
from app.core.logging import log_latency
from app.db import repository
from app.db.database import index_file
from app.services import llm, notes, ocr, redaction
from app.services.romanize import romanize

logger = logging.getLogger(__name__)

CHUNK_CHARS = 600
CHUNK_OVERLAP_LINES = 2
TOP_K = 5
MIN_PAGE_CHARS = 30  # less text than this on a page = probably a scan


IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}


# ---------- File -> pages -> chunks ----------
class ReportError(ValueError):
    """Why a file can't be used and what to do instead, in words for the person who added it."""


@dataclass
class Page:
    number: int
    text: str
    scanned: bool = False
    check: list = field(default_factory=list)  # rows OCR was unsure about
    image: bytes = None                        # the page as a JPEG, to compare a scan with its text
    not_english: bool = False                  # parts are in a script OCR can't read (not English or Hindi)


_one_scan_at_a_time = threading.Lock()  # two visitors reading scans at once would need twice the memory


@contextmanager
def _scan_turn(on_wait=None):
    """Wait until no other scan is being read. on_wait is called once if there is one."""
    if not _one_scan_at_a_time.acquire(blocking=False):
        if on_wait:
            on_wait()
        _one_scan_at_a_time.acquire()
    try:
        yield
    finally:
        _one_scan_at_a_time.release()


def read_report(path, on_wait=None):
    """
    Read a PDF, or a photo/scan as an image. Pages without real text go through OCR, one report at a time.
    Raises ReportError if the file can't be used.
    """
    pages = _read_picture(path, on_wait) if Path(path).suffix.lower() in IMAGE_TYPES else _read_pdf(path, on_wait)
    if not any(p.text.strip() for p in pages):
        raise ReportError("No text was found in this report. Take a clear photo of it in good light, from straight above.")
    return pages


def _read_picture(path, on_wait):
    from PIL import Image

    with _scan_turn(on_wait):
        try:
            with Image.open(path) as image:
                image = ocr.prepare(image)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as e:  # what PIL raises for a broken file
            raise ReportError("This picture can't be opened. Save it as JPG or PNG, or take a new photo.") from e
        return [_scanned_page(1, image)]


def _read_pdf(path, on_wait):
    import pdfplumber
    from pdfplumber.utils.exceptions import PdfminerException

    try:
        with pdfplumber.open(path) as pdf:
            if MAX_REPORT_PAGES and len(pdf.pages) > MAX_REPORT_PAGES:
                raise ReportError(f"This PDF has {len(pdf.pages)} pages, and only {MAX_REPORT_PAGES} can be read here. "
                                  "Save the pages you need as a new PDF and add that.")
            texts = [page.extract_text() or "" for page in pdf.pages]
            scans = [_is_scan(page, text) for page, text in zip(pdf.pages, texts, strict=True)]
            with _scan_turn(on_wait) if any(scans) else nullcontext():
                return [_scanned_page(number, _picture_of(page)) if scan else Page(number, _one_script(text))
                        for number, (page, text, scan) in enumerate(zip(pdf.pages, texts, scans, strict=True), start=1)]
    except PdfminerException as e:
        if "password" in repr(e).lower():
            raise ReportError("This PDF is locked with a password. Save a copy without the password and add that.") from e
        raise ReportError("This file is damaged or isn't a real PDF. Save it again as a PDF, or add a photo of the report.") from e


def _picture_of(page):
    resolution = min(200, ocr.MAX_SIDE * 72 / max(page.width, page.height))  # A4 at 200; a poster-sized page isn't drawn larger than OCR needs
    return page.to_image(resolution=resolution).original.convert("RGB")


def _one_script(text):
    """
    Hindi reports become Roman Hinglish, like the transcripts: names are then masked by the same
    rules, and a question typed in Hinglish finds them. "(cid:29)" is what a PDF gives for a letter
    shape it can't name; the letters themselves are still there.
    """
    return romanize(re.sub(r"\(cid:\d+\)", "", text))


def _is_scan(page, text):
    """No text, or only a stamp like "Scanned with CamScanner" on top of a page-sized picture."""
    if len(text.strip()) < MIN_PAGE_CHARS:
        return True
    picture = sum(abs(i["x1"] - i["x0"]) * abs(i["bottom"] - i["top"]) for i in page.images)
    return len(text.strip()) < 200 and picture > 0.5 * float(page.width) * float(page.height)


def _scanned_page(number, image):
    rows, image = ocr.read_page(image)
    not_english = any(ocr.UNREADABLE.search(r.text) for r in rows)
    return Page(number, "\n".join(r.text for r in rows), scanned=True, check=[r.text for r in rows if r.check],
                image=_jpeg(image), not_english=not_english)


def _jpeg(image):
    """Large enough to compare. The page stays in memory until the scan is saved, and as a full picture it takes about 12 MB."""
    image.thumbnail((1400, 2000))
    data = io.BytesIO()
    image.save(data, "JPEG", quality=82)
    return data.getvalue()


def chunk_pages(pages, max_chars=CHUNK_CHARS, overlap_lines=CHUNK_OVERLAP_LINES):
    """Chunks of whole lines: lab reports are one test per line, so never split a value from its name."""
    chunks = []
    for page in pages:
        lines = [line.strip() for line in page.text.splitlines() if line.strip()]
        current = []
        for line in lines:
            if current and sum(len(x) + 1 for x in current) + len(line) > max_chars:
                chunks.append((page.number, "\n".join(current)))
                current = current[-overlap_lines:] if overlap_lines else []
            current.append(line)
        if current:
            chunks.append((page.number, "\n".join(current)))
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
                try:
                    self._model = SentenceTransformer(self.model_name, device="cpu", local_files_only=True)
                except Exception:  # not downloaded yet
                    self._model = SentenceTransformer(self.model_name, device="cpu")
        vectors = self._model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype="float32")


class OnnxEmbedder:
    """
    bge-small through onnxruntime, for LIGHT_MODE: no torch, so it fits a small server.
    The int8 file is 34 MB instead of 133 MB and found the right lines for all 25 questions of
    eval/rag_eval.py, like the full model. The version is fixed, so the file can't change under us.
    """

    REPO, FILE = "Xenova/bge-small-en-v1.5", "onnx/model_int8.onnx"
    REVISION = "ea104dacec62c0de699686887e3f920caeb4f3e3"
    BATCH = 16

    def __init__(self):
        self._session = self._tokenizer = None

    def _load(self):
        import onnxruntime
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        with log_latency("embedding_load"):
            def file(name):
                try:
                    return hf_hub_download(self.REPO, name, revision=self.REVISION, local_files_only=True)
                except Exception:  # not downloaded yet
                    return hf_hub_download(self.REPO, name, revision=self.REVISION)

            tokenizer = Tokenizer.from_file(file("tokenizer.json"))
            tokenizer.enable_truncation(512)
            tokenizer.enable_padding()
            options = onnxruntime.SessionOptions()
            options.enable_cpu_mem_arena = False  # give memory back after each call
            options.intra_op_num_threads = 2
            self._session = onnxruntime.InferenceSession(file(self.FILE), options, providers=["CPUExecutionProvider"])
            self._tokenizer = tokenizer

    def encode(self, texts):
        if self._session is None:
            self._load()
        texts, wanted, out = list(texts), {i.name for i in self._session.get_inputs()}, []
        for start in range(0, len(texts), self.BATCH):
            batch = self._tokenizer.encode_batch(texts[start:start + self.BATCH])
            inputs = {"input_ids": [e.ids for e in batch], "attention_mask": [e.attention_mask for e in batch],
                      "token_type_ids": [e.type_ids for e in batch]}
            hidden = self._session.run(None, {k: np.asarray(v, dtype="int64") for k, v in inputs.items() if k in wanted})[0]
            out.append(hidden[:, 0])  # bge uses the first token as the meaning of the whole text
        vectors = np.concatenate(out).astype("float32")
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _load_index(patient_id, dim, index_dir=None):
    import faiss

    path = index_file(patient_id, index_dir)
    if path.exists():
        return faiss.read_index(str(path))
    # Inner product on normalised vectors = cosine similarity. IDMap keeps our chunk ids.
    return faiss.IndexIDMap(faiss.IndexFlatIP(dim))


def ingest_report(patient_id, path, filename, embedder, db_path=None, index_dir=None):
    """Read, store and index one report in a single step (API). Returns (report_id, chunk count, pages)."""
    pages = read_report(path)
    report_id, n = add_pages(patient_id, pages, filename, embedder, db_path=db_path, index_dir=index_dir)
    return report_id, n, pages


def add_pages(patient_id, pages, filename, embedder, db_path=None, index_dir=None):
    """Store and index pages that are already read (and, for scans, checked). Returns (report_id, chunk count)."""
    import faiss

    # A Hindi scan is shown to the doctor in Hindi letters, like the picture; it is stored in Roman, like everything else
    chunks = chunk_pages([replace(p, text=_one_script(p.text)) for p in pages])
    if not chunks:
        raise ReportError("There is no text to save. Type in the values, or don't save this report.")
    with log_latency("rag_ingest"):
        # Embed first: if that fails, no half-added report is left in the database.
        vectors = embedder.encode([text for _, text in chunks])
        report_id, chunk_ids = repository.add_report(patient_id, filename, len(pages), chunks,
                                                     scanned=sum(p.scanned for p in pages), db_path=db_path)

        index = _load_index(patient_id, vectors.shape[1], index_dir)
        index.add_with_ids(vectors, np.asarray(chunk_ids, dtype="int64"))
        path = index_file(patient_id, index_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(path))
    return report_id, len(chunks)


def remove_report(patient_id, report_id, db_path=None, index_dir=None):
    """Delete a report from the database and its chunks from the patient's index."""
    import faiss

    chunk_ids = repository.delete_report(report_id, db_path=db_path)
    path = index_file(patient_id, index_dir)
    if chunk_ids and path.exists():
        index = faiss.read_index(str(path))
        index.remove_ids(np.asarray(chunk_ids, dtype="int64"))
        faiss.write_index(index, str(path))


def retrieve(patient_id, question, embedder, k=TOP_K, db_path=None, index_dir=None):
    """Top chunks from this patient's reports. Exact word matches get a small boost (helps with HbA1c, TSH...)."""
    path = index_file(patient_id, index_dir)
    if not path.exists():
        return []
    import faiss

    index = faiss.read_index(str(path))
    if index.ntotal == 0:  # every report was deleted
        return []
    question = romanize(question)
    query = embedder.encode([question])
    scores, ids = index.search(query, min(max(k * 3, 10), index.ntotal))

    chunks = {c["id"]: c for c in repository.get_chunks(patient_id, db_path=db_path)}
    dates = {}  # the date is printed once at the top, but every excerpt needs it
    for c in chunks.values():
        dates[c["report_id"]] = dates.get(c["report_id"]) or report_date(c["text"])
    q_words = _words(question)
    hits = []
    for score, chunk_id in zip(scores[0], ids[0], strict=True):
        chunk = chunks.get(int(chunk_id))
        if chunk is None:
            continue
        overlap = len(q_words & _words(chunk["text"])) / max(len(q_words), 1)
        dated = dates[chunk["report_id"]] or f"not printed, added {chunk['uploaded_at'][:10]}"
        hits.append({**chunk, "dated": dated, "score": float(score) + 0.2 * overlap})
    hits.sort(key=lambda h: h["score"], reverse=True)
    return hits[:k]


REPORT_DATE = re.compile(
    r"(?:collected|collection|sample|received|reported|report|registered|date|dinaank|taarikh)[^\n\d]{0,25}"
    r"(\d{1,2}[\s./-]*[a-z]{3,9}[\s./,-]*\d{2,4}|\d{1,2}[./-]\d{1,2}[./-]\d{2,4})\b", re.IGNORECASE)


def report_date(text):
    """The date printed on the report ("Collected : 12 Nov 2026"), as printed, or None."""
    match = REPORT_DATE.search(text)
    return " ".join(match.group(1).split()) if match else None


def _words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2}


# ---------- Answering ----------
class _LLMAnswer(BaseModel):
    answer: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    citations: list[int] = []


@dataclass
class Answer:
    text: str
    sources: list  # chunks that were cited: filename, page, text
    sent: str = ""  # what the LLM got: the masked question and the lines that were found
    masked: dict = field(default_factory=dict)  # how many identifiers of each kind were hidden


ANSWER_PROMPT = """You answer a doctor's question about ONE patient's lab reports.

Use ONLY the numbered report excerpts below. Quote values with their units and
reference ranges when given. If the excerpts don't contain the answer, say
"Not found in the uploaded reports." Do not guess or use outside knowledge
about the patient. If a test appears in more than one report, give the newest value
first and mention the older ones with their dates.
Cite the excerpts you used by number.
Keep placeholders like <PERSON_1> exactly as they are.

Reply with JSON only: {{"answer": "...", "citations": [1, 2]}}

Excerpts:
{excerpts}

Question: {question}
"""


def answer_question(patient_id, question, embedder, provider=None, known_names=(), analyzer=None,
                    db_path=None, index_dir=None):
    hits = retrieve(patient_id, question, embedder, db_path=db_path, index_dir=index_dir)
    if not hits:
        return Answer("No reports uploaded for this patient yet.", [])

    # The question and the excerpts are masked together, so a name gets the same tag in both.
    # File names are not sent at all: they often contain the patient's name.
    redactor = redaction.Redactor(analyzer, known_names=known_names)
    masked_question, *redacted = redactor.redact_many([romanize(question)] + [h["text"] for h in hits])
    report_no = {rid: n for n, rid in enumerate(dict.fromkeys(h["report_id"] for h in hits), 1)}
    excerpts = "\n\n".join(
        f"[{i}] (report {report_no[h['report_id']]}, date {h['dated']}, page {h['page']})\n{text}"
        for i, (h, text) in enumerate(zip(hits, redacted, strict=True), 1)
    )
    reply = llm.generate(
        ANSWER_PROMPT.format(excerpts=excerpts, question=masked_question),
        stage="llm_rag", json_mode=True, schema=_LLMAnswer, provider=provider,
    )
    try:
        parsed = _LLMAnswer.model_validate_json(notes._strip_fences(reply))
    except ValidationError as e:
        logger.error("The answer about a report isn't valid: %s", e)
        raise llm.AIError from e

    redaction_ = redactor.result("")
    sources = [hits[i - 1] for i in dict.fromkeys(parsed.citations) if 1 <= i <= len(hits)]
    return Answer(redaction_.restore(parsed.answer), sources, f"Question: {masked_question}\n\n{excerpts}", redaction_.counts)
