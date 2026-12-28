"""
Read scanned lab reports and phone photos of reports (RapidOCR, runs locally on the CPU).

OCR returns separate boxes: "Haemoglobin", "11.2", "g/dL", "13.0 - 17.0". What matters in a lab
report is which value belongs to which test, so the boxes are put back into table rows by position.

The main model reads English and numbers. On a page that seems to have Hindi, a second small model looks at the same boxes, and
its reading is used only where it finds Hindi letters. So English reports are read exactly as without it.
"""

import logging
import math
import re
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from app.core.config import LIGHT_MODE
from app.core.logging import log_latency

logger = logging.getLogger(__name__)

MAX_SIDE = 2600          # phone photos are larger than OCR needs
CHECK_BELOW = 0.90       # rows with a less certain box than this are shown to the doctor as "check"
MIN_SCORE = 0.5          # what the English model is less sure of than this is noise
# The English model turns letters of other scripts into Chinese ones: a sure sign that a page isn't only in English.
UNREADABLE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
HINDI_MODEL = Path(__file__).parent / "ocr_models" / "devanagari_PP-OCRv5_rec_mobile.onnx"
HINDI_LETTER = re.compile(r"[\u0904-\u0939\u0958-\u0961]")  # without digits and vowel signs
HINDI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
HINDI_SCORE = 0.75
# Finding the text on a full-size page needs about 600 MB for a moment. On a small server that step looks
# at a smaller copy; the letters are still read at full size. All 26 rows of the eval scans stay correct.
LIGHT_FIND_SIDE = 960
_one_page_at_a_time = threading.Lock()  # two visitors reading scans at once would need twice the memory
SIDEWAYS_SCORE = 0.75    # reading worse than this may mean the photo is turned


@dataclass
class Row:
    text: str
    score: float  # confidence of the least certain box in the row

    @property
    def check(self):
        return self.score < CHECK_BELOW


def tidy(text):
    """
    Undo OCR slips that can only be one thing. Anything else (like "40.75" for "40 - 75") is left
    for the doctor to see and correct, never guessed.
    """
    text = re.sub(r"(?<=\d)\s*[~\u2013\u2014]\s*(?=\d)", " - ", text)
    text = re.sub(r"\bu[lI1][UI]/", "uIU/", text)
    return re.sub(r"(?<=\d)[.,]\s+(?=\d)", " - ", text)


@lru_cache(maxsize=1)
def _engine():
    from rapidocr import RapidOCR

    small = {"Det.limit_type": "max", "Det.limit_side_len": LIGHT_FIND_SIDE} if LIGHT_MODE else {}
    return RapidOCR(params={"Global.log_level": "error", **small})


@lru_cache(maxsize=1)
def _hindi_engine():
    """Only the part that reads letters; loaded for the first page with Hindi."""
    from rapidocr import LangRec, OCRVersion, RapidOCR

    return RapidOCR(params={"Global.log_level": "error", "Rec.lang_type": LangRec.DEVANAGARI, "Rec.ocr_version": OCRVersion.PPOCRV5,
                            "Rec.model_path": str(HINDI_MODEL)})


def read_page(image):
    """image: a PIL image. Returns (rows of text from top to bottom, the image the right way up)."""
    with _one_page_at_a_time, log_latency("ocr_page"):
        image = _prepare(image)
        boxes = _read(image)
        if _looks_turned(boxes):
            views = [image.rotate(angle, expand=True) for angle in (90, 180, 270)]
            boxes, image = max([(boxes, image), *((_read(v), v) for v in views)], key=lambda pair: _quality(pair[0]))
        return _rows(boxes), image


def _prepare(image):
    from PIL import ImageOps

    image = ImageOps.exif_transpose(image).convert("RGB")  # phones store the rotation in EXIF
    if max(image.size) > MAX_SIDE:
        image.thumbnail((MAX_SIDE, MAX_SIDE))
    return image


def _read(image):
    """[(corners as a 4x2 array, text, score)]"""
    pixels = np.asarray(image)[:, :, ::-1]
    result = _engine()(pixels, use_cls=False, use_rec=True, text_score=0.0)
    if result.boxes is None:
        return []
    boxes = [(np.asarray(b, dtype=float), t.strip(), float(s)) for b, t, s in zip(result.boxes, result.txts, result.scores, strict=True)]
    if any(_maybe_hindi(*box) for box in boxes):
        boxes = _read_hindi(pixels, boxes + _blank_boxes(pixels, boxes))
    return [(box, text, score) for box, text, score in boxes if text and score >= MIN_SCORE]


def _blank_boxes(pixels, boxes):
    """Boxes with text in which the English model saw nothing at all; the library leaves them out of its result."""
    found = _engine()(pixels, use_cls=False, use_rec=False)
    if found.boxes is None:
        return []
    known = np.array([box.mean(axis=0) for box, *_ in boxes])
    return [(np.asarray(b, dtype=float), "", 0.0) for b in found.boxes
            if np.abs(known - np.asarray(b, dtype=float).mean(axis=0)).max(axis=1).min() > 3]


def _maybe_hindi(box, text, score):
    """Signs that the English model met another script: Chinese letters, an unsure word, or "30" in a box as wide as a sentence."""
    return bool(UNREADABLE.search(text)) or (score < 0.7 and sum(c.isalpha() for c in text) >= 3) or _too_wide(box, text, 2.0)


def _too_wide(box, text, factor):
    width, height = _size(box)  # a printed letter is about half as wide as it is high
    return width > factor * height * (len(text) + 1)


def _read_hindi(pixels, boxes):
    """Read the boxes again with the Hindi model, and keep its text where it finds Hindi letters."""
    from rapidocr.utils.process_img import get_rotate_crop_image

    def is_number(box, text, score):
        return score >= 0.9 and not _too_wide(box, text, 1.3) and not re.search(r"[^\d\s.,:/%<>()~-]", text)

    words = [i for i, box in enumerate(boxes) if not is_number(*box)]
    if not words:
        return boxes
    found = _hindi_engine().recognize_txt([get_rotate_crop_image(pixels, boxes[i][0].astype(np.float32)) for i in words])
    boxes = list(boxes)
    for i, text, score in zip(words, found.txts, found.scores, strict=True):
        box, english, english_score = boxes[i]
        if len(HINDI_LETTER.findall(text)) < 2 or score < HINDI_SCORE:
            continue
        text, score = text.strip().translate(HINDI_DIGITS), float(score)
        numbers = re.findall(r"\d+", english)
        if numbers and numbers != re.findall(r"\d+", text) and english_score > 0.6:
            score = min(score, 0.6)  # a dose or a value in this line that the two models read differently: the doctor has to look
        boxes[i] = (box, text, score)
    return boxes


def _size(box):
    width = math.dist(box[0], box[1])
    height = math.dist(box[1], box[2])
    return width, height


def _quality(boxes):
    """Characters read, weighted by confidence. Sideways or upside-down text scores low."""
    return sum(len(text) * score**2 for _, text, score in boxes)


def _looks_turned(boxes):
    if not boxes:
        return True
    tall = sum(1 for box, text, _ in boxes if len(text) > 2 and np.ptp(box[:, 1]) > 1.5 * np.ptp(box[:, 0]))
    return tall > len(boxes) / 2 or float(np.mean([s for *_, s in boxes])) < SIDEWAYS_SCORE


def _rows(boxes):
    """Group boxes on the same printed line, allowing for a page that was scanned at a slight angle."""
    if not boxes:
        return []
    # The tilt of the page: longer boxes show it more reliably, so they count for more.
    tilts = np.array([math.atan2(b[1][1] - b[0][1], b[1][0] - b[0][0]) for b, *_ in boxes])
    weights = np.array([_size(b)[0] for b, *_ in boxes])
    order = np.argsort(tilts)
    middle = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)
    tilt = tilts[order][min(middle, len(tilts) - 1)]
    down = np.array([-math.sin(tilt), math.cos(tilt)])
    across = np.array([math.cos(tilt), math.sin(tilt)])

    items = sorted(
        ((float(b.mean(axis=0) @ down), float(b[0] @ across), _size(b)[1], text, score) for b, text, score in boxes),
        key=lambda item: item[0],
    )
    rows = []
    for item in items:
        if rows and item[0] - np.mean([i[0] for i in rows[-1]]) < 0.5 * min(item[2], np.median([i[2] for i in rows[-1]])):
            rows[-1].append(item)
        else:
            rows.append([item])
    return [Row("  ".join(tidy(i[3]) for i in sorted(row, key=lambda i: i[1])), min(i[4] for i in row)) for row in rows]
