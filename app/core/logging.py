import json
import logging
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from app.core.config import LATENCY_LOG_FILE, LOG_LEVEL

_configured = False


def setup_logging():
    global _configured
    if _configured:
        return
    logging.basicConfig(
        level=LOG_LEVEL,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    )
    _configured = True


@contextmanager
def log_latency(stage, logger=None):
    """Log how long a pipeline stage took. Yields a dict that gets 'seconds' filled in."""
    logger = logger or logging.getLogger("cliniscan.latency")
    timing = {}
    start = time.perf_counter()
    try:
        yield timing
    finally:
        timing["seconds"] = time.perf_counter() - start
        logger.info("stage=%s seconds=%.2f", stage, timing["seconds"])
        _append_latency(stage, timing["seconds"])


def _append_latency(stage, seconds):
    """Keep a JSONL history of stage timings so the System page can show averages."""
    if not LATENCY_LOG_FILE:
        return
    try:
        path = Path(LATENCY_LOG_FILE)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "stage": stage, "seconds": round(seconds, 3)}
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except OSError:
        pass


def read_latencies(limit=2000):
    path = Path(LATENCY_LOG_FILE) if LATENCY_LOG_FILE else None
    if not path or not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
    return [json.loads(line) for line in lines if line.strip()]
