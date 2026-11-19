import logging
import time
from contextlib import contextmanager

from app.core.config import LOG_LEVEL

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
