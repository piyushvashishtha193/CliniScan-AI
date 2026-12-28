"""
Keep memory low on a small server.

On Linux the C library keeps memory that Python has already freed, in one pool for each thread. After a few scans the public demo
stayed at about 900 MB, while its server may give it only 690 MB. Windows and macOS don't need this, so there it does nothing.
"""

import ctypes
import gc
import sys

M_ARENA_MAX = -8  # from malloc.h


def _libc():
    try:
        return ctypes.CDLL("libc.so.6") if sys.platform == "linux" else None
    except OSError:  # a Linux with another C library
        return None


def use_one_pool():
    """Call once at the start, before the threads do their work."""
    libc = _libc()
    if libc is not None:
        libc.mallopt(M_ARENA_MAX, 1)


def give_back():
    """Return freed memory to the system, after a step that needed a lot of it."""
    libc = _libc()
    if libc is not None:
        gc.collect()
        libc.malloc_trim(0)
