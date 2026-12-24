"""Lets blosc2 compress and decompress in several threads at the same time."""

from collections.abc import Generator
from contextlib import contextmanager
import threading

import blosc2

# blosc2's setting to release the GIL is process-wide, and conversions under
# Dask run in several threads of one process: it is put back only when the last
# use of it ends
_releasegil_lock = threading.Lock()
_n_uses_releasing_gil = 0
_gil_was_released = False


@contextmanager
def releasing_gil() -> Generator[None, None, None]:
    """Lets blosc2 compress and decompress without the GIL while any use is running."""
    global _n_uses_releasing_gil, _gil_was_released
    with _releasegil_lock:
        if _n_uses_releasing_gil == 0:
            _gil_was_released = blosc2.set_releasegil(True)
        _n_uses_releasing_gil += 1
    try:
        yield
    finally:
        with _releasegil_lock:
            _n_uses_releasing_gil -= 1
            if _n_uses_releasing_gil == 0:
                blosc2.set_releasegil(_gil_was_released)
