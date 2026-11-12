"""Logging helpers."""

from contextlib import contextmanager
import logging
from pathlib import Path
from typing import Iterator


#: Logging level of each verbosity (0 to 4).
VERBOSITY_LEVELS = {0: logging.ERROR, 1: logging.WARNING, 2: logging.INFO, 3: logging.DEBUG,
                    4: logging.DEBUG}


@contextmanager
def log_to_file(path: Path, verbosity: int = 1) -> Iterator[None]:
    """
    Send log messages to a file while the context is open.

    Parameters
    ----------
    path : Path
        Log file (overwritten).
    verbosity : int
        0 (errors) to 4 (debug). Defaults to 1 (warnings and errors).
    """
    level = VERBOSITY_LEVELS.get(verbosity, logging.WARNING)
    handler = logging.FileHandler(path, mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    handler.setLevel(level)
    root = logging.getLogger()
    previous_level = root.level
    root.addHandler(handler)
    root.setLevel(min(level, previous_level) if previous_level else level)
    try:
        yield
    finally:
        root.removeHandler(handler)
        handler.close()
        root.setLevel(previous_level)
