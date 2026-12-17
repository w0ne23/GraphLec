"""Per-request storage overrides for concurrent evaluation of independent graphs."""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path


_level = ContextVar("graphlec_level_dir", default=None)


@contextmanager
def for_level(folder: Path):
    token = _level.set(folder)
    try:
        yield
    finally:
        _level.reset(token)


def index(name):
    folder = _level.get()
    return folder / name if folder is not None else None


def lecture(name):
    folder = _level.get()
    return folder.parent.parent / name if folder is not None else None
