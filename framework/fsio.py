"""Crash-safe file writes: a reader never sees a half-written file."""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Iterator

_REPLACE_ATTEMPTS = 6


def replace(src: str, dst: str) -> None:
    """``os.replace``, retried briefly on ``PermissionError``.

    Windows refuses to replace a file that another process (a snapshot, an
    indexer, antivirus) has open at that moment.
    """
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == _REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(0.05 * 2**attempt)


@contextlib.contextmanager
def atomic_path(path: str | os.PathLike[str]) -> Iterator[str]:
    """Yield a temporary sibling of *path*; rename it over *path* if the block succeeds.

    The temporary name keeps the extension (``np.savez`` appends one otherwise)
    and contains ``.tmp``, which snapshots skip.
    """
    final = os.fspath(path)
    tmp = f"{final}.tmp{os.path.splitext(final)[1]}"
    try:
        yield tmp
        replace(tmp, final)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.remove(tmp)
