"""Crash-safe file writes: a reader never sees a half-written file."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator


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
        os.replace(tmp, final)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.remove(tmp)
