"""Connect a client to TMInterface, with a bounded and configurable wait.

The game answers a registration only from its own loop, which can stall for
longer than 15 s on a loaded machine or while it loads (issue #752).  A request
that is never answered, or is refused because the game still has an older client
registered, is made again.
"""

from __future__ import annotations

import logging
import math
import os
import struct
import time
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

#: Wall-clock seconds for a connection, over all attempts.  Override with the
#: environment variable ``TMNF_CONNECT_TIMEOUT_S``.
CONNECT_TIMEOUT_S = 120.0
CONNECT_TIMEOUT_ENV = "TMNF_CONNECT_TIMEOUT_S"
#: An attempt the game has not answered after this long is made again.
_ATTEMPT_S = 15.0
#: Answered, but no on_registered this long after: the game refused the client.
_REFUSED_S = 5.0
_RETRY_PAUSE_S = 1.0


def connect_timeout_s() -> float:
    """``TMNF_CONNECT_TIMEOUT_S``, or :data:`CONNECT_TIMEOUT_S` if unset."""
    raw = os.environ.get(CONNECT_TIMEOUT_ENV)
    if not raw:
        return CONNECT_TIMEOUT_S
    value = float(raw)
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{CONNECT_TIMEOUT_ENV} must be a number of seconds above 0, got {raw!r}")
    return value


def connect(
    client: Any,
    wait_registered: Callable[[float], bool],
    make_iface: Callable[[], Any],
    timeout_s: float,
    log_level: int = logging.INFO,
) -> Any:
    """Register *client* and return the TMInterface that it is registered on.

    *wait_registered* blocks for up to the given seconds and says whether the
    client's ``on_registered`` has run.  Raises RuntimeError after *timeout_s*.
    """
    start = time.monotonic()
    deadline = start + timeout_s
    logger.log(log_level, "Waiting up to %g s for TMInterface...", timeout_s)
    iface = None
    attempts = 0
    attempt_start = 0.0
    answered_at: float | None = None
    problem = "no answer from the game"
    while True:
        now = time.monotonic()
        if iface is None:
            attempts += 1
            attempt_start, answered_at = now, None
            iface = make_iface()
            iface.register(client)
        if wait_registered(max(0.0, min(1.0, deadline - now))):
            logger.log(
                log_level,
                "Connected to TMInterface after %.1f s (attempt %d).",
                time.monotonic() - start,
                attempts,
            )
            return iface
        now = time.monotonic()
        if answered_at is None and iface.registered is True:
            answered_at = now
        refused = answered_at is not None and now - answered_at >= _REFUSED_S
        unanswered = answered_at is None and now - attempt_start >= _ATTEMPT_S
        if refused:
            problem = "the game did not accept the client (is another one connected?)"
        elif unanswered:
            problem = "no answer from the game"
        if now >= deadline:
            _abandon(iface)
            raise RuntimeError(
                f"TMInterface did not connect within {timeout_s:g} s ({attempts} attempt(s), {problem}): "
                f"is the game running and responding?  {CONNECT_TIMEOUT_ENV} sets the wait."
            )
        if refused or unanswered:
            logger.warning("TMInterface connection attempt %d failed (%s); trying again.", attempts, problem)
            _abandon(iface)
            iface = None
            time.sleep(_RETRY_PAUSE_S)


def release(iface: Any) -> None:
    """Deregister *iface*, after its message thread has stopped.

    While the thread runs, its answer to a game call (a race step, say) can
    overwrite the request, and the game then keeps the old client and misses the
    next one.
    """
    iface.running = False
    thread = getattr(iface, "thread", None)
    if thread is not None:
        thread.join(timeout=1.0)
    iface.close()


class _Answered:
    """Stands in for the shared memory of an abandoned, unanswered interface.

    Its thread spins in the library's wait for an answer; this one lets it
    finish without touching what the next attempt reads.
    """

    def read(self, size: int) -> bytes:
        return struct.pack("i", 0xFF01)[:size].ljust(size, b"\0")  # S_RESPONSE

    def seek(self, _position: int) -> None:
        pass

    def tell(self) -> int:
        return 0

    def write(self, _data: bytes) -> None:
        pass


def _abandon(iface: Any) -> None:
    """Drop an interface, ending its message thread."""
    try:
        if iface.registered is not True:
            iface.mfile = _Answered()
        release(iface)
    except Exception:
        logger.debug("Closing an abandoned TMInterface failed", exc_info=True)
