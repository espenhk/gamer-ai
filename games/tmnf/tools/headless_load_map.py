"""Load a track through TMInterface and wait until the race is running.

Used by ``scripts/tmnf_headless/run.sh`` before training starts, because
nobody is there to pick the track in the menus.  The race counts as running
once its clock has advanced; otherwise this exits non-zero within ``--timeout``
seconds and names the stage that failed (:data:`STAGES`).

The ``map`` command is ignored while the menus are still loading, so it is sent
again, but never once the map is loaded: that would start the load over, and on
a loaded machine the map intro then never ends (issue #752).  While the map
intro shows, the file ``--intro-flag`` exists, and ``run.sh`` presses Return
to end it.
"""

from __future__ import annotations

import argparse
import ctypes
import logging
import pathlib
import sys
import threading
import time
from typing import Any

from tminterface.client import Client
from tminterface.interface import TMInterface

from games.tmnf.clients.connect import connect

logger = logging.getLogger(__name__)

#: Where a load can stop, in order, with what is missing at that point.
STAGES = {
    "server": "the game did not start TMInterface",
    "connect": "TMInterface did not accept a client",
    "menu": "the map did not load",
    "intro": "the map loaded but the race did not start",
    "countdown": "the race started but its clock did not advance",
}

#: The map command is sent again this long after the first one if the map is
#: not loaded, then after twice as long, and so on, so that a slow load is not
#: restarted for ever.
_RESEND_S = 30.0
#: How long one registration is kept while no race step arrives.
_POLL_S = 3.0
#: Time the game gets to drop this client before the command connects its own:
#: it gives a client that does not answer 2 s.
_RELEASE_S = 3.0
#: Race time that must pass before the race counts as running.
_RUNNING_MS = 1000
_SERVER = "TMInterface0"
_FILE_MAP_ALL_ACCESS = 0xF001F


class _LoadMapClient(Client):
    def __init__(self, map_name: str, draw: str, send_map: bool, map_sent_before: bool) -> None:
        super().__init__()
        self.command = f'map "My Challenges/{map_name}.Challenge.Gbx"'
        self.draw = draw
        self._send_map = send_map
        self._map_sent_before = map_sent_before
        self.registered = threading.Event()
        self.map_loaded = False
        self.sent_map = False
        self.first_ms: int | None = None
        self.running = False

    # TMInterface is only safe to call from its own callbacks.
    def on_registered(self, iface: TMInterface) -> None:
        self.map_loaded = _has_player_info(iface)
        # The first command also goes to a game that is already in a race.
        if self._send_map and not (self.map_loaded and self._map_sent_before):
            iface.execute_command(self.command)
            self.sent_map = True
        self.registered.set()

    def on_run_step(self, iface: TMInterface, _time: int) -> None:
        if self.first_ms is None:
            iface.execute_command(f"set draw_game {self.draw}")
        if self.first_ms is None or _time < self.first_ms:
            self.first_ms = _time
        self.running = _time - self.first_ms >= _RUNNING_MS


def _has_player_info(iface: TMInterface) -> bool:
    """True once a map is loaded: in the menus the game has no player."""
    try:
        iface.get_checkpoint_state()
    except Exception:
        # The library leaves the refused answer in its buffer.
        clear = getattr(iface, "_clear_buffer", None)
        if clear is not None:
            clear()
        return False
    return True


def _server_exists() -> bool:
    """True once the game has created TMInterface's shared memory."""
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenFileMappingW(_FILE_MAP_ALL_ACCESS, False, _SERVER)
    if handle:
        kernel32.CloseHandle(handle)
    return bool(handle)


def _close(iface: Any) -> None:
    """Deregister, after the message thread has stopped.

    While it runs, its answer to the next race step can overwrite the request,
    and the game then keeps the old client and misses the next one.
    """
    iface.running = False
    thread = getattr(iface, "thread", None)
    if thread is not None:
        thread.join(timeout=1.0)
    iface.close()


class _Progress:
    """Logs each stage once and keeps the intro flag file in step."""

    def __init__(self, intro_flag: str | None) -> None:
        self.start = time.monotonic()
        self.stage = "server"
        self._flag = pathlib.Path(intro_flag) if intro_flag else None
        self._set_flag(False)

    def enter(self, stage: str) -> None:
        order = list(STAGES)
        if order.index(stage) <= order.index(self.stage):
            return
        self.stage = stage
        logger.info("after %.1f s: %s", time.monotonic() - self.start, stage)
        self._set_flag(stage == "intro")

    def close(self) -> None:
        self._set_flag(False)

    def _set_flag(self, on: bool) -> None:
        if self._flag is None:
            return
        if on:
            self._flag.touch()
        else:
            self._flag.unlink(missing_ok=True)


def load_map(map_name: str, draw: str, timeout_s: float, intro_flag: str | None = None) -> str | None:
    """Ask for *map_name* until the race runs or *timeout_s* passes.

    Returns None once the race is running, else the stage of :data:`STAGES`
    that was reached last.
    """
    progress = _Progress(intro_flag)
    deadline = progress.start + timeout_s
    try:
        # Connecting creates the mapping if it is missing, and TMInterface then
        # names its own server TMInterface1. So wait for the game first.
        while not _server_exists():
            if time.monotonic() >= deadline:
                return progress.stage
            time.sleep(1.0)
        progress.enter("connect")
        sends = 0
        next_send = progress.start
        while time.monotonic() < deadline:
            client = _LoadMapClient(map_name, draw, time.monotonic() >= next_send, sends > 0)
            try:
                iface = connect(
                    client,
                    client.registered.wait,
                    lambda: TMInterface(_SERVER),
                    max(0.0, deadline - time.monotonic()),
                    log_level=logging.DEBUG,
                )
            except RuntimeError as exc:
                logger.error("%s", exc)
                return progress.stage
            progress.enter("menu")
            if client.sent_map:
                sends += 1
                next_send = time.monotonic() + _RESEND_S * sends
            if client.map_loaded:
                progress.enter("intro")
            poll_end = time.monotonic() + _POLL_S
            try:
                while not client.running and time.monotonic() < deadline:
                    if client.first_ms is not None:
                        progress.enter("countdown")
                    elif time.monotonic() >= poll_end:
                        break
                    time.sleep(0.1)
            finally:
                _close(iface)
            if client.running:
                logger.info("after %.1f s: race running", time.monotonic() - progress.start)
                time.sleep(_RELEASE_S)
                return None
            time.sleep(1.0)  # let the game drop the old client
        return progress.stage
    finally:
        progress.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map_name", help="campaign track, e.g. A03-Race")
    parser.add_argument("--draw", choices=("true", "false"), default="false", help="keep rendering the game")
    parser.add_argument("--timeout", type=float, default=180.0, help="seconds to wait for the race")
    parser.add_argument("--intro-flag", help="file that exists while the map intro shows")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    failed = load_map(args.map_name, args.draw, args.timeout, args.intro_flag)
    if failed is not None:
        logger.error(
            "no running race on %s within %.0f s; failed at stage '%s': %s",
            args.map_name,
            args.timeout,
            failed,
            STAGES[failed],
        )
        return 1
    logger.info("race running on %s", args.map_name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
