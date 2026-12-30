"""Load a track through TMInterface and wait until the race is running.

Used by ``scripts/tmnf_headless/run.sh`` before training starts, because
nobody is there to pick the track in the menus. Exits non-zero on timeout.
"""

from __future__ import annotations

import argparse
import ctypes
import logging
import sys
import time

from tminterface.client import Client
from tminterface.interface import TMInterface

logger = logging.getLogger(__name__)

# The "map" command is ignored while menus are still loading, so it is sent again.
_RETRY_S = 30.0
_SERVER = "TMInterface0"
_FILE_MAP_ALL_ACCESS = 0xF001F


class _LoadMapClient(Client):
    def __init__(self, map_name: str, draw: str) -> None:
        super().__init__()
        self.command = f'map "My Challenges/{map_name}.Challenge.Gbx"'
        self.draw = draw
        self.in_race = False

    # TMInterface is only safe to call from its own callbacks.
    def on_registered(self, iface: TMInterface) -> None:
        iface.execute_command(self.command)

    def on_run_step(self, iface: TMInterface, _time: int) -> None:
        if not self.in_race:
            iface.execute_command(f"set draw_game {self.draw}")
            self.in_race = True


def _server_exists() -> bool:
    """True once the game has created TMInterface's shared memory."""
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenFileMappingW(_FILE_MAP_ALL_ACCESS, False, _SERVER)
    if handle:
        kernel32.CloseHandle(handle)
    return bool(handle)


def load_map(map_name: str, draw: str, timeout_s: float) -> bool:
    """Ask for *map_name* until a race step arrives or *timeout_s* passes."""
    deadline = time.monotonic() + timeout_s
    # Connecting creates the mapping if it is missing, and TMInterface then
    # names its own server TMInterface1. So wait for the game first.
    while not _server_exists():
        if time.monotonic() >= deadline:
            return False
        time.sleep(1.0)
    while time.monotonic() < deadline:
        client = _LoadMapClient(map_name, draw)
        iface = TMInterface(_SERVER)
        iface.register(client)
        retry_at = min(deadline, time.monotonic() + _RETRY_S)
        try:
            while not client.in_race and time.monotonic() < retry_at:
                time.sleep(0.2)
        finally:
            iface.close()
        if client.in_race:
            return True
        time.sleep(1.0)  # let the server drop the old client
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map_name", help="campaign track, e.g. A03-Race")
    parser.add_argument("--draw", choices=("true", "false"), default="false", help="keep rendering the game")
    parser.add_argument("--timeout", type=float, default=180.0, help="seconds to wait for the race")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if not load_map(args.map_name, args.draw, args.timeout):
        logger.error("no race step within %.0f s on %s", args.timeout, args.map_name)
        return 1
    logger.info("race running on %s", args.map_name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
