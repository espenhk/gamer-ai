"""Medal times of the shipped TMNF tracks (issue #726).

A replay embeds the map it was driven on, and the map's header XML holds its
medal times.  ``tracks/registry.yaml`` keeps them per track as
``medal_times_s``, written by this tool rather than typed in::

    python -m games.tmnf.tools.medal_times
"""

from __future__ import annotations

import argparse
import logging
import os
import re
from pathlib import Path

import yaml

from games.tmnf.tools.gbx_replay import parse_replay

logger = logging.getLogger(__name__)

TMNF_DIR = Path(__file__).resolve().parents[1]
TRACK_REGISTRY = TMNF_DIR / "tracks" / "registry.yaml"

# Medal name -> attribute of the header's <times> element (milliseconds).
_ATTRIBUTES = {"bronze": "bronze", "silver": "silver", "gold": "gold", "author": "authortime"}
MEDALS = tuple(_ATTRIBUTES)


def read_medal_times(replay_path: str | os.PathLike) -> dict[str, float] | None:
    """Medal times in seconds from the map embedded in a replay, or None if they cannot be read."""
    try:
        header = parse_replay(Path(replay_path).read_bytes()).prefix
    except (OSError, ValueError) as error:  # GbxError, or a corrupt LZO stream
        logger.warning("%s: %s", replay_path, error)
        return None
    element = re.search(rb"<times\s[^>]*>", header)
    if element is None:
        return None
    times = {}
    for medal, attribute in _ATTRIBUTES.items():
        value = re.search(rb'\s%s="(\d+)"' % attribute.encode(), element.group(0))
        if value is None:
            return None
        times[medal] = int(value.group(1)) / 1000.0
    return times


def track_medal_times(track: str, registry_path: Path = TRACK_REGISTRY) -> dict[str, float] | None:
    """The registry's medal times for *track* (``a03`` or ``a03_centerline``), or None."""
    stem = re.sub(r"_centerline$", "", os.path.basename(track or ""))
    try:
        with open(registry_path) as f:
            entry = (yaml.safe_load(f) or {}).get(stem) or {}
    except OSError:
        return None
    return entry.get("medal_times_s")


def update_registry(registry_path: Path = TRACK_REGISTRY) -> dict[str, dict[str, float] | None]:
    """Write ``medal_times_s`` for every track whose ``source_replay`` can be read.

    Returns the times per track, None where they could not be read (that entry
    is left as it was).
    """
    registry = yaml.safe_load(registry_path.read_text()) or {}
    result = {}
    for track, entry in registry.items():
        source = Path(entry.get("source_replay") or "")
        # Shipped entries are relative to games/tmnf/; build_centerline stores the path it was given.
        times = read_medal_times(source if source.exists() else TMNF_DIR / source)
        result[track] = times
        if times is not None:
            entry["medal_times_s"] = times
    registry_path.write_text(yaml.dump(registry, sort_keys=True))
    return result


def main() -> None:
    argparse.ArgumentParser(
        description="Copy medal times from the shipped replays into tracks/registry.yaml."
    ).parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s")
    for track, times in update_registry().items():
        logger.info("%s: %s", track, times or "could not be read")


if __name__ == "__main__":
    main()
