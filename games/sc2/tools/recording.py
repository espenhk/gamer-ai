"""The SC2 episode recording file, shared by the recorder and the viewer builder.

A recording is one gzip-compressed JSON object for one policy:

``format``, ``version``
    ``"sc2-episode-recording"``, 1.
``label``, ``run``, ``map_name``, ``policy_type``, ``model``, ``policy_sha256``, ``code_version``, ``settings``
    What was played.  ``settings`` is everything besides weights and seed that
    can change a score (as in ``games.sc2.benchmark score --seeds``).
``screen_size``, ``limits``
    Feature-screen size in pixels, and the caps the recording was made with.
``unit_types``, ``functions``
    Names of the unit-type ids and function ids that occur (keys are strings).
``episodes``
    A list of ``seed``, ``score``, ``steps`` (env steps, warm-up included),
    ``action_hash``, ``truncated``, ``units_dropped`` and ``frames``.

A frame is the state seen before one env step and the order given in it:
``score``, ``loop`` (game loop), ``own`` / ``enemy`` / ``neutral`` (lists of
``[unit_type, x, y, health]``, screen pixels), ``action`` (fn_idx chosen),
``args`` (``[x, y, queue]``), ``sent`` (fn_idx the client sent), ``deferred``
(an earlier choice replayed after a selection) and ``target`` (pixel clicked,
or null).  The warm-up step also has ``warmup``.  The last frame is the end
state and has no order; a truncated episode has no end frame.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

FORMAT = "sc2-episode-recording"
VERSION = 1

# Bounds on one recording.  Play goes on past them, so the score stays the
# episode's; only what is stored is cut.
MAX_EPISODES = 20
MAX_STEPS = 3000
MAX_UNITS = 200  # per side (own, enemy, neutral) and step

SIDES = ("own", "enemy", "neutral")


def dumps(value: Any) -> str:
    """Compact JSON with sorted keys, so that equal input gives equal bytes."""
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)


def read_recording(path: str | Path) -> dict:
    """Load and check a recording, gzip-compressed or plain.

    Raises ``ValueError`` for another file, another version or a recording over
    the caps above.
    """
    data = Path(path).read_bytes()
    try:
        if data[:2] == b"\x1f\x8b":
            data = gzip.decompress(data)
        recording = json.loads(data)
    except (OSError, EOFError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: not a readable SC2 recording ({exc})") from exc
    if not isinstance(recording, dict) or recording.get("format") != FORMAT:
        raise ValueError(f"{path}: not an SC2 episode recording")
    if recording.get("version") != VERSION:
        raise ValueError(f"{path}: recording version {recording.get('version')!r}, this code reads {VERSION}")
    episodes = recording.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError(f"{path}: holds no episodes")
    if len(episodes) > MAX_EPISODES:
        raise ValueError(f"{path}: more than {MAX_EPISODES} episodes")
    for episode in episodes:
        frames = episode["frames"]
        if not frames or len(frames) > MAX_STEPS + 1:
            raise ValueError(f"{path}: seed {episode['seed']} has {len(frames)} frames")
        if any(len(frame[side]) > MAX_UNITS for frame in frames for side in SIDES):
            raise ValueError(f"{path}: seed {episode['seed']} has more than {MAX_UNITS} units on a side")
    return recording
