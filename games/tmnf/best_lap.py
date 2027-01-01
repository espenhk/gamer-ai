"""The fastest finished lap of a run, with the controls, at every game tick (issue #723).

Independent of ``record_episodes``: on for every TMNF training run unless
``track_best_lap: false``.  The format is specified in
``docs/tmnf_recording_format.md``.  No Windows-only imports here.

* :class:`LapCapture` — the lap in progress, filled by the TMInterface game thread.
* :class:`BestLapTracker` — keeps ``best_lap_trace.json.gz`` (RL thread).
"""

from __future__ import annotations

import gzip
import json
import logging
import zlib
from pathlib import Path

from framework.fsio import atomic_path

logger = logging.getLogger(__name__)

FILE_NAME = "best_lap_trace.json.gz"
STATE_NAME = "best_lap_state.json"  # episode and step counters, for resumed runs
SCHEMA_VERSION = 1
COLUMNS = ("time_ms", "x", "y", "z", "speed_ms", "steer", "throttle", "brake")
LAP_TIME_NOTE = "Lap times are taken at 98% centre-line progress, not at the finish line (issues #599, #632)."
# 5 minutes at 100 ticks a second.  A longer lap is not considered.
MAX_LAP_SAMPLES = 30_000


class LapCapture:
    """Samples of one race from its start, one per game tick (race time >= 0)."""

    def __init__(self) -> None:
        self.samples: list[tuple] = []
        self.finish_time_ms: int | None = None
        self.too_long = False

    def add(self, time_ms: int, x: float, y: float, z: float, speed_ms: float, inputs: tuple, steer_scale: int) -> None:
        """*inputs* is the ``(accelerate, brake, steer)`` in effect at *time_ms*."""
        if time_ms < 0 or self.too_long:
            return
        if self.samples and time_ms <= self.samples[-1][0]:
            self.samples = []  # the race was restarted
        if len(self.samples) >= MAX_LAP_SAMPLES:
            self.too_long = True
            self.samples = []
            logger.info("Lap longer than %d ticks: not considered for the best-lap trace.", MAX_LAP_SAMPLES)
            return
        accel, brake, steer = inputs
        self.samples.append(
            (
                time_ms,
                round(float(x), 3),
                round(float(y), 3),
                round(float(z), 3),
                round(float(speed_ms), 2),
                round(steer / steer_scale, 3),
                int(accel),
                int(brake),
            )
        )


def read_best_lap(directory: str | Path) -> dict | None:
    """The saved best lap under *directory*, or None when there is none that can be read."""
    path = Path(directory) / FILE_NAME
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, EOFError, ValueError, zlib.error) as exc:
        logger.warning("Could not read %s: %s", path, exc)
        return None
    if not isinstance(data, dict) or data.get("schema") != SCHEMA_VERSION:
        logger.warning("%s has an unsupported schema", path)
        return None
    return data


class BestLapTracker:
    """Replaces the saved lap when a faster one is finished.

    The file is read when first needed, not at construction: ``--re-initialize``
    may move it aside after the env exists, and until it has (:meth:`hold`)
    nothing is read or written.  Disk errors are logged, never raised.
    """

    def __init__(self, directory: str | Path, meta: dict | None = None) -> None:
        self.directory = Path(directory)
        self._meta = dict(meta or {})
        self._held = False
        self._reset()

    def _reset(self) -> None:
        self._loaded = False
        self.best_ms: int | None = None
        self.episodes = 0  # finished env episodes
        self.total_steps = 0  # env steps

    def hold(self, held: bool) -> None:
        """Held: the files are about to be moved aside.  Released: start from what is then there."""
        self._held = held
        if not held:
            self._reset()

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        saved = read_best_lap(self.directory)
        if saved is not None:
            self.best_ms = int(saved["lap_time_ms"])
        try:
            state = json.loads((self.directory / STATE_NAME).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            logger.warning("Could not read %s: %s", self.directory / STATE_NAME, exc)
            return
        self.episodes += int(state.get("episodes", 0))
        self.total_steps += int(state.get("total_steps", 0))

    def step(self) -> None:
        if self._held:
            return
        self._load()
        self.total_steps += 1

    def end_episode(self) -> None:
        if self._held:
            return
        self._load()
        self.episodes += 1
        try:
            with atomic_path(str(self.directory / STATE_NAME)) as tmp, open(tmp, "w", encoding="utf-8") as f:
                json.dump({"episodes": self.episodes, "total_steps": self.total_steps}, f)
        except OSError as exc:
            logger.warning("Could not save %s: %s", STATE_NAME, exc)

    def offer(self, lap: LapCapture) -> bool:
        """Save *lap* if it is finished and faster than the saved one."""
        if self._held:
            return False
        self._load()
        if lap.finish_time_ms is None or lap.too_long or not lap.samples:
            return False
        if self.best_ms is not None and lap.finish_time_ms >= self.best_ms:
            return False
        record = {
            "schema": SCHEMA_VERSION,
            "lap_time_ms": lap.finish_time_ms,
            "note": LAP_TIME_NOTE,
            "episode": self.episodes,  # 0-based
            "total_steps": self.total_steps,
            **self._meta,
            "columns": list(COLUMNS),
            "samples": lap.samples,
        }
        # dumps, not dump: the game runs on meanwhile, and dump encodes in Python.
        blob = gzip.compress(json.dumps(record, separators=(",", ":")).encode("utf-8"), compresslevel=5)
        try:
            with atomic_path(str(self.directory / FILE_NAME)) as tmp, open(tmp, "wb") as f:
                f.write(blob)
        except OSError as exc:
            logger.warning("Could not save the best lap: %s", exc)
            return False
        self.best_ms = lap.finish_time_ms
        logger.info("New best lap %.2f s saved to %s", lap.finish_time_ms / 1000.0, self.directory / FILE_NAME)
        return True
