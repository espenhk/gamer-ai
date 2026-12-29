"""Per-episode input recording for TMNF (issue #561).

Records, for a sample of training episodes, the inputs the game was actually
driven with (as TMInterface script text) and optionally a car-state trace, so a
run can later be replayed into a real TMNF ghost.  The on-disk format is
specified in ``docs/tmnf_recording_format.md``.

No Windows-only imports here: readers run on any platform.

* :class:`RaceRecorder` — in-memory, written by the TMInterface game thread.
* :class:`EpisodeWriter` — sampling, compression and disk budget (RL thread).
* :func:`iter_episodes` — the reader API.
"""

from __future__ import annotations

import gzip
import heapq
import json
import logging
import os
import re
import threading
import zlib
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
RECORDING_DIRNAME = "recordings"
TRACE_COLUMNS = ("time_ms", "x", "y", "z", "qw", "qx", "qy", "qz", "speed_ms")
TICK_MS = 10

# Memory caps (per race / per episode).  100 Hz physics: 60 000 ticks = 10 min.
MAX_INPUT_STATES = 60_000
MAX_TRACE_SAMPLES = 60_000
MAX_RACES_PER_EPISODE = 32

_SERIES = ("sample", "best")
_CHUNK_RE = re.compile(r"^(sample|best)_(\d{6,})\.jsonl\.gz$")


@dataclass(frozen=True)
class RecordingConfig:
    """Recording settings, read from ``training_params.yaml``."""

    every_n_episodes: int = 10
    trace_every_ticks: int = 10
    chunk_episodes: int = 50
    max_mb: float = 500.0

    def __post_init__(self) -> None:
        if self.every_n_episodes < 1:
            raise ValueError("record_every_n_episodes must be >= 1")
        if self.trace_every_ticks < 0:
            raise ValueError("record_trace_every_ticks must be >= 0")
        if self.chunk_episodes < 1:
            raise ValueError("record_chunk_episodes must be >= 1")
        if self.max_mb <= 0:
            raise ValueError("record_max_mb must be > 0")

    @classmethod
    def from_training_params(cls, params: dict) -> RecordingConfig | None:
        """Return the config, or None when ``record_episodes`` is off (default)."""
        if not params.get("record_episodes", False):
            return None
        return cls(
            every_n_episodes=int(params.get("record_every_n_episodes", cls.every_n_episodes)),
            trace_every_ticks=int(params.get("record_trace_every_ticks", cls.trace_every_ticks)),
            chunk_episodes=int(params.get("record_chunk_episodes", cls.chunk_episodes)),
            max_mb=float(params.get("record_max_mb", cls.max_mb)),
        )


# ---------------------------------------------------------------------------
# In-memory capture (game thread)
# ---------------------------------------------------------------------------


class _Race:
    """Buffers for one race, i.e. one run from a fresh race start."""

    def __init__(self) -> None:
        # (time_ms, accel, brake, steer); only changes are stored.
        self.states: list[tuple[int, bool, bool, int]] = []
        self.trace: list[list[float]] = []
        self.max_progress = 0.0
        self.finish_time_ms: int | None = None
        self.last_time_ms: int | None = None
        self.truncated = False


@dataclass
class RaceRecord:
    """One race within an episode; replay ``script`` from a fresh race start."""

    script: str
    end_time_ms: int
    finished: bool = False
    finish_time_ms: int | None = None
    max_progress: float = 0.0
    truncated: bool = False
    trace: list[list[float]] = field(default_factory=list)


@dataclass
class EpisodeRecord:
    """One recorded training episode."""

    episode: int
    env_step: int
    episode_steps: int
    reward: float
    progress: float
    finish_time_ms: int | None
    termination_reason: str | None
    track: str
    code_version: str
    game_speed: float
    action_window_ticks: int
    races: list[RaceRecord] = field(default_factory=list)
    dropped_races: int = 0
    kept_because: list[str] = field(default_factory=list)
    schema: int = SCHEMA_VERSION

    @property
    def primary_race(self) -> RaceRecord | None:
        """The race that stands for the episode in a one-car-per-episode view:
        the fastest finished race, else the one that got furthest."""
        finished = [r for r in self.races if r.finish_time_ms is not None]
        if finished:
            return min(finished, key=lambda r: r.finish_time_ms or 0)
        return max(self.races, key=lambda r: r.max_progress, default=None)

    @property
    def script(self) -> str:
        race = self.primary_race
        return race.script if race else ""

    @property
    def end_time_ms(self) -> int | None:
        race = self.primary_race
        return race.end_time_ms if race else None

    @property
    def finished(self) -> bool:
        race = self.primary_race
        return bool(race and race.finished)

    @property
    def improved(self) -> bool:
        """True when this episode set a new best progress or finish time."""
        return bool({"progress", "finish_time"} & set(self.kept_because))


def states_to_script(states: list[tuple[int, bool, bool, int]]) -> str:
    """Render absolute input states as TMInterface script text.

    Assumes a fresh race starts with nothing pressed and steering centred.
    """
    lines: list[str] = []
    accel, brake, steer = False, False, 0
    for time_ms, new_accel, new_brake, new_steer in states:
        if new_accel != accel:
            lines.append(f"{time_ms} {'press' if new_accel else 'rel'} up")
        if new_brake != brake:
            lines.append(f"{time_ms} {'press' if new_brake else 'rel'} down")
        if new_steer != steer:
            lines.append(f"{time_ms} steer {new_steer}")
        accel, brake, steer = new_accel, new_brake, new_steer
    return "".join(line + "\n" for line in lines)


class RaceRecorder:
    """Bounded in-memory capture of the races of the current episode.

    The TMInterface game thread calls ``record_*`` / ``new_race`` /
    ``new_episode``; the RL thread calls :meth:`snapshot` when an episode ends.
    """

    def __init__(self, trace_every_ticks: int = 10) -> None:
        self._trace_every_ms = trace_every_ticks * TICK_MS
        self._lock = threading.Lock()
        self._race_id = 0
        self._current: _Race | None = None
        self._sealed: list[tuple[int, _Race]] = []
        self._dropped = 0

    @property
    def race_id(self) -> int:
        return self._race_id

    def new_episode(self) -> None:
        """Drop everything and start capturing a fresh race."""
        with self._lock:
            self._sealed = []
            self._dropped = 0
            self._race_id += 1
            self._current = _Race()

    def new_race(self) -> None:
        """Seal the current race (mid-episode restart) and start the next."""
        with self._lock:
            if self._current is None:
                return
            self._sealed.append((self._race_id, self._current))
            if len(self._sealed) > MAX_RACES_PER_EPISODE:
                self._sealed.pop(0)
                self._dropped += 1
            self._race_id += 1
            self._current = _Race()

    def record_tick(self, race_time_ms: int, data: Any) -> None:
        """Note progress and sample the trace for one physics tick."""
        with self._lock:
            race = self._current
            if race is None:
                return
            if race.last_time_ms is not None and race_time_ms < race.last_time_ms:
                # The clock went back: what was captured so far belongs to the
                # previous race (give_up had not taken effect yet).
                race = self._current = _Race()
            race.last_time_ms = race_time_ms
            progress = data.track_progress
            if progress is not None and progress > race.max_progress:
                race.max_progress = float(progress)
            if self._trace_every_ms and race_time_ms >= 0 and race_time_ms % self._trace_every_ms == 0:
                if len(race.trace) >= MAX_TRACE_SAMPLES:
                    race.truncated = True
                    return
                p, q = data.position, data.rotation
                race.trace.append(
                    [race_time_ms]
                    + [round(float(v), 3) for v in (p.x, p.y, p.z)]
                    + [round(float(v), 5) for v in (q.w, q.x, q.y, q.z)]
                    + [round(float(data.velocity.magnitude()), 2)]
                )

    def record_input(self, time_ms: int, accel: bool, brake: bool, steer: int) -> None:
        """Note the full input state in effect from *time_ms* on."""
        with self._lock:
            race = self._current
            if race is None:
                return
            time_ms = max(0, int(time_ms))  # countdown inputs take effect at the start
            state = (time_ms, bool(accel), bool(brake), int(steer))
            states = race.states
            if states and states[-1][0] == time_ms:
                states.pop()
            previous = states[-1][1:] if states else (False, False, 0)
            if state[1:] == previous:
                return
            if len(states) >= MAX_INPUT_STATES:
                race.truncated = True
                return
            states.append(state)

    def mark_finish(self, race_time_ms: int) -> None:
        with self._lock:
            if self._current is not None and self._current.finish_time_ms is None:
                self._current.finish_time_ms = int(race_time_ms)

    def snapshot(self, race_id: int, end_time_ms: int) -> tuple[list[RaceRecord], int]:
        """Return ``(races, dropped_races)`` up to race *race_id* at *end_time_ms*.

        Stops capturing until the next :meth:`new_episode`.  The game thread may
        already have restarted past *race_id*; later races are ignored.
        """
        with self._lock:
            races = list(self._sealed)
            if self._current is not None:
                races.append((self._race_id, self._current))
            dropped = self._dropped
            self._sealed, self._current, self._dropped = [], None, 0

        records: list[RaceRecord] = []
        for rid, race in races:
            if rid > race_id:
                continue
            end = end_time_ms if rid == race_id else (race.last_time_ms or 0)
            end = max(0, end)  # the race clock is negative during the countdown
            # The input committed on the last tick takes effect one tick later.
            states = [s for s in race.states if s[0] <= end + TICK_MS]
            records.append(
                RaceRecord(
                    script=states_to_script(states),
                    end_time_ms=int(end),
                    finished=race.finish_time_ms is not None and race.finish_time_ms <= end,
                    finish_time_ms=(
                        race.finish_time_ms if race.finish_time_ms is not None and race.finish_time_ms <= end else None
                    ),
                    max_progress=round(race.max_progress, 5),
                    truncated=race.truncated,
                    trace=[row for row in race.trace if row[0] <= end],
                )
            )
        return records, dropped


# ---------------------------------------------------------------------------
# Disk writer (RL thread)
# ---------------------------------------------------------------------------


def _chunk_files(directory: Path) -> dict[str, list[tuple[int, Path]]]:
    """Chunk files per series, sorted by chunk number."""
    found: dict[str, list[tuple[int, Path]]] = {series: [] for series in _SERIES}
    if directory.is_dir():
        for path in directory.iterdir():
            match = _CHUNK_RE.match(path.name)
            if match:
                found[match.group(1)].append((int(match.group(2)), path))
    for chunks in found.values():
        chunks.sort()
    return found


class EpisodeWriter:
    """Decide which episodes to keep and append them to compressed chunks.

    Every episode is appended as its own gzip member, so nothing is buffered
    between episodes and a killed process loses at most the episode in flight.
    """

    def __init__(self, experiment_dir: str | Path, config: RecordingConfig) -> None:
        self.config = config
        self.directory = Path(experiment_dir) / RECORDING_DIRNAME
        self.directory.mkdir(parents=True, exist_ok=True)
        self._state_path = self.directory / "state.json"
        self._max_bytes = int(config.max_mb * 1024 * 1024)
        self._full_warned = False

        state: dict = {}
        try:
            state = json.loads(self._state_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            logger.warning("Could not read %s: %s", self._state_path, exc)
        self.next_episode = int(state.get("next_episode", 0))
        self.env_step = int(state.get("env_step", 0))
        self.best_progress = float(state.get("best_progress", 0.0))
        self.best_finish_ms: int | None = state.get("best_finish_ms")

        # A resumed run always opens new chunks: the previous process may have
        # left a half-written gzip member at the end of its last one.
        files = _chunk_files(self.directory)

        # Never number backwards past what is on disk: state.json can lag a
        # chunk (killed between the two writes) or be lost altogether.
        for series in _SERIES:
            last = _last_record(files[series])
            if last is not None:
                self.next_episode = max(self.next_episode, last.episode + 1)
                self.env_step = max(self.env_step, last.env_step)
        self._chunk = {s: (files[s][-1][0] + 1 if files[s] else 0) for s in _SERIES}
        self._count = dict.fromkeys(_SERIES, 0)

    def add(self, record: EpisodeRecord, episode_steps: int) -> bool:
        """Assign the episode its indices and write it if the policy keeps it.

        Returns True when written.  Disk errors are logged, never raised.
        """
        record.episode = self.next_episode
        self.next_episode += 1
        self.env_step += episode_steps
        record.env_step = self.env_step
        record.episode_steps = episode_steps

        reasons: list[str] = []
        finished = sum(1 for race in record.races if race.finished)
        last = record.races[-1] if record.races else None
        progress = finished + (last.max_progress if last and not last.finished else 0.0)
        if progress > self.best_progress:
            self.best_progress = progress
            reasons.append("progress")
        times = [race.finish_time_ms for race in record.races if race.finish_time_ms is not None]
        if times and (self.best_finish_ms is None or min(times) < self.best_finish_ms):
            self.best_finish_ms = min(times)
            reasons.append("finish_time")
        series = "best" if reasons else "sample"
        if record.episode % self.config.every_n_episodes == 0:
            reasons.append("sample")
        record.kept_because = reasons

        written = False
        try:
            if reasons:
                written = self._write(series, record)
            self._save_state()
        except OSError as exc:
            logger.warning("Episode recording failed: %s", exc)
        return written

    def _write(self, series: str, record: EpisodeRecord) -> bool:
        line = json.dumps(asdict(record), separators=(",", ":")) + "\n"
        blob = gzip.compress(line.encode("utf-8"))
        if self._count[series] >= self.config.chunk_episodes:
            self._chunk[series] += 1
            self._count[series] = 0
        path = self.directory / f"{series}_{self._chunk[series]:06d}.jsonl.gz"
        if not self._make_room(len(blob), path):
            if not self._full_warned:
                logger.warning("Episode recording size cap (%.0f MB) reached.", self.config.max_mb)
                self._full_warned = True
            return False
        try:
            with open(path, "ab") as f:
                f.write(blob)
        except OSError:
            # The chunk may now end in a partial member, which would hide
            # anything appended after it: continue in a new one.
            self._chunk[series] += 1
            self._count[series] = 0
            raise
        self._count[series] += 1
        return True

    def _make_room(self, needed: int, active: Path) -> bool:
        """Delete chunks until *needed* more bytes fit under the cap.

        Sampled chunks are thinned first, always removing the one whose
        neighbours are closest together, so coverage stays spread over the
        whole run; improvement chunks go last, oldest first.
        """
        files = _chunk_files(self.directory)
        sizes = {p: p.stat().st_size for series in files.values() for _, p in series}
        total = sum(sizes.values())
        while total + needed > self._max_bytes:
            victim = self._pick_victim(files, active)
            if victim is None:
                return False
            victim.unlink()
            total -= sizes[victim]
            for series in files.values():
                series[:] = [(n, p) for n, p in series if p != victim]
        return True

    @staticmethod
    def _pick_victim(files: dict[str, list[tuple[int, Path]]], active: Path) -> Path | None:
        sample = files["sample"]
        inner = [
            (sample[i + 1][0] - sample[i - 1][0], sample[i][0], sample[i][1])
            for i in range(1, len(sample) - 1)
            if sample[i][1] != active
        ]
        if inner:
            return min(inner)[2]
        for series in _SERIES:
            for _, path in files[series]:
                if path != active:
                    return path
        return None

    def _save_state(self) -> None:
        tmp = self._state_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(
                {
                    "next_episode": self.next_episode,
                    "env_step": self.env_step,
                    "best_progress": self.best_progress,
                    "best_finish_ms": self.best_finish_ms,
                }
            ),
            encoding="utf-8",
        )
        os.replace(tmp, self._state_path)


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------


def _read_chunk(path: Path) -> Iterator[EpisodeRecord]:
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                raw = json.loads(line)
                if raw.get("schema") != SCHEMA_VERSION:
                    logger.warning("%s: unsupported schema %r, skipping line", path, raw.get("schema"))
                    continue
                raw["races"] = [RaceRecord(**race) for race in raw["races"]]
                yield EpisodeRecord(**raw)
    except (EOFError, ValueError, zlib.error, gzip.BadGzipFile) as exc:
        logger.warning("%s: truncated or corrupt, stopping there: %s", path, exc)


def _last_record(chunks: list[tuple[int, Path]]) -> EpisodeRecord | None:
    """The newest readable episode of one series, or None."""
    for _, path in reversed(chunks):
        last = None
        for last in _read_chunk(path):
            pass
        if last is not None:
            return last
    return None


def iter_episodes(experiment_dir: str | Path) -> Iterator[EpisodeRecord]:
    """Yield the recorded episodes of an experiment in episode order.

    Reads lazily, one episode per series at a time.  Yields nothing when the
    experiment has no recordings.
    """
    files = _chunk_files(Path(experiment_dir) / RECORDING_DIRNAME)

    def _series(chunks: list[tuple[int, Path]]) -> Iterator[EpisodeRecord]:
        for _, path in chunks:
            yield from _read_chunk(path)

    yield from heapq.merge(*(_series(files[s]) for s in _SERIES), key=lambda r: r.episode)


def export_scripts(experiment_dir: str | Path, out_dir: str | Path) -> Path:
    """Write one TMInterface script per episode plus ``manifest.json``.

    Each script is the episode's primary race, named ``episode_NNNNNN.txt``.
    Returns the manifest path.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    entries = []
    for episode in iter_episodes(experiment_dir):
        if episode.primary_race is None:
            continue
        name = f"episode_{episode.episode:06d}.txt"
        (out / name).write_text(episode.script, encoding="utf-8")
        entries.append(
            {
                "script": name,
                "episode": episode.episode,
                "reward": episode.reward,
                "improved": episode.improved,
                "finished": episode.finished,
                "end_time_ms": episode.end_time_ms,
            }
        )
    manifest = out / "manifest.json"
    manifest.write_text(json.dumps({"episodes": entries}), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export recorded episodes as TMInterface scripts.")
    parser.add_argument("experiment_dir")
    parser.add_argument("out_dir")
    cli = parser.parse_args()
    print(export_scripts(cli.experiment_dir, cli.out_dir))
