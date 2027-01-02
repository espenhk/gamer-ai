"""Race trace of the best finished lap (issue #723).

The figure shows the path against the centre line coloured by speed, the
sideways distance along the lap next to the first finished lap, and throttle,
brake and steering where they were recorded.

A lap comes from one of two sources: the training traces in ``ExperimentData``
(:func:`laps_from_sims`) or recorded episodes, as written by ``record_episodes``
and ``--eval`` (:func:`laps_from_recording`, or from the command line)::

    python -m games.tmnf.lap_trace <directory holding recordings/> [--output FILE]

An episode runs on after a finish, so its trace is cut into laps at each respawn
and at the finish.  Lap times are the game's finish times (before issue #599:
taken at 98% centre-line progress).  No Windows-only imports.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False

from framework.analytics import ExperimentData, GreedySimResult, RunTrace
from games.tmnf.best_lap import read_best_lap
from games.tmnf.constants import STEER_SCALE
from games.tmnf.long_run_plots import LAP_TIME_NOTE, in_race_time, load_centerline
from games.tmnf.recording import RaceRecord, iter_episodes
from games.tmnf.topdown import view_from_above

logger = logging.getLogger(__name__)

PLOT_NAME = "best_lap_trace.png"
_FINISH_PROGRESS = 0.98
# A trace segment shorter than this share of the track is not a whole lap.
_MIN_LAP_SHARE = 0.9
# Without sample times, a step this long between two samples is a respawn (gaps of 50 m are ordinary).
_RESPAWN_JUMP_M = 100.0
_TRACE_EVERY = 2  # env steps per position sample, as the training loops record them


@dataclass
class Lap:
    """One finished lap, one array entry per sample."""

    x: np.ndarray
    z: np.ndarray
    speed: np.ndarray  # m/s
    time_s: np.ndarray
    distance: np.ndarray  # along the centre line, m
    offset: np.ndarray  # sideways from the centre line, m (positive = right)
    controls: np.ndarray | None  # (n, 3): steer [-1, 1] (negative = left), accel 0/1, brake 0/1
    lap_time_s: float
    exact_time: bool  # False: lap_time_s is the time of the last sample
    derived_timing: bool  # True: time_s was worked out from distance and speed
    episode: int

    @property
    def label(self) -> str:
        return f"{self.lap_time_s:.2f} s" if self.exact_time else f"about {self.lap_time_s:.1f} s"


def track_length(centerline: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(centerline, axis=0), axis=1).sum())


def project(centerline: np.ndarray, x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(distance along, sideways offset)`` of each point; offset is positive to the right.

    *centerline* is ``(N, 2)`` world (x, z).  Each point is searched for just
    ahead of the previous one, so a track that comes close to itself is followed
    in order.  The sign matches ``games.tmnf.track.Centerline``.
    """
    seg = np.diff(centerline, axis=0)
    length = np.hypot(seg[:, 0], seg[:, 1])
    along = np.concatenate([[0.0], np.cumsum(length)])
    distance, offset = np.empty(len(x)), np.empty(len(x))
    last = 0
    for i, (px, pz) in enumerate(zip(x, z)):
        lo, hi = max(0, last - 5), min(len(seg), last + 40)
        a, d = centerline[lo:hi], seg[lo:hi]
        t = ((px - a[:, 0]) * d[:, 0] + (pz - a[:, 1]) * d[:, 1]) / np.maximum(length[lo:hi] ** 2, 1e-9)
        t = np.clip(t, 0.0, 1.0)
        dx, dz = px - (a[:, 0] + t * d[:, 0]), pz - (a[:, 1] + t * d[:, 1])
        dist = np.hypot(dx, dz)
        j = int(np.argmin(dist))
        last = lo + j
        distance[i] = along[last] + t[j] * length[last]
        # Right of a segment heading (fx, fz) is (-fz, fx), as in Centerline (y up).
        offset[i] = np.copysign(dist[j], d[j, 0] * dz[j] - d[j, 1] * dx[j])
    return distance, offset


# ---------------------------------------------------------------------------
# Training traces
# ---------------------------------------------------------------------------


def _trace_controls(trace: RunTrace, n: int) -> np.ndarray | None:
    """``(n, 3)`` steer / accel / brake per position sample, or None if not recorded."""
    states = trace.throttle_state
    if trace.throttle_every == 1:  # one per env step: keep the steps the positions were sampled on
        states = states[_TRACE_EVERY - 1 :: _TRACE_EVERY]
    if len(states) != n or not n:
        return None
    arr = np.array(states, dtype=float)  # (accel, brake, steer)
    return np.column_stack([np.clip(arr[:, 2], -1, 1), arr[:, 0] >= 0.5, arr[:, 1] >= 0.5]).astype(float)


def _trace_laps(sim: GreedySimResult, centerline: np.ndarray) -> list[Lap]:
    """The finished laps inside one episode's trace, in driving order."""
    trace = sim.trace
    if trace is None or sim.finish_time_s is None:
        return []
    n = len(trace.pos_x)
    if n < 2 or len(trace.pos_z) != n or len(trace.speed_trace) != n:
        return []
    x, z = np.array(trace.pos_x, float), np.array(trace.pos_z, float)
    speed = np.array(trace.speed_trace, float)
    times = np.array(trace.time_ms, float) / 1000.0 if len(trace.time_ms) == n else None
    controls = _trace_controls(trace, n)
    # A new race: the clock goes back or, without times, the car jumps.
    if times is not None:
        starts = np.flatnonzero(np.diff(times) < 0) + 1
    else:
        starts = np.flatnonzero(np.hypot(np.diff(x), np.diff(z)) > _RESPAWN_JUMP_M) + 1
    cuts = [0, *starts.tolist(), n]
    length = track_length(centerline)

    laps: list[Lap] = []
    for a, b in zip(cuts, cuts[1:]):
        if b - a < 2:
            continue
        distance, offset = project(centerline, x[a:b], z[a:b])
        over = np.flatnonzero(distance >= _FINISH_PROGRESS * length)
        if b < n and distance[-1] >= _MIN_LAP_SHARE * length:
            # Only a finish restarts the race inside an episode (its own sample
            # is replaced by the respawn).  The line can be on either side of 98%.
            end = b
        elif b == n and sim.termination_reason == "finish":
            end = b
        elif b == n and sim.termination_reason is not None:
            continue  # cut off, or past the gate: 98% is not a finish
        elif len(over):  # no reason saved (an old file): the last race of the episode
            end = a + int(over[0]) + 1
        elif b == n and not laps and distance[-1] >= 0.95 * length:
            end = b
        else:
            continue
        keep = slice(0, end - a)
        if times is None:
            # Drop the standing start, then time = distance / mean speed.
            moved = np.flatnonzero(np.hypot(x[a:end] - x[a], z[a:end] - z[a]) > 0.05)
            keep = slice(max(0, int(moved[0]) - 1) if len(moved) else 0, end - a)
        lx, lz, lv = x[a:end][keep], z[a:end][keep], speed[a:end][keep]
        if len(lx) < 2 or distance[keep][-1] - distance[keep][0] < 0.5 * length:
            continue
        if times is None:
            steps = np.hypot(np.diff(lx), np.diff(lz)) / np.maximum((lv[:-1] + lv[1:]) / 2, 0.5)
            t = np.concatenate([[0.0], np.cumsum(steps)])
        else:
            t = np.maximum(times[a:end][keep], 0.0)
        laps.append(
            Lap(
                x=lx,
                z=lz,
                speed=lv,
                time_s=t,
                distance=distance[keep],
                offset=offset[keep],
                controls=None if controls is None else controls[a:end][keep],
                lap_time_s=float(t[-1]),
                exact_time=False,
                derived_timing=times is None,
                episode=sim.sim,
            )
        )
    return laps


def _with_time(lap: Lap, lap_time_s: float) -> Lap:
    """*lap* with its recorded time; a derived time axis is scaled to it."""
    if lap.derived_timing and lap.time_s[-1] > 0:
        lap.time_s = lap.time_s * lap_time_s / lap.time_s[-1]
    lap.lap_time_s, lap.exact_time = float(lap_time_s), True
    return lap


def laps_from_sims(sims: Iterable[GreedySimResult], centerline: np.ndarray) -> tuple[Lap, Lap] | None:
    """``(fastest traced finished lap, first traced finished lap)``, or None.

    A sim's ``finish_time_s`` is its fastest lap, in race seconds.
    """
    sims = list(sims)
    finished = [s for s in sims if s.finish_time_s is not None and s.trace is not None]

    first = None
    for sim in finished:
        laps = _trace_laps(sim, centerline)
        if laps:
            first = _with_time(laps[0], sim.finish_time_s) if len(laps) == 1 else laps[0]
            break
    if first is None:
        return None
    for sim in sorted(finished, key=lambda s: s.finish_time_s):
        laps = _trace_laps(sim, centerline)
        if laps:
            best = min(laps, key=lambda lap: abs(lap.lap_time_s - sim.finish_time_s))
            return _with_time(best, sim.finish_time_s), first
    return None


# ---------------------------------------------------------------------------
# Recordings
# ---------------------------------------------------------------------------


def _script_inputs(script: str) -> tuple[np.ndarray, np.ndarray]:
    """``(times_ms, (n, 3) steer / accel / brake)`` in effect from each time on."""
    state = [0.0, 0.0, 0.0]  # a fresh race has nothing pressed and the steering centred
    changes = {0: tuple(state)}
    for line in script.splitlines():
        time_ms, command, value = line.split()
        if command == "steer":
            state[0] = int(value) / STEER_SCALE
        else:
            state[1 if value == "up" else 2] = float(command == "press")
        changes[int(time_ms)] = tuple(state)
    times = sorted(changes)
    return np.array(times, float), np.array([changes[t] for t in times])


def _race_lap(race: RaceRecord, episode: int, centerline: np.ndarray) -> Lap | None:
    finish = race.finish_time_ms
    if finish is None:
        return None
    rows = np.array([row for row in race.trace if row[0] <= finish], float)
    if len(rows) < 2:
        return None
    trace_ms = rows[:, 0]
    change_ms, states = _script_inputs(race.script)
    # Also sample at every input change, so that short taps show.
    inside = change_ms[(change_ms >= trace_ms[0]) & (change_ms <= trace_ms[-1])]
    ms = np.union1d(trace_ms, inside)
    x, z, speed = (np.interp(ms, trace_ms, rows[:, i]) for i in (1, 3, 8))
    distance, offset = project(centerline, x, z)
    return Lap(
        x=x,
        z=z,
        speed=speed,
        time_s=ms / 1000.0,
        distance=distance,
        offset=offset,
        controls=states[np.searchsorted(change_ms, ms, side="right") - 1],
        lap_time_s=finish / 1000.0,
        exact_time=True,
        derived_timing=False,
        episode=episode,
    )


def laps_from_recording(directory: str, centerline: np.ndarray) -> tuple[Lap, Lap] | None:
    """``(fastest, first)`` finished lap under *directory*/recordings, or None."""
    best: tuple[int, int, RaceRecord] | None = None
    first: tuple[int, RaceRecord] | None = None
    for episode in iter_episodes(directory):
        for race in episode.races:
            if race.finish_time_ms is None or len(race.trace) < 2:
                continue
            if first is None:
                first = (episode.episode, race)
            if best is None or race.finish_time_ms < best[0]:
                best = (race.finish_time_ms, episode.episode, race)
    if best is None or first is None:
        return None
    best_lap = _race_lap(best[2], best[1], centerline)
    first_lap = _race_lap(first[1], first[0], centerline)
    if best_lap is None or first_lap is None:
        return None
    return best_lap, first_lap


# ---------------------------------------------------------------------------
# The tracked best lap
# ---------------------------------------------------------------------------


def tracked_lap(directory: str, centerline: np.ndarray) -> Lap | None:
    """The lap in *directory*/best_lap_trace.json.gz, or None."""
    saved = read_best_lap(directory)
    if saved is None or len(saved["samples"]) < 2:
        return None
    rows = np.array(saved["samples"], dtype=float)
    column = {name: rows[:, i] for i, name in enumerate(saved["columns"])}
    distance, offset = project(centerline, column["x"], column["z"])
    return Lap(
        x=column["x"],
        z=column["z"],
        speed=column["speed_ms"],
        time_s=column["time_ms"] / 1000.0,
        distance=distance,
        offset=offset,
        controls=np.column_stack([column["steer"], column["throttle"], column["brake"]]),
        lap_time_s=saved["lap_time_ms"] / 1000.0,
        exact_time=True,
        derived_timing=False,
        episode=int(saved["episode"]),
    )


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


def plot_lap_trace(best: Lap, first: Lap, centerline: np.ndarray, path: str, title: str, note: str = "") -> None:
    """Write the race trace of *best* to *path*, with *first* for comparison."""
    compare = first.episode != best.episode or abs(first.lap_time_s - best.lap_time_s) > 1e-6
    rows = 4 if best.controls is not None else 2
    fig = plt.figure(figsize=(16, 2.6 * rows + 2.4))
    grid = fig.add_gridspec(rows, 2, width_ratios=[1.1, 1.0])

    ax = fig.add_subplot(grid[:, 0])
    ax.plot(
        centerline[:, 0], centerline[:, 1], color="#cccccc", linewidth=8, solid_capstyle="round", label="centre line"
    )
    points = np.column_stack([best.x, best.z])
    segments = np.stack([points[:-1], points[1:]], axis=1)
    line = LineCollection(segments, cmap="viridis", linewidths=2.5, zorder=3)
    line.set_array((best.speed[:-1] + best.speed[1:]) / 2 * 3.6)
    ax.add_collection(line)
    ax.plot(best.x[0], best.z[0], "s", color="black", markersize=7, zorder=4, label="start")
    fig.colorbar(line, ax=ax, label="Speed (km/h)", shrink=0.7)
    view_from_above(ax)
    ax.autoscale_view()
    ax.set_xlabel("World X (m)")
    ax.set_ylabel("World Z (m)")
    ax.set_title("Path, seen from above")
    ax.legend(fontsize=8, loc="best")

    side = fig.add_subplot(grid[0, 1])
    speed = fig.add_subplot(grid[1, 1], sharex=side)
    for lap, style, name in ((first, "--", "first finished lap"), (best, "-", "best lap")):
        if lap is first and not compare:
            continue
        color = "#999999" if lap is first else "#0072B2"
        label = f"{name} ({lap.label})"
        side.plot(lap.distance, lap.offset, style, color=color, linewidth=1.4, label=label)
        speed.plot(lap.distance, lap.speed * 3.6, style, color=color, linewidth=1.4, label=label)
    side.axhline(0, color="black", linewidth=0.5)
    side.set_ylabel("Sideways from centre (m)\n+ = right")
    side.legend(fontsize=8)
    speed.set_ylabel("Speed (km/h)")
    axes = [side, speed]
    if best.controls is not None:
        pedals = fig.add_subplot(grid[2, 1], sharex=side)
        for column, offset, color, name in ((1, 1.2, "#009E73", "throttle"), (2, 0.0, "#D55E00", "brake")):
            pedals.fill_between(
                best.distance, offset, offset + best.controls[:, column], step="post", color=color, label=name
            )
        pedals.set_yticks([0.5, 1.7], ["brake", "throttle"])
        pedals.set_ylim(-0.1, 2.3)
        steer = fig.add_subplot(grid[3, 1], sharex=side)
        steer.step(best.distance, best.controls[:, 0], where="post", color="#CC79A7", linewidth=1.0)
        steer.axhline(0, color="black", linewidth=0.5)
        steer.set_ylim(-1.05, 1.05)
        steer.set_ylabel("Steering\n- left, + right")
        axes += [pedals, steer]
    for axis in axes:
        axis.grid(alpha=0.25)
    axes[-1].set_xlabel("Distance along the centre line (m)")

    notes = [LAP_TIME_NOTE]
    if best.derived_timing:
        notes.append("No sample times were saved: the time axis is derived from distance and speed.")
    if best.controls is None:
        notes.append("Throttle, brake and steering were not recorded for this lap.")
    if note:
        notes.append(note)
    fig.suptitle(f"{title}: best lap {best.label}", fontsize=13)
    fig.text(0.5, 0.005, "  ".join(notes), ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_best_lap_trace(data: ExperimentData, results_dir: str) -> bool:
    """``best_lap_trace.png`` for a run; False when there is no lap to show.

    The tracked lap (``best_lap_trace.json.gz``) is shown when the run has one,
    else the fastest lap among the training traces.
    """
    centerline = load_centerline(data.track) if _HAS_MPL else None
    if centerline is None:
        return False
    sims = in_race_time(data).greedy_sims
    traced = laps_from_sims(sims, centerline)
    # results/ sits in the experiment folder; weights_file names it if results were written elsewhere.
    tracked = tracked_lap(os.path.dirname(os.path.abspath(results_dir)), centerline) or tracked_lap(
        os.path.dirname(data.weights_file) or ".", centerline
    )
    if tracked is not None:
        best, first = tracked, traced[1] if traced else tracked
    elif traced is not None:
        best, first = traced
    else:
        return False
    times = [s.finish_time_s for s in sims if s.finish_time_s is not None]
    note = ""
    if times and min(times) < best.lap_time_s - 0.015:
        note = f"The run's fastest lap ({min(times):.2f} s) was not kept in full; this is the fastest one that was."
    plot_lap_trace(best, first, centerline, os.path.join(results_dir, PLOT_NAME), data.experiment_name, note)
    return True


def plot_recording(directory: str, path: str | None = None, centerline: np.ndarray | None = None) -> str | None:
    """Race trace of the fastest recorded lap under *directory*; returns the file written, or None."""
    if not _HAS_MPL:
        logger.warning("matplotlib is not installed: no race trace figure")
        return None
    if centerline is None:
        episode = next(iter_episodes(directory), None)
        centerline = None if episode is None else load_centerline(episode.track)
    if centerline is None:
        return None
    laps = laps_from_recording(directory, centerline)
    if laps is None:
        return None
    path = path or os.path.join(directory, PLOT_NAME)
    plot_lap_trace(*laps, centerline, path, os.path.basename(os.path.normpath(directory)))
    return path


if __name__ == "__main__":
    import argparse

    import matplotlib

    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description="Draw the race trace of the fastest recorded lap.")
    parser.add_argument("directory", help="directory holding recordings/")
    parser.add_argument("--output", default=None, help=f"image file (default <directory>/{PLOT_NAME})")
    cli = parser.parse_args()
    written = plot_recording(cli.directory, cli.output)
    print(written or "no finished lap with a trace found")
