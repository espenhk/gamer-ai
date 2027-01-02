"""Aggregated analytics for long TMNF runs (issue #560).

Per-episode bars, lines and table rows stop being readable after a few hundred
episodes.  Everything here aggregates into a bounded number of windows / bins
or draws a bounded sample, so runtime and image size do not grow with run
length.  Only existing ``ExperimentData`` fields are read, so saved runs work
through ``redo_analytics.py``.

Plots that need a trajectory (overlay, speed map) use whichever episodes carry
a ``trace``; see ``docs/analytics.md`` for when that is populated.
"""

from __future__ import annotations

import dataclasses
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm
    from matplotlib.path import Path
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False

from framework.analytics import ExperimentData, GreedySimResult, RunTrace
from games.tmnf.tools.medal_times import MEDALS, track_medal_times
from games.tmnf.topdown import view_from_above

_TRACKS_DIR = os.path.join(os.path.dirname(__file__), "tracks")

# Upper bounds that keep cost and file size independent of run length.
_MAX_CURVE_POINTS = 300
_MAX_BINS = 100
_MAX_SCATTER = 2000
_MAX_TRACES = 150
_MAX_SPEED_TRACES = 200
_MAX_TRACE_POINTS = 400
_SPEED_SEGMENTS = 120
# A step between two trace samples this long (and far above the usual one) is a respawn.
_MIN_RESPAWN_JUMP_M = 40.0

# Okabe-Ito colours (distinguishable with colour-vision deficiency).
_BLUE = "#0072B2"
_VERMILLION = "#D55E00"
_GREEN = "#009E73"
_ORANGE = "#E69F00"
_PURPLE = "#CC79A7"
_SKY = "#56B4E9"
_GREY = "#999999"

LAP_TIME_NOTE = "Lap times are the game's finish times; before issue #599, taken at 98% centre-line progress."
# For a run in which every finished episode is marked as timed by the game.
GAME_TIME_NOTE = "Lap times are the game's own finish times."
_MEDAL_COLORS = {"bronze": "#8c5a2b", "silver": "#6e6e6e", "gold": "#b8860b", "author": "#1b7837"}
# How far (as a share of the plotted range) the time axis may grow downwards to show the next medal.
_MAX_MEDAL_EXTENSION = 0.5
# Places for the personal-best label (points from its episode to the label's bottom), in order of preference.
_PB_LABEL_OFFSETS = (-16, -28, 5, 17, -40, 29)
# Further places tried when the median curve is in the way of all of those.
_PB_LABEL_EXTRA_OFFSETS = (-22, -34, 11, 23, 41, 53)

_REASONS = {
    "finish": _GREEN,
    "crash": _VERMILLION,
    "hard_crash": _PURPLE,
    "no_progress": _ORANGE,
    "timeout": _SKY,
    "watchdog": _GREY,
}

# Outputs of this module, in report order.
PLOT_FILES = [
    ("Summary dashboard", "long_run_dashboard.png"),
    ("Learning curves", "learning_curves.png"),
    ("Track progress over training", "progress_heatmap.png"),
    ("Termination reasons over training", "termination_share.png"),
    ("Finish rate and finish times", "finish_progression.png"),
    ("Trajectories by training time", "trajectory_overlay.png"),
    ("Speed on track, early vs late", "speed_map.png"),
    ("Reward components over training", "reward_components_trend.png"),
    ("Accel / brake share over training", "action_mix_trend.png"),
]


def in_race_time(data: ExperimentData) -> ExperimentData:
    """Copy of *data* with every finish time in race-clock seconds.

    Sims saved before lap times were recorded hold wall-clock seconds at the
    game-speed multiplier; they are scaled by ``training_params["speed"]``.
    Already-converted and newer sims are marked and left alone.
    """
    speed = float((data.training_params or {}).get("speed") or 1.0)

    def convert(s: GreedySimResult) -> GreedySimResult:
        if s.finish_time_s is None or s.extra("finish_time_clock") == "race":
            return s
        extras = {**(s.game_extras or {}), "finish_time_clock": "race"}
        return dataclasses.replace(s, finish_time_s=s.finish_time_s * speed, game_extras=extras)

    return dataclasses.replace(data, greedy_sims=[convert(s) for s in data.greedy_sims])


@dataclass
class _Run:
    """Per-episode arrays extracted once from ``ExperimentData``."""

    name: str
    track: str | None
    sims: list
    episode: np.ndarray
    reward: np.ndarray
    progress: np.ndarray
    finished: np.ndarray
    finish_time: np.ndarray  # NaN where the episode did not finish
    steps: np.ndarray  # cumulative env steps
    hours: float  # greedy wall-clock hours, 0.0 if unknown

    @property
    def n(self) -> int:
        return len(self.sims)


def _extract(data: ExperimentData) -> _Run:
    data = in_race_time(data)
    sims = data.greedy_sims
    finish_time = np.array([np.nan if s.finish_time_s is None else s.finish_time_s for s in sims], dtype=float)
    laps = np.array([s.laps_completed or 0 for s in sims], dtype=float)
    return _Run(
        name=data.experiment_name,
        track=data.track,
        sims=sims,
        episode=np.arange(1, len(sims) + 1),
        reward=np.array([s.reward for s in sims], dtype=float),
        progress=laps + np.array([s.final_track_progress or 0.0 for s in sims], dtype=float),
        finished=~np.isnan(finish_time) | (laps > 0),
        finish_time=finish_time,
        steps=np.cumsum([s.total_steps for s in sims], dtype=float),
        hours=float((data.timings or {}).get("greedy_s") or 0.0) / 3600.0,
    )


def _bin_edges(n: int, max_bins: int = _MAX_BINS) -> np.ndarray:
    return np.unique(np.linspace(0, n, min(n, max_bins) + 1).astype(int))


def _window(n: int) -> int:
    return max(1, min(n, max(20, n // 50)))


def _windowed(values: np.ndarray) -> dict[str, np.ndarray]:
    """Mean / median / percentile bands in a centred window, at <= 300 points."""
    n = len(values)
    w = _window(n)
    centres = np.unique(np.linspace(0, n - 1, min(n, _MAX_CURVE_POINTS)).astype(int))
    rows = []
    for c in centres:
        lo = max(0, min(c - w // 2, n - w))
        chunk = values[lo : lo + w]
        rows.append([*np.percentile(chunk, [10, 25, 50, 75, 90]), chunk.mean()])
    arr = np.array(rows)
    keys = ["p10", "p25", "p50", "p75", "p90", "mean"]
    return {"idx": centres, **{k: arr[:, i] for i, k in enumerate(keys)}}


def _pb_indices(times: np.ndarray) -> list[int]:
    """Indices of episodes that set a new personal-best finish time."""
    best = np.inf
    out = []
    for i in np.flatnonzero(~np.isnan(times)):
        if times[i] < best:
            best = times[i]
            out.append(int(i))
    return out


def _sample(items: list, k: int) -> list:
    """At most *k* items, evenly spaced, always keeping first and last."""
    if len(items) <= k:
        return items
    return [items[i] for i in np.unique(np.linspace(0, len(items) - 1, k).astype(int))]


def _fmt_count(v: float, _pos: int = 0) -> str:
    if abs(v) >= 1e6:
        return f"{v / 1e6:g}M"
    if abs(v) >= 1e3:
        return f"{v / 1e3:g}k"
    return f"{v:g}"


def _count_axis(ax: Axes, axis: str = "x") -> None:
    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_formatter(FuncFormatter(_fmt_count))
    target.set_major_locator(MaxNLocator(7))


def _save(fig, results_dir: str, name: str) -> None:
    fig.savefig(os.path.join(results_dir, name), dpi=120, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Panels (shared by the standalone figures and the dashboard)
# ---------------------------------------------------------------------------


def _draw_curve(ax: Axes, x: np.ndarray, values: np.ndarray, ylabel: str, *, legend: bool = True) -> None:
    stats = _windowed(values)
    xs = x[stats["idx"]]
    ax.fill_between(xs, stats["p10"], stats["p90"], color=_BLUE, alpha=0.15, linewidth=0, label="10th-90th pct")
    ax.fill_between(xs, stats["p25"], stats["p75"], color=_BLUE, alpha=0.35, linewidth=0, label="25th-75th pct")
    ax.plot(xs, stats["p50"], color=_BLUE, linewidth=1.8, label="median")
    ax.plot(xs, stats["mean"], color="black", linewidth=1.0, linestyle=":", label="mean")
    best = np.maximum.accumulate(values)
    ax.plot(x[stats["idx"]], best[stats["idx"]], color=_VERMILLION, linewidth=1.6, linestyle="--", label="best so far")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    if legend:
        ax.legend(fontsize=8, loc="upper left")


def _draw_progress_heatmap(ax: Axes, run: _Run):
    edges = _bin_edges(run.n, min(_MAX_BINS, max(1, run.n // 20)))
    top = max(1.0, float(np.ceil(run.progress.max() * 10) / 10))
    y_edges = np.linspace(0.0, top, 26)
    hist = np.array(
        [np.histogram(np.clip(run.progress[a:b], 0, top), bins=y_edges)[0] / (b - a) for a, b in zip(edges, edges[1:])]
    ).T
    # Square-root colour scale: keeps rare outcomes visible next to the dominant one.
    mesh = ax.pcolormesh(edges, y_edges * 100, hist * 100, cmap="viridis", norm=PowerNorm(0.5, vmin=0))
    ax.set_xlabel("Episode")
    ax.set_ylabel("Progress where run ended (%, 100 = one lap)")
    _count_axis(ax)
    return mesh


def _draw_termination_share(ax: Axes, run: _Run) -> None:
    edges = _bin_edges(run.n, min(_MAX_BINS, max(1, run.n // 10)))
    reasons = np.array([s.termination_reason or "unknown" for s in run.sims])
    present = set(reasons)
    order = [r for r in _REASONS if r in present] + sorted(present - set(_REASONS))
    shares = np.array([[np.mean(reasons[a:b] == r) * 100 for a, b in zip(edges, edges[1:])] for r in order])
    centres = (edges[:-1] + edges[1:]) / 2
    if len(centres) == 1:
        centres = np.array([edges[0], edges[1]])
        shares = np.repeat(shares, 2, axis=1)
    else:
        centres[0], centres[-1] = edges[0], edges[-1]
    ax.stackplot(centres, shares, labels=order, colors=[_REASONS.get(r, _GREY) for r in order], linewidth=0)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0, 100)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Share of episodes (%)")
    _count_axis(ax)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=len(order), frameon=False)


def _draw_finish_rate(ax: Axes, run: _Run) -> None:
    w = _window(run.n)
    csum = np.concatenate([[0], np.cumsum(run.finished)])
    idx = np.unique(np.linspace(0, run.n - 1, min(run.n, _MAX_CURVE_POINTS)).astype(int))
    lo = np.clip(idx - w // 2, 0, run.n - w)
    rate = (csum[lo + w] - csum[lo]) / w * 100
    ax.plot(run.episode[idx], rate, color=_BLUE, linewidth=1.8)
    ax.set_ylim(-2, 102)
    ax.set_xlim(1, max(run.n, 2))
    ax.set_xlabel("Episode")
    ax.set_ylabel(f"Finish rate (%, {w}-episode window)")
    ax.grid(alpha=0.25)
    _count_axis(ax)


def all_game_timed(sims: Iterable[GreedySimResult]) -> bool:
    """True when no finish time in *sims* may be a 98% one (from before issue #599)."""
    return all(s.extra("finish_time_source") == "game" for s in sims if s.finish_time_s is not None)


def annotate_finish_times(ax: Axes, track: str | None, best: float, game_timed: bool = False) -> None:
    """Medal lines and the lap-timing note for an axes of lap times whose y limits are set.

    The lines carry their labels; call ``ax.legend()`` afterwards.

    Medals come from the track registry; tracks without any only get the note.
    A medal inside the plotted range is drawn there.  The range grows only
    downwards, to the fastest medal step not yet reached by *best*, and only if
    that is close; every other medal is listed under the axis instead, so the
    lap times are never squashed.
    """
    notes = [GAME_TIME_NOTE if game_timed else LAP_TIME_NOTE]
    medals = track_medal_times(track or "") or {}
    if medals:
        lo, hi = ax.get_ylim()
        span = hi - lo
        target = max((t for t in medals.values() if t < best), default=None)
        if target is not None and lo - _MAX_MEDAL_EXTENSION * span <= target < lo:
            lo = target - 0.05 * span
        ax.set_ylim(lo, hi)
        outside = []
        for name in (m for m in MEDALS if m in medals):
            t = medals[name]
            label = f"{name} {t:.2f} s"
            if not lo <= t <= hi:
                outside.append(label)
                continue
            # Named in the legend, which stays readable when medals are close together.
            ax.axhline(t, color=_MEDAL_COLORS[name], linewidth=1.1, linestyle="-.", zorder=1.5, label=label)
        if outside:
            notes.append("Medals off this scale: " + ", ".join(outside) + ".")
    ax.set_xlabel("\n".join([ax.get_xlabel(), *notes]))


def _clear_medal_lines(ax: Axes, note, y: float) -> None:
    """Move the label *note*, anchored at height *y*, off the medal lines (the dash-dotted ones)."""
    lo, hi = ax.get_ylim()
    points = ax.bbox.height * 72 / ax.figure.dpi / (hi - lo)  # per unit of y, before final layout
    lines = [(line.get_ydata()[0] - y) * points for line in ax.get_lines() if line.get_linestyle() == "-."]
    for bottom in _PB_LABEL_OFFSETS:
        inside = (y - lo) * points + bottom > 0
        if inside and not any(bottom - 2 < line < bottom + 12 for line in lines):
            note.set_position((-8, bottom))
            return


def _clear_median_curve(ax: Axes, note, median) -> None:
    """Move *note* to a place clear of both the *median* curve and the medal lines.

    Measures the drawn label, so call it once the figure has its final layout.
    The label stays where it is if it is already clear, or if no place is.
    """
    ax.figure.draw_without_rendering()
    curve = Path(median.get_transform().transform(median.get_xydata()))
    medals = [
        ax.transData.transform((0, line.get_ydata()[0]))[1] for line in ax.get_lines() if line.get_linestyle() == "-."
    ]
    margin = 2 * ax.figure.dpi / 72  # the label's white box and half a line width

    def is_clear() -> bool:
        box = note.get_window_extent().padded(margin)
        inside = ax.bbox.contains(box.x0, box.y0) and ax.bbox.contains(box.x1, box.y1)
        # A one-point median (drawn as a dot) has no segment to intersect.
        covered = curve.intersects_bbox(box, filled=False) or any(box.contains(*v) for v in curve.vertices)
        return inside and not covered and not any(box.y0 <= y <= box.y1 for y in medals)

    if is_clear():
        return
    fallback = note.get_position(), note.get_horizontalalignment()
    for dx, align in ((-8, "right"), (8, "left")):  # left of the episode, else right of it
        note.set_horizontalalignment(align)
        for bottom in (*_PB_LABEL_OFFSETS, *_PB_LABEL_EXTRA_OFFSETS):
            note.set_position((dx, bottom))
            if is_clear():
                return
    note.set_position(fallback[0])
    note.set_horizontalalignment(fallback[1])


def _draw_finish_times(ax: Axes, run: _Run):
    """Draw the panel; return ``(label, median line)`` for :func:`_clear_median_curve`, or None."""
    done = np.flatnonzero(~np.isnan(run.finish_time))
    ax.set_xlim(1, max(run.n, 2))
    ax.set_xlabel("Episode")
    ax.set_ylabel("Race time (s), lower is better")
    _count_axis(ax)
    if not len(done):
        note = "No finished episodes yet"
        if run.finished.any():
            note = "Laps completed, but no lap times were recorded"
        ax.text(0.5, 0.5, note, ha="center", va="center", transform=ax.transAxes)
        return None
    shown = _sample(list(done), _MAX_SCATTER)
    ax.scatter(run.episode[shown], run.finish_time[shown], s=6, color=_GREY, alpha=0.35, label="finishes (sample)")
    edges = _bin_edges(run.n, 50)
    mid, med = [], []
    for a, b in zip(edges, edges[1:]):
        chunk = run.finish_time[a:b]
        if np.any(~np.isnan(chunk)):
            mid.append((a + b) / 2)
            med.append(np.nanmedian(chunk))
    (median,) = ax.plot(mid, med, color=_BLUE, linewidth=1.8, marker="." if len(mid) < 3 else None, label="median")
    pbs = _pb_indices(run.finish_time)
    xs = run.episode[pbs].tolist() + [run.n]
    ys = run.finish_time[pbs].tolist()
    ax.step(xs, ys + [ys[-1]], where="post", color=_VERMILLION, linewidth=1.6, label="personal best")
    marks = _sample(pbs, 40)
    ax.scatter(run.episode[marks], run.finish_time[marks], marker="*", s=80, color=_VERMILLION, zorder=4)
    last = pbs[-1]
    note = ax.annotate(
        f"PB {run.finish_time[last]:.2f}s @ ep {run.episode[last]:,}",
        (run.episode[last], run.finish_time[last]),
        xytext=(-8, _PB_LABEL_OFFSETS[0]),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8,
        color=_VERMILLION,
        fontweight="bold",
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 1},
    )
    lo, hi = run.finish_time[last], np.percentile(run.finish_time[done], 99)
    pad = max(0.5, (hi - lo) * 0.15)
    ax.set_ylim(lo - pad, hi + pad)
    annotate_finish_times(ax, run.track, lo, all_game_timed(run.sims))
    _clear_medal_lines(ax, note, lo)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="upper right", ncol=2)
    return note, median


# ---------------------------------------------------------------------------
# Track geometry
# ---------------------------------------------------------------------------


def load_centerline(track: str) -> np.ndarray | None:
    """``(N, 2)`` world (x, z) centerline for *track*, or ``None`` if not shipped."""
    stem = re.sub(r"_centerline$", "", os.path.basename(track or ""))
    if not stem:
        return None
    for name in (f"{stem}.npy", f"{stem}_centerline.npy"):
        path = os.path.join(_TRACKS_DIR, name)
        if os.path.exists(path):
            return np.load(path)[:, [0, 2]].astype(float)
    return None


def _traced(run: _Run) -> list[tuple[int, RunTrace]]:
    """``(episode, trace)`` for every episode that kept a usable trajectory."""
    out = []
    for i, s in enumerate(run.sims):
        t = s.trace
        if t is not None and len(t.pos_x) >= 2 and (any(t.pos_x) or any(t.pos_z)):
            out.append((i + 1, t))
    return out


def split_respawns(pos_x: list, pos_z: list) -> list[np.ndarray]:
    """Split a trajectory into ``(N, 2)`` segments wherever the car was respawned."""
    path = np.column_stack([pos_x, pos_z]).astype(float)
    if len(path) < 2:
        return [path]
    step = np.linalg.norm(np.diff(path, axis=0), axis=1)
    jumps = np.flatnonzero(step > max(_MIN_RESPAWN_JUMP_M, 6 * float(np.median(step))))
    return np.split(path, jumps + 1)


def _path(trace: RunTrace) -> np.ndarray:
    """Downsampled ``(N, 2)`` path with a NaN row at each respawn, which breaks the line."""
    segments = split_respawns(trace.pos_x, trace.pos_z)
    stride = max(1, len(trace.pos_x) // _MAX_TRACE_POINTS)
    gap = np.full((1, 2), np.nan)
    parts: list[np.ndarray] = []
    for segment in segments:
        parts += [segment[:-1:stride], segment[-1:], gap]
    return np.concatenate(parts[:-1])


def _age_cmap():
    """Red (start of training) to green (end of training), as requested in #560."""
    return LinearSegmentedColormap.from_list("train_age", ["#c0392b", "#f1c40f", "#1e8449"])


def _draw_track(ax: Axes, centerline: np.ndarray | None) -> None:
    if centerline is not None:
        ax.plot(centerline[:, 0], centerline[:, 1], color="#dddddd", linewidth=9, solid_capstyle="round", zorder=1)
        ax.plot(*centerline[0], "s", color="black", markersize=7, zorder=5)
    view_from_above(ax)
    ax.set_xticks([])
    ax.set_yticks([])


def _draw_trajectories(
    ax: Axes, traces: list, n_episodes: int, centerline: np.ndarray | None, *, k: int = _MAX_TRACES, ends: bool = False
):
    cmap, norm = _age_cmap(), Normalize(1, max(n_episodes, 2))
    _draw_track(ax, centerline)
    shown = _sample(traces, k)
    paths = [_path(t) for _, t in shown]
    colors = [cmap(norm(ep)) for ep, _ in shown]
    ax.add_collection(LineCollection(paths, colors=colors, linewidths=0.9, alpha=0.6, zorder=2))
    if ends and paths:
        pts = np.array([p[-1] for p in paths])
        ax.scatter(pts[:, 0], pts[:, 1], s=14, c=colors, edgecolors="black", linewidths=0.3, zorder=3)
    ax.autoscale_view()
    return ScalarMappable(norm=norm, cmap=cmap)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def plot_learning_curves(data: ExperimentData, results_dir: str) -> None:
    """Windowed reward / progress / canonical score vs episodes and env steps."""
    if not _HAS_MPL or not data.greedy_sims:
        return
    run = _extract(data)
    rows = [("Episode reward", run.reward), ("Track progress (laps)", run.progress)]
    canon = [s.canonical_score for s in run.sims]
    if all(c is not None for c in canon):
        rows.append(("Canonical score", np.array(canon, dtype=float)))
    fig, axes = plt.subplots(len(rows), 2, figsize=(14, 3.6 * len(rows)), sharey="row", squeeze=False)
    for r, (label, values) in enumerate(rows):
        _draw_curve(axes[r][0], run.episode, values, label, legend=r == 0)
        _draw_curve(axes[r][1], run.steps, values, "", legend=False)
        for ax, xlabel in ((axes[r][0], "Episode"), (axes[r][1], "Env steps")):
            ax.set_xlabel(xlabel)
            _count_axis(ax)
    total = float(run.steps[-1])
    if run.hours > 0 and total > 0:
        # No per-episode timestamps are stored: apportion greedy time by steps.
        per_step = run.hours / total
        top = axes[0][1].secondary_xaxis("top", functions=(lambda s: s * per_step, lambda h: h / per_step))
        top.set_xlabel("Approx. wall-clock hours (greedy time split by steps)", fontsize=9)
    fig.suptitle(f"{run.name}: learning curves ({run.n:,} episodes, {_window(run.n):,}-episode window)")
    fig.tight_layout()
    _save(fig, results_dir, "learning_curves.png")


def plot_progress_heatmap(data: ExperimentData, results_dir: str) -> None:
    """Distribution of where episodes ended, per training bin."""
    if not _HAS_MPL or not data.greedy_sims:
        return
    run = _extract(data)
    fig, ax = plt.subplots(figsize=(12, 5))
    mesh = _draw_progress_heatmap(ax, run)
    fig.colorbar(mesh, ax=ax, label="Share of episodes in bin (%, square-root scale)")
    ax.set_title(f"{run.name}: where runs end, over training")
    fig.tight_layout()
    _save(fig, results_dir, "progress_heatmap.png")


def plot_termination_share(data: ExperimentData, results_dir: str) -> None:
    """Termination-reason share over training."""
    if not _HAS_MPL or not data.greedy_sims:
        return
    run = _extract(data)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    _draw_termination_share(ax, run)
    ax.set_title(f"{run.name}: why episodes ended, over training")
    fig.tight_layout()
    _save(fig, results_dir, "termination_share.png")


def plot_finish_progression(data: ExperimentData, results_dir: str) -> None:
    """Finish rate and finish times with personal bests; no-op without finishes."""
    if not _HAS_MPL or not data.greedy_sims:
        return
    run = _extract(data)
    if not run.finished.any():
        return
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    _draw_finish_rate(top, run)
    top.set_xlabel("")
    placed = _draw_finish_times(bottom, run)
    top.set_title(f"{run.name}: finish rate and finish time ({int(run.finished.sum()):,} finishes)")
    fig.tight_layout()
    if placed:
        _clear_median_curve(bottom, *placed)
    _save(fig, results_dir, "finish_progression.png")


def plot_trajectory_overlay(data: ExperimentData, results_dir: str) -> None:
    """Sampled trajectories coloured red (early) to green (late), plus per-quarter panels."""
    if not _HAS_MPL or not data.greedy_sims:
        return
    run = _extract(data)
    traces = _traced(run)
    if not traces:
        return
    centerline = load_centerline(data.track)
    fig = plt.figure(figsize=(16, 9), layout="constrained")
    grid = fig.add_gridspec(2, 4, width_ratios=[1.3, 1.3, 1, 1])
    main = fig.add_subplot(grid[:, :2])
    mappable = _draw_trajectories(main, traces, run.n, centerline)
    best = max(range(run.n), key=lambda i: run.sims[i].reward)
    best_trace = run.sims[best].trace
    if best_trace is not None and len(best_trace.pos_x) >= 2:
        p = _path(best_trace)
        main.plot(p[:, 0], p[:, 1], color="black", linewidth=1.6, label=f"best reward (ep {best + 1:,})", zorder=4)
        main.legend(fontsize=9, loc="best")
    main.set_title(f"{min(len(traces), _MAX_TRACES)} of {len(traces):,} recorded paths (square = start)")
    for q, cell in enumerate([grid[0, 2], grid[0, 3], grid[1, 2], grid[1, 3]]):
        lo, hi = run.n * q // 4, run.n * (q + 1) // 4
        ax = fig.add_subplot(cell)
        _draw_trajectories(ax, [t for t in traces if lo < t[0] <= hi], run.n, centerline, k=40, ends=True)
        ax.set_title(f"Episodes {lo + 1:,}-{hi:,} (dot = run end)", fontsize=10)
    bar = fig.colorbar(mappable, ax=main, orientation="horizontal", shrink=0.8, pad=0.02)
    bar.set_label("Episode (red = start of training, green = end)")
    bar.ax.xaxis.set_major_formatter(FuncFormatter(_fmt_count))
    fig.suptitle(f"{run.name}: trajectories by training time")
    _save(fig, results_dir, "trajectory_overlay.png")


def _speed_per_point(traces: list, points: np.ndarray) -> np.ndarray:
    """Mean speed (m/s) of the samples nearest to each of *points*, in track order.

    Gaps between visited points (sparse sampling) are interpolated; points
    beyond the furthest one visited stay NaN.
    """
    total = np.zeros(len(points))
    count = np.zeros(len(points))
    for _, t in _sample(traces, _MAX_SPEED_TRACES):
        m = min(len(t.pos_x), len(t.speed_trace))
        stride = max(1, m // _MAX_TRACE_POINTS)
        pos = np.column_stack([t.pos_x[:m:stride], t.pos_z[:m:stride]])
        speed = np.asarray(t.speed_trace[:m:stride], dtype=float)
        nearest = ((pos[:, None, :] - points[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
        np.add.at(total, nearest, speed)
        np.add.at(count, nearest, 1)
    out = np.full(len(points), np.nan)
    seen = np.flatnonzero(count)
    if len(seen):
        span = np.arange(seen[0], seen[-1] + 1)
        out[span] = np.interp(span, seen, total[seen] / count[seen])
    return out


def plot_speed_map(data: ExperimentData, results_dir: str) -> None:
    """Speed along the track for the first vs last fifth of training, and the change."""
    if not _HAS_MPL or not data.greedy_sims:
        return
    run = _extract(data)
    traces = [(ep, t) for ep, t in _traced(run) if t.speed_trace]
    cut = max(1, run.n // 5)
    early = [t for t in traces if t[0] <= cut]
    late = [t for t in traces if t[0] > run.n - cut]
    if not early or not late:
        return
    centerline = load_centerline(data.track)
    if centerline is None:
        longest = max((t for _, t in traces), key=lambda t: len(t.pos_x))
        centerline = max(split_respawns(longest.pos_x, longest.pos_z), key=len)
    keep = np.unique(np.linspace(0, len(centerline) - 1, min(len(centerline), _SPEED_SEGMENTS)).astype(int))
    points = centerline[keep]
    speeds = [_speed_per_point(early, points) * 3.6, _speed_per_point(late, points) * 3.6]
    delta = speeds[1] - speeds[0]
    segments = np.stack([points[:-1], points[1:]], axis=1)
    finite = np.concatenate([s[~np.isnan(s)] for s in speeds])
    span = np.nanmax(np.abs(delta)) if np.any(~np.isnan(delta)) else 1.0
    panels = [
        (speeds[0], f"Early (first {cut:,} episodes)", "viridis", Normalize(finite.min(), finite.max()), "km/h"),
        (speeds[1], f"Late (last {cut:,} episodes)", "viridis", Normalize(finite.min(), finite.max()), "km/h"),
        (delta, "Change (late minus early)", "PuOr", Normalize(-span, span), "km/h, purple = faster late"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17, 7), layout="constrained")
    for ax, (values, title, cmap, norm, label) in zip(axes, panels):
        _draw_track(ax, None)
        ax.plot(points[:, 0], points[:, 1], color="#cccccc", linewidth=7, zorder=1)
        seg_values = np.ma.masked_invalid((values[:-1] + values[1:]) / 2)
        lines = LineCollection(segments, cmap=cmap, norm=norm, linewidths=4.5, zorder=2)
        lines.set_array(seg_values)
        ax.add_collection(lines)
        ax.plot(*points[0], "s", color="black", markersize=7, zorder=5)
        ax.autoscale_view()
        ax.set_title(title)
        fig.colorbar(lines, ax=ax, orientation="horizontal", label=label, pad=0.02)
    fig.suptitle(f"{run.name}: speed on track (grey = not reached)")
    _save(fig, results_dir, "speed_map.png")


def _binned_means(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.array([values[a:b].mean() for a, b in zip(edges, edges[1:])])


def plot_reward_components_trend(data: ExperimentData, results_dir: str) -> None:
    """Mean reward-component total per training bin, one small panel per component."""
    if not _HAS_MPL:
        return
    sims = data.greedy_sims
    keys = list(dict.fromkeys(k for s in sims for k in (s.reward_components or {})))
    series = {k: np.array([(s.reward_components or {}).get(k, 0.0) for s in sims], dtype=float) for k in keys}
    keys = [k for k in keys if np.any(series[k] != 0)]
    if not keys:
        return
    edges = _bin_edges(len(sims))
    centres = (edges[:-1] + edges[1:]) / 2
    cols = min(3, len(keys))
    rows = -(-len(keys) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.8 * cols, 2.8 * rows), sharex=True, squeeze=False)
    for ax, key in zip(axes.flat, keys):
        ax.plot(centres, _binned_means(series[key], edges), color=_BLUE, linewidth=1.6)
        ax.axhline(0, color="black", linewidth=0.6, linestyle="--")
        ax.set_title(key, fontsize=10)
        ax.grid(alpha=0.25)
        _count_axis(ax)
    for ax in axes.flat[len(keys) :]:
        ax.set_visible(False)
    fig.supxlabel("Episode")
    fig.supylabel("Mean component total per episode")
    fig.suptitle(f"{data.experiment_name}: reward components over training")
    fig.tight_layout()
    _save(fig, results_dir, "reward_components_trend.png")


def plot_action_mix_trend(data: ExperimentData, results_dir: str) -> None:
    """Accel / brake share of steps per training bin; no-op if not recorded."""
    if not _HAS_MPL or not data.greedy_sims:
        return
    counts = np.array([s.throttle_counts for s in data.greedy_sims], dtype=float)
    if not counts.any():  # e.g. SB3 runs, which do not classify actions
        return
    edges = _bin_edges(len(counts))
    centres = (edges[:-1] + edges[1:]) / 2
    totals = np.array([counts[a:b].sum() for a, b in zip(edges, edges[1:])])
    fig, ax = plt.subplots(figsize=(12, 4))
    for column, label, color, style in ((2, "accel", _BLUE, "-"), (0, "brake only", _VERMILLION, "--")):
        part = np.array([counts[a:b, column].sum() for a, b in zip(edges, edges[1:])])
        ax.plot(centres, 100 * part / np.maximum(totals, 1), color=color, linestyle=style, label=label, linewidth=1.8)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Share of steps (%)")
    ax.set_title(f"{data.experiment_name}: accel / brake share over training")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    _count_axis(ax)
    fig.tight_layout()
    _save(fig, results_dir, "action_mix_trend.png")


def _headline(run: _Run) -> str:
    last = max(1, run.n // 10)
    parts = [f"{run.n:,} episodes", f"{_fmt_count(float(f'{run.steps[-1]:.3g}'))} env steps"]
    if run.hours > 0:
        parts.append(f"{run.hours:.1f} h")
    parts.append(f"finish rate (last 10%) {run.finished[-last:].mean():.0%}")
    if np.any(~np.isnan(run.finish_time)):
        parts.append(f"PB {np.nanmin(run.finish_time):.2f} s")
    else:
        parts.append(f"best progress {run.progress.max():.0%}")
    return "  |  ".join(parts)


def plot_long_run_dashboard(data: ExperimentData, results_dir: str) -> None:
    """One figure that answers "how did the run go?"."""
    if not _HAS_MPL or not data.greedy_sims:
        return
    run = _extract(data)
    fig, axes = plt.subplots(3, 2, figsize=(15, 14), layout="constrained")
    _draw_curve(axes[0][0], run.episode, run.reward, "Episode reward")
    axes[0][0].set_xlabel("Episode")
    _count_axis(axes[0][0])
    axes[0][0].set_title("Reward")

    mesh = _draw_progress_heatmap(axes[0][1], run)
    fig.colorbar(mesh, ax=axes[0][1], label="% of episodes in bin (square-root scale)")
    axes[0][1].set_title("Where runs end")

    _draw_termination_share(axes[1][0], run)
    axes[1][0].set_title("Why runs end")

    _draw_finish_rate(axes[1][1], run)
    axes[1][1].set_title("Finish rate")

    placed = _draw_finish_times(axes[2][0], run)
    axes[2][0].set_title("Finish time and personal bests")

    traces = _traced(run)
    ax = axes[2][1]
    if traces:
        mappable = _draw_trajectories(ax, traces, run.n, load_centerline(data.track), k=80)
        bar = fig.colorbar(mappable, ax=ax, label="Episode (red early, green late)")
        bar.ax.yaxis.set_major_formatter(FuncFormatter(_fmt_count))
    else:
        ax.text(0.5, 0.5, "No trajectories recorded", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    ax.set_title("Paths by training time")
    fig.suptitle(f"{run.name}\n{_headline(run)}", fontsize=13)
    if placed:
        _clear_median_curve(axes[2][0], *placed)
    _save(fig, results_dir, "long_run_dashboard.png")


# ---------------------------------------------------------------------------
# summary.md
# ---------------------------------------------------------------------------


def _phase_table(run: _Run) -> list[str]:
    lines = [
        "| Episodes | Env steps at end | Median reward | Median progress | Finish rate | Best finish |\n",
        "|----------|------------------|---------------|-----------------|-------------|-------------|\n",
    ]
    edges = _bin_edges(run.n, 10)
    for a, b in zip(edges, edges[1:]):
        times = run.finish_time[a:b]
        best = f"{np.nanmin(times):.2f} s" if np.any(~np.isnan(times)) else "-"
        lines.append(
            f"| {a + 1:,}-{b:,} | {int(run.steps[b - 1]):,} | {np.median(run.reward[a:b]):+.1f} "
            f"| {np.median(run.progress[a:b]):.0%} | {run.finished[a:b].mean():.0%} | {best} |\n"
        )
    return lines


def _best_episodes_table(run: _Run) -> list[str]:
    lines = [
        "| Episode | Reward | Progress | Finish time | Reason |\n",
        "|---------|--------|----------|-------------|--------|\n",
    ]
    top = sorted(range(run.n), key=lambda i: -run.sims[i].reward)[:10]
    for i in top:
        s = run.sims[i]
        ft = f"{s.finish_time_s:.2f} s" if s.finish_time_s is not None else "-"
        lines.append(
            f"| {i + 1:,} | {s.reward:+.1f} | {run.progress[i]:.0%} | {ft} | {s.termination_reason or '-'} |\n"
        )
    return lines


def summary_markdown(data: ExperimentData, results_dir: str) -> str:
    """Concise text overview of the greedy phase, linking the plots that exist."""
    run = _extract(data)
    lines = [f"# {run.name}: run summary\n\n"]
    if data.track:
        lines.append(f"Track: {data.track}\n\n")
    lines.append(_headline(run).replace("  |  ", " · ") + "\n\n")
    if os.path.exists(os.path.join(results_dir, "long_run_dashboard.png")):
        lines.append("![Summary dashboard](long_run_dashboard.png)\n\n")
    lines += ["## Progress by tenth of training\n\n", *_phase_table(run), "\n"]
    pbs = _pb_indices(run.finish_time)
    if pbs:
        lines.append("## Latest personal bests\n\n| Episode | Finish time |\n|---------|-------------|\n")
        lines += [f"| {i + 1:,} | {run.finish_time[i]:.2f} s |\n" for i in pbs[-10:]]
        lines.append("\n")
    lines += ["## Best episodes by reward\n\n", *_best_episodes_table(run), "\n## Plots\n\n"]
    lines += [f"- [{title}]({name})\n" for title, name in PLOT_FILES if os.path.exists(os.path.join(results_dir, name))]
    traced = len(_traced(run))
    if run.finished.any():
        lines.append("\nFinish times are in race seconds (best lap of the episode).\n")
    if traced < run.n:
        lines.append(f"\nTrajectories were recorded for {traced:,} of {run.n:,} episodes.\n")
    return "".join(lines)


def save_long_run_plots(data: ExperimentData, results_dir: str) -> None:
    """Write every aggregated plot plus ``summary.md``; no-op without greedy sims."""
    if not data.greedy_sims:
        return
    plot_long_run_dashboard(data, results_dir)
    plot_learning_curves(data, results_dir)
    plot_progress_heatmap(data, results_dir)
    plot_termination_share(data, results_dir)
    plot_finish_progression(data, results_dir)
    plot_trajectory_overlay(data, results_dir)
    plot_speed_map(data, results_dir)
    plot_reward_components_trend(data, results_dir)
    plot_action_mix_trend(data, results_dir)
    with open(os.path.join(results_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary_markdown(data, results_dir).rstrip("\n") + "\n")
