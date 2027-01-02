"""TMNF-specific analytics plots.

These plots use TMNF-only concepts: bird's-eye position traces (pos_x / pos_z),
throttle-state traces, and WeightedLinearPolicy weight heatmaps / evolution charts.

Entry point called by save_experiment_results():
    save_tmnf_plots(data: ExperimentData, results_dir: str) -> None
"""

from __future__ import annotations

import logging
import os

import matplotlib
import numpy as np
import yaml

try:
    import sys

    import matplotlib.cm as cm
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    if "plt" not in sys.modules:
        matplotlib.use("Agg")  # prevent TkAgg GC-from-daemon-thread crashes between experiments
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False

from framework.analytics import (
    ExperimentData,
    GameAnalytics,
    _cold_start_table_md,
    _greedy_table_md,
    _probe_table_md,
    _summary_md,
    _task_metrics_table_md,
    _timings_md,
    plot_cold_start_rewards,
    plot_greedy_rewards,
    plot_probe_rewards,
    plot_reward_components,
    plot_reward_trajectory,
    plot_task_metrics,
    sample_note_md,
)
from framework.analytics import (
    save_grid_summary as _framework_save_grid_summary,
)
from games.tmnf.lap_trace import PLOT_NAME as LAP_TRACE_PLOT
from games.tmnf.lap_trace import plot_best_lap_trace
from games.tmnf.long_run_plots import (
    PLOT_FILES,
    all_game_timed,
    annotate_finish_times,
    in_race_time,
    save_long_run_plots,
    split_respawns,
)
from games.tmnf.obs_spec import OBS_NAMES
from games.tmnf.topdown import view_from_above

logger = logging.getLogger(__name__)

# Above this many greedy sims the per-sim plots and table are unreadable (and
# their images grow with run length), so only the aggregated ones are written.
LONG_RUN_SIMS = 1000


def _plot_path(ax: Axes, trace, **kwargs) -> None:
    """Draw a trajectory, breaking the line where the car was respawned."""
    for i, segment in enumerate(split_respawns(trace.pos_x, trace.pos_z)):
        ax.plot(segment[:, 0], segment[:, 1], **(kwargs if i == 0 else {**kwargs, "label": None}))


def _save(fig: Figure, path: str) -> None:
    if not _HAS_MPL:
        return
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


_THROTTLE_COLORS = ["#c0392b", "#95a5a6", "#27ae60"]


# ---------------------------------------------------------------------------
# Throttle / position helpers
# ---------------------------------------------------------------------------


def _plot_throttle_trace(ax: Axes, throttle_state: list, title: str, every: int = 1) -> None:
    """*every*: env steps per ``throttle_state`` entry (``RunTrace.throttle_every``)."""
    if not _HAS_MPL:
        return
    steps = range(0, len(throttle_state) * every, every)
    accel = [t[0] for t in throttle_state]
    brake = [t[1] for t in throttle_state]
    ax.plot(steps, accel, color="#27ae60", linewidth=0.8, alpha=0.85, label="accel")
    ax.plot(steps, brake, color="#c0392b", linewidth=0.8, alpha=0.85, label="brake")
    ax.set_ylim(-0.05, 1.1)
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("Step")
    ax.set_ylabel("Value")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8, loc="upper right")


# ---------------------------------------------------------------------------
# Probe paths
# ---------------------------------------------------------------------------


def _best_run_figure(trace, color: str, analytics: GameAnalytics | None):
    """Build the best-run figure: path panel and/or throttle panel, per capability flags.

    Returns ``None`` when the trace has nothing the game supports plotting.
    """
    show_path = analytics is None or analytics.supports_path
    show_thr = (analytics is None or analytics.supports_throttle) and bool(trace.throttle_state)
    if show_path and not trace.pos_x:
        return None
    if not show_path and not show_thr:
        return None
    if not (show_path or show_thr):
        return None
    n = int(show_path) + int(show_thr)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 6))
    axes = [axes] if n == 1 else list(axes)
    if show_path:
        ax_path = axes.pop(0)
        _plot_path(ax_path, trace, color=color, linewidth=1.4)
        ax_path.plot(trace.pos_x[0], trace.pos_z[0], "o", color=color, markersize=6)
        ax_path.set_title("Path (bird's eye)")
        ax_path.set_xlabel("World X")
        ax_path.set_ylabel("World Z")
        view_from_above(ax_path)
    if show_thr:
        title = f"Throttle/brake  (reward {trace.total_reward:+.1f})"
        _plot_throttle_trace(axes.pop(0), trace.throttle_state, title, trace.throttle_every)
    return fig


def plot_probe_paths(data: ExperimentData, results_dir: str, analytics: GameAnalytics | None = None) -> None:
    if not _HAS_MPL:
        return
    if analytics is not None and not analytics.supports_path:
        return
    probes = [p for p in sorted(data.probe_results, key=lambda p: p.action_idx) if p.trace and p.trace.pos_x]
    if not probes:
        return

    fig, ax = plt.subplots(figsize=(8, 8))
    colors = cm.tab10(np.linspace(0, 1, len(probes)))
    for p, color in zip(probes, colors):
        _plot_path(ax, p.trace, color=color, linewidth=1.2, label=p.action_name, alpha=0.85)
        ax.plot(p.trace.pos_x[0], p.trace.pos_z[0], "o", color=color, markersize=5)
    ax.set_title(f"{data.experiment_name} — Probe Phase: Paths (bird's eye)")
    ax.set_xlabel("World X")
    ax.set_ylabel("World Z")
    ax.legend(fontsize=8)
    view_from_above(ax)
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "probe_paths.png"))


# ---------------------------------------------------------------------------
# Cold-start best run
# ---------------------------------------------------------------------------


def plot_cold_start_best_run(data: ExperimentData, results_dir: str, analytics: GameAnalytics | None = None) -> None:
    if not _HAS_MPL:
        return
    best_sim = None
    best_r = float("-inf")
    for restart in data.cold_start_restarts:
        for s in restart.sims:
            if s.reward > best_r:
                best_r = s.reward
                best_sim = s
    if best_sim is None or not best_sim.trace:
        return

    fig = _best_run_figure(best_sim.trace, "#9b59b6", analytics)
    if fig is None:
        return
    fig.suptitle(f"{data.experiment_name} — Cold-Start Best Run", fontsize=11)
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "cold_start_best_run.png"))


def plot_cold_start_action_dist(data: ExperimentData, results_dir: str, analytics: GameAnalytics | None = None) -> None:
    if not _HAS_MPL:
        return
    if analytics is not None and not analytics.supports_throttle:
        return
    restarts = data.cold_start_restarts
    xs = [r.restart for r in restarts]
    accel_pcts, brake_pcts = [], []
    for r in restarts:
        total_b = total_c = total_a = 0
        for s in r.sims:
            b, c, a = s.throttle_counts
            total_b += b
            total_c += c
            total_a += a
        total = total_b + total_c + total_a or 1
        accel_pcts.append(100 * total_a / total)
        brake_pcts.append(100 * total_b / total)

    fig, ax = plt.subplots(figsize=(max(6, len(xs) * 0.8), 5))
    ax.plot(xs, accel_pcts, color=_THROTTLE_COLORS[2], linewidth=1.8, marker="o", markersize=4, label="accel %")
    ax.plot(xs, brake_pcts, color=_THROTTLE_COLORS[0], linewidth=1.8, marker="o", markersize=4, label="brake %")
    ax.set_title(f"{data.experiment_name} — Cold-Start: Accel / Brake % per Restart")
    ax.set_xlabel("Restart")
    ax.set_ylabel("% Steps (threshold ≥ 0.5)")
    ax.set_xticks(xs)
    ax.set_ylim(0, 100)
    ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "cold_start_action_dist.png"))


# ---------------------------------------------------------------------------
# Greedy best run
# ---------------------------------------------------------------------------


def plot_greedy_best_run(data: ExperimentData, results_dir: str, analytics: GameAnalytics | None = None) -> None:
    if not _HAS_MPL:
        return
    if not data.greedy_sims:
        return
    best = max(data.greedy_sims, key=lambda s: s.reward)
    trace = best.trace
    if not trace:
        return

    fig = _best_run_figure(trace, "#e67e22", analytics)
    if fig is None:
        return
    fig.suptitle(f"{data.experiment_name} — Greedy Best Run (sim {best.sim})", fontsize=11)
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "greedy_best_run.png"))


def plot_greedy_action_dist(data: ExperimentData, results_dir: str, analytics: GameAnalytics | None = None) -> None:
    if not _HAS_MPL:
        return
    if analytics is not None and not analytics.supports_throttle:
        return
    sims = data.greedy_sims
    xs = [s.sim for s in sims]
    accel_pcts, brake_pcts = [], []
    for s in sims:
        b, c, a = s.throttle_counts
        total = (b + c + a) or 1
        accel_pcts.append(100 * a / total)
        brake_pcts.append(100 * b / total)

    fig, ax = plt.subplots(figsize=(max(8, len(xs) * 0.15), 5))
    ax.plot(xs, accel_pcts, color=_THROTTLE_COLORS[2], linewidth=1.2, alpha=0.85, label="accel %")
    ax.plot(xs, brake_pcts, color=_THROTTLE_COLORS[0], linewidth=1.2, alpha=0.85, label="brake %")
    ax.set_title(f"{data.experiment_name} — Greedy Phase: Accel / Brake % per Sim")
    ax.set_xlabel("Simulation")
    ax.set_ylabel("% Steps (threshold ≥ 0.5)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "greedy_action_dist.png"))


def plot_greedy_progress(data: ExperimentData, results_dir: str) -> None:
    if not _HAS_MPL:
        return
    sims = data.greedy_sims
    xs = [s.sim for s in sims]
    ys = [s.laps_completed + s.final_track_progress for s in sims]

    running_best = 0.0
    best_so_far = []
    for y in ys:
        running_best = max(running_best, y)
        best_so_far.append(running_best)

    improvement_xs = [s.sim for s in sims if s.improved]
    improvement_ys = [s.laps_completed + s.final_track_progress for s in sims if s.improved]

    fig, ax = plt.subplots(figsize=(max(8, len(xs) * 0.15), 5))
    ax.scatter(xs, ys, color="#95a5a6", s=18, alpha=0.7, zorder=2, label="candidate progress")
    ax.step(xs, best_so_far, where="post", color="#e67e22", linewidth=2.0, zorder=3, label="best so far")
    ax.scatter(improvement_xs, improvement_ys, color="#27ae60", s=60, zorder=4, marker="^", label="improvement")

    max_prog = max(ys) if ys else 1.0
    for lap in range(1, int(max_prog) + 2):
        if lap <= max_prog + 0.1:
            ax.axhline(lap, color="#bdc3c7", linestyle="--", linewidth=0.8, zorder=1)
            ax.text(xs[-1] + 0.3, lap, f"lap {lap}", va="center", fontsize=7, color="#7f8c8d")

    ax.set_title(f"{data.experiment_name} — Greedy Phase: Track Progress per Sim")
    ax.set_xlabel("Simulation")
    ax.set_ylabel("Effective progress (laps + fraction)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "greedy_progress.png"))


def plot_greedy_canonical(data: ExperimentData, results_dir: str) -> None:
    """Per-experiment canonical score (config-independent) over greedy sims.

    Same structure as plot_greedy_rewards but for compute_canonical_score
    output. No-op when no greedy sim has a canonical score.
    """
    if not _HAS_MPL:
        return
    sims = [s for s in data.greedy_sims if s.canonical_score is not None]
    if not sims:
        return

    xs = [s.sim for s in sims]
    scores = [s.canonical_score for s in sims]

    best_so_far = []
    running_best = float("-inf")
    for s in scores:
        running_best = max(running_best, s)
        best_so_far.append(running_best)

    improvement_xs = [s.sim for s in sims if s.improved]
    improvement_ys = [s.canonical_score for s in sims if s.improved]

    fig, ax = plt.subplots(figsize=(max(8, len(xs) * 0.15), 5))
    ax.scatter(xs, scores, color="#95a5a6", s=18, alpha=0.7, zorder=2, label="candidate canonical score")
    ax.step(xs, best_so_far, where="post", color="#8e44ad", linewidth=2.0, zorder=3, label="best so far")
    ax.scatter(improvement_xs, improvement_ys, color="#27ae60", s=60, zorder=4, marker="^", label="improvement")
    ax.set_title(f"{data.experiment_name} — Greedy Phase: Canonical Score per Simulation")
    ax.set_xlabel("Simulation")
    ax.set_ylabel("Canonical Score (config-independent)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "greedy_canonical.png"))


# ---------------------------------------------------------------------------
# Weight heatmap and evolution (WLP-specific)
# ---------------------------------------------------------------------------


def plot_weight_heatmap(data: ExperimentData, results_dir: str) -> None:
    if not _HAS_MPL:
        return
    if not os.path.exists(data.weights_file):
        return
    with open(data.weights_file) as f:
        cfg = yaml.safe_load(f) or {}
    if "steer_weights" not in cfg:
        return

    obs_names = OBS_NAMES
    steer_w = np.array([cfg["steer_weights"].get(n, 0.0) for n in obs_names])
    accel_w = np.array([cfg["accel_weights"].get(n, 0.0) for n in obs_names])
    brake_w = np.array([cfg["brake_weights"].get(n, 0.0) for n in obs_names])
    matrix = np.vstack([steer_w, accel_w, brake_w])
    vmax = max(abs(matrix).max(), 1e-6)

    fig, ax = plt.subplots(figsize=(13, 4))
    im = ax.imshow(matrix, cmap="RdBu", aspect="auto", vmin=-vmax, vmax=vmax)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    ax.set_xticks(range(len(obs_names)))
    ax.set_xticklabels(obs_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["steer", "accel", "brake"])
    ax.set_title(f"{data.experiment_name} — Final Policy Weight Heatmap")
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "policy_weights_heatmap.png"))


def plot_weight_evolution(data: ExperimentData, results_dir: str) -> None:
    if not _HAS_MPL:
        return
    sims = [s for s in data.greedy_sims if s.weights is not None and "steer_weights" in s.weights]
    if len(sims) < 2:
        if any(s.weights is None for s in data.greedy_sims):
            logger.info("Weight-evolution plot skipped: per-episode weights were not kept for this run.")
        return

    obs_names = OBS_NAMES
    # One thinning, over the records that have weights: a long run only keeps a sample of them.
    sims = sims[:: -(-len(sims) // LONG_RUN_SIMS)]
    xs = [s.sim for s in sims]
    # From every record: ``improved`` is kept where the weights are not.
    improvement_xs = [s.sim for s in data.greedy_sims if s.improved]

    steer_m = np.array([[s.weights["steer_weights"].get(n, 0.0) for n in obs_names] for s in sims])
    accel_m = np.array([[s.weights["accel_weights"].get(n, 0.0) for n in obs_names] for s in sims])
    brake_m = np.array([[s.weights["brake_weights"].get(n, 0.0) for n in obs_names] for s in sims])

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    cmap = matplotlib.colormaps["tab20"].resampled(len(obs_names))
    for ax, matrix, title in zip(
        axes,
        [steer_m, accel_m, brake_m],
        ["Steer weights", "Accel weights", "Brake weights"],
    ):
        for ix in improvement_xs:
            ax.axvline(ix, color="grey", alpha=0.25, linewidth=1)
        for i, name in enumerate(obs_names):
            ax.plot(xs, matrix[:, i], label=name, color=cmap(i), linewidth=0.9, alpha=0.85)
        ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
        ax.set_ylabel("Weight value")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=6, ncol=3, framealpha=0.6)
    axes[-1].set_xlabel("Simulation #")
    fig.suptitle(f"{data.experiment_name} — Weight evolution (greedy phase)\nGrey lines = improvements")
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "greedy_weight_evolution.png"))


# ---------------------------------------------------------------------------
# Termination reason breakdown
# ---------------------------------------------------------------------------

_REASON_COLORS = {
    "finish": "#27ae60",
    "crash": "#c0392b",
    "hard_crash": "#e74c3c",
    "timeout": "#f39c12",
    "watchdog": "#8e44ad",
}
_REASON_ORDER = ["finish", "crash", "hard_crash", "timeout", "watchdog"]


def plot_termination_reasons(data: ExperimentData, results_dir: str) -> None:
    if not _HAS_MPL:
        return
    sims = data.greedy_sims
    if not sims:
        return

    counts: dict[str, int] = {}
    for s in sims:
        r = s.termination_reason or "unknown"
        counts[r] = counts.get(r, 0) + 1

    order = _REASON_ORDER + sorted(k for k in counts if k not in _REASON_ORDER)
    labels = [r for r in order if r in counts]
    values = [counts[r] for r in labels]
    colors = [_REASON_COLORS.get(r, "#95a5a6") for r in labels]
    total = len(sims)

    fig, ax = plt.subplots(figsize=(max(5, len(labels) * 1.4), 5))
    bars = ax.bar(labels, values, color=colors, edgecolor="white", linewidth=0.6)
    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(total * 0.005, 0.3),
            f"{v} ({100 * v / total:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_title(f"{data.experiment_name} — Greedy Phase: Termination Reasons ({total} sims)")
    ax.set_xlabel("Reason")
    ax.set_ylabel("Count")
    ax.set_ylim(0, max(values) * 1.2)
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "termination_reasons.png"))


# ---------------------------------------------------------------------------
# Grid-search path comparison
# ---------------------------------------------------------------------------


def plot_gs_comparison_paths(
    runs: list[tuple[str, ExperimentData]],
    summary_dir: str,
) -> None:
    if not _HAS_MPL:
        return
    traced = []
    for name, data in runs:
        if not data.greedy_sims:
            continue
        best = max(data.greedy_sims, key=lambda s: s.reward)
        if best.trace and best.trace.pos_x:
            traced.append((name, best.reward, best.trace))
    if not traced:
        return

    traced.sort(key=lambda x: x[1])
    n = len(traced)
    colors = cm.RdYlGn(np.linspace(0.15, 0.85, n))

    fig, ax = plt.subplots(figsize=(9, 9))
    for (name, reward, trace), color in zip(traced, colors):
        _plot_path(ax, trace, color=color, linewidth=1.0, label=f"{name}  ({reward:+.0f})", alpha=0.8)
        ax.plot(trace.pos_x[0], trace.pos_z[0], "o", color=color, markersize=4)
    ax.set_title("Grid Search — Best-Run Paths (green = higher reward)")
    ax.set_xlabel("World X")
    ax.set_ylabel("World Z")
    view_from_above(ax)
    ax.legend(fontsize=6, loc="best", framealpha=0.6)
    fig.tight_layout()
    _save(fig, os.path.join(summary_dir, "comparison_paths.png"))


def plot_gs_comparison_progress(
    runs: list[tuple[str, ExperimentData]],
    summary_dir: str,
) -> None:
    if not _HAS_MPL:
        return
    series = []
    for name, data in runs:
        if not data.greedy_sims:
            continue
        xs = [s.sim for s in data.greedy_sims]
        running_best = 0.0
        ys = []
        for s in data.greedy_sims:
            p = s.laps_completed + s.final_track_progress
            running_best = max(running_best, p)
            ys.append(running_best)
        series.append((name, xs, ys, running_best))
    if not series:
        return

    series.sort(key=lambda x: -x[3])
    n = len(series)
    colors = cm.RdYlGn(np.linspace(0.15, 0.85, n))

    fig, ax = plt.subplots(figsize=(12, 6))
    for (name, xs, ys, final_best), color in zip(series, colors):
        ax.step(xs, ys, where="post", color=color, linewidth=1.4, alpha=0.85, label=f"{name}  ({final_best:.2f})")
    max_prog = max(s[3] for s in series) if series else 1.0
    for lap in range(1, int(max_prog) + 2):
        if lap <= max_prog + 0.1:
            ax.axhline(lap, color="#bdc3c7", linestyle="--", linewidth=0.7, zorder=1)
    ax.set_title("Grid Search — Best-So-Far Track Progress per Simulation")
    ax.set_xlabel("Simulation #")
    ax.set_ylabel("Effective progress (laps + fraction)")
    ax.legend(fontsize=6, loc="upper left", framealpha=0.7, ncol=max(1, n // 12))
    fig.tight_layout()
    _save(fig, os.path.join(summary_dir, "comparison_progress.png"))


def plot_gs_comparison_canonical_progress(
    runs: list[tuple[str, ExperimentData]],
    summary_dir: str,
) -> None:
    """Cross-experiment best-so-far canonical score over the greedy sim axis.

    Config-independent counterpart to plot_gs_comparison_progress: runs with
    different reward_config.yaml weights but equally-good driving should
    produce similar curves here, unlike raw-reward comparisons. No-op when no
    run has any canonical scores.
    """
    if not _HAS_MPL:
        return
    series = []
    for name, data in runs:
        sims = [s for s in data.greedy_sims if s.canonical_score is not None]
        if not sims:
            continue
        xs = [s.sim for s in sims]
        running_best = float("-inf")
        ys = []
        for s in sims:
            running_best = max(running_best, s.canonical_score)
            ys.append(running_best)
        series.append((name, xs, ys, running_best))
    if not series:
        return

    series.sort(key=lambda x: -x[3])
    n = len(series)
    colors = cm.RdYlGn(np.linspace(0.15, 0.85, n))

    fig, ax = plt.subplots(figsize=(12, 6))
    for (name, xs, ys, final_best), color in zip(series, colors):
        ax.step(xs, ys, where="post", color=color, linewidth=1.4, alpha=0.85, label=f"{name}  ({final_best:+.1f})")
    ax.axhline(0, color="black", linewidth=0.6, linestyle="--", alpha=0.4)
    ax.set_title("Grid Search — Best-So-Far Canonical Score per Simulation")
    ax.set_xlabel("Simulation #")
    ax.set_ylabel("Canonical Score (config-independent)")
    ax.legend(fontsize=6, loc="upper left", framealpha=0.7, ncol=max(1, n // 12))
    fig.tight_layout()
    _save(fig, os.path.join(summary_dir, "comparison_canonical_progress.png"))


# ---------------------------------------------------------------------------
# Entry point: called by save_experiment_results
# ---------------------------------------------------------------------------


def _is_long_run(data: ExperimentData) -> bool:
    return len(data.greedy_sims) > LONG_RUN_SIMS


def save_tmnf_plots(data: ExperimentData, results_dir: str) -> None:
    """Generate all TMNF-specific plots into results_dir."""
    data = in_race_time(data)
    if data.probe_results:
        plot_probe_paths(data, results_dir)
    if data.cold_start_restarts:
        plot_cold_start_action_dist(data, results_dir)
        plot_cold_start_best_run(data, results_dir)
    if data.greedy_sims:
        plot_greedy_best_run(data, results_dir)
        plot_weight_evolution(data, results_dir)
        if not _is_long_run(data):
            plot_greedy_action_dist(data, results_dir)
            plot_greedy_progress(data, results_dir)
            plot_greedy_canonical(data, results_dir)
        plot_termination_reasons(data, results_dir)
        save_long_run_plots(data, results_dir)
        plot_best_lap_trace(data, results_dir)
    plot_weight_heatmap(data, results_dir)


# ---------------------------------------------------------------------------
# Combined entry points (generic framework report + TMNF-specific plots)
# ---------------------------------------------------------------------------


def save_experiment_results(data: ExperimentData, results_dir: str) -> None:
    """Generate all plots and write a single results.md report to *results_dir*."""
    data = in_race_time(data)
    os.makedirs(results_dir, exist_ok=True)

    track_line = f"\n**Track:** {data.track}\n" if data.track else ""
    sections = [
        f"# Experiment: {data.experiment_name}\n{track_line}\n",
        _timings_md(data),
        _summary_md(data),
    ]
    sections.append(sample_note_md(data))

    if data.probe_results:
        plot_probe_rewards(data, results_dir)
        plot_probe_paths(data, results_dir)
        sections.append(_probe_table_md(data))
        sections.append("\n![Probe rewards](probe_rewards.png)\n\n")
        sections.append("![Probe paths](probe_paths.png)\n\n")

    if data.cold_start_restarts:
        plot_cold_start_rewards(data, results_dir)
        plot_cold_start_action_dist(data, results_dir)
        plot_cold_start_best_run(data, results_dir)
        sections.append(_cold_start_table_md(data))
        sections.append("\n![Cold-start best rewards](cold_start_best_rewards.png)\n\n")
        sections.append("![Cold-start action distribution](cold_start_action_dist.png)\n\n")
        sections.append("![Cold-start best run](cold_start_best_run.png)\n\n")

    long_run = _is_long_run(data)
    if data.greedy_sims:
        save_long_run_plots(data, results_dir)
        sections.append("## Training overview\n\nText summary: [summary.md](summary.md)\n\n")
        sections += [
            f"![{title}]({name})\n\n" for title, name in PLOT_FILES if os.path.exists(os.path.join(results_dir, name))
        ]
        if plot_best_lap_trace(data, results_dir):
            sections.append(f"![Best lap race trace]({LAP_TRACE_PLOT})\n\n")
        plot_greedy_best_run(data, results_dir)
        plot_termination_reasons(data, results_dir)
        if long_run:
            plot_weight_evolution(data, results_dir)
            sections.append(
                f"## Greedy Phase\n\n{len(data.greedy_sims):,} sims: per-sim plots and the per-sim "
                "table are omitted; see the training overview above and summary.md.\n\n"
            )
        else:
            plot_greedy_rewards(data, results_dir)
            plot_greedy_progress(data, results_dir)
            plot_greedy_canonical(data, results_dir)
            plot_weight_evolution(data, results_dir)
            plot_task_metrics(
                data,
                results_dir,
                annotate_finish_times=lambda ax, best: annotate_finish_times(
                    ax, data.track, best, all_game_timed(data.greedy_sims)
                ),
            )
            plot_reward_components(data, results_dir)
            sections.append(_greedy_table_md(data))
            sections.append("\n![Greedy rewards](greedy_rewards.png)\n\n")
            sections.append("![Greedy progress](greedy_progress.png)\n\n")
        for title, name in (
            ("Greedy best run", "greedy_best_run.png"),
            ("Weight evolution", "greedy_weight_evolution.png"),
            ("Termination reasons", "termination_reasons.png"),
        ):
            # Long runs link only what was written (e.g. SB3 has no weight history).
            if not long_run or os.path.exists(os.path.join(results_dir, name)):
                sections.append(f"![{title}]({name})\n\n")
        sections.append(_task_metrics_table_md(data))
        if not long_run:
            sections.append("![Task metrics](task_metrics.png)\n\n")
            if any(s.reward_components for s in data.greedy_sims):
                sections.append("![Reward components](reward_components.png)\n\n")
            if any(s.canonical_score is not None for s in data.greedy_sims):
                sections.append("![Greedy canonical score](greedy_canonical.png)\n\n")

    if not long_run:
        plot_greedy_action_dist(data, results_dir)
        plot_reward_trajectory(data, results_dir)
    plot_weight_heatmap(data, results_dir)
    sections.append("## Additional Plots\n\n")
    if data.greedy_sims and not long_run:
        sections.append("![Greedy action distribution](greedy_action_dist.png)\n\n")
    if not long_run:
        sections.append("![Reward trajectory](reward_trajectory.png)\n\n")
    if os.path.exists(data.weights_file):
        sections.append("![Policy weight heatmap](policy_weights_heatmap.png)\n\n")

    report_path = os.path.join(results_dir, "results.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("".join(sections).rstrip("\n") + "\n")

    # Eagerly close all figures to prevent tkinter GC crashes from daemon threads
    plt.close("all")

    n = len(os.listdir(results_dir))
    logger.info("Saved %d file(s) to %s/ (report: results.md)", n, results_dir)


def save_grid_summary(
    runs: list[tuple[str, ExperimentData]],
    varied_keys: list[str],
    summary_dir: str,
    base_name: str,
) -> None:
    """Grid search cross-experiment summary with TMNF path/progress comparison plots."""

    def _tmnf_extra(r, d):
        plot_gs_comparison_paths(r, d)
        plot_gs_comparison_progress(r, d)
        plot_gs_comparison_canonical_progress(r, d)

    _framework_save_grid_summary(
        [(name, in_race_time(data)) for name, data in runs],
        varied_keys,
        summary_dir,
        base_name,
        extra_plots_fn=_tmnf_extra,
    )
