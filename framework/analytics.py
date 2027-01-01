"""Generic data containers and reward/training plots.

Game-specific analytics (paths, weight heatmaps, throttle traces) live in
games/<name>/analytics.py.  This module only depends on framework/ symbols.

Entry points used by the training loop:
    ExperimentData        — top-level result container
    RunTrace              — per-episode sampled trajectory
    ProbeResult           — one fixed-action probe episode
    ColdStartSimResult    — one sim inside a cold-start restart
    ColdStartRestartResult — one cold-start restart
    GreedySimResult       — one greedy simulation
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

try:
    import matplotlib

    matplotlib.use("Agg", force=True)  # prevent TkAgg GC-from-daemon-thread crashes (issue #73)
    import matplotlib.cm as cm
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False

import numpy as np
import yaml

# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


def compute_canonical_score(
    track_progress: float,
    finished: bool,
    mean_lateral_offset_m: float,
) -> float:
    """Fixed-weight, reward-config-independent score for cross-experiment comparability.

    Unlike training reward (a weighted sum of ``reward_config.yaml`` values that
    changes scale whenever those weights change), this formula's weights are
    hardcoded and never configurable, so experiments with different reward
    configs can be ranked on a common ruler.

    ``1000 * track_progress + 500 * finished - 2 * mean_lateral_offset_m ** 2``

    A full clean lap scores ~1500; a half-lap crash at 2m avg offset scores
    ~492. Progress/finish terms dominate; the offset penalty is meaningful but
    can't swamp a good drive.
    """
    return 1000.0 * track_progress + 500.0 * float(bool(finished)) - 2.0 * mean_lateral_offset_m**2


@dataclass
class RunTrace:
    """Sampled trajectory for one episode.

    pos_x / pos_z are world-space coordinates (game units).
    throttle_state entries are (accel_val, brake_val, steer_val) float tuples
    — accel/brake in [0, 1], steer in [-1, 1].
    speed_trace is speed_ms sampled at the same cadence as pos_x/pos_z, as is
    time_ms, the race time of each sample.  throttle_state has one entry per
    ``throttle_every`` env steps: 1 in the framework loops (every step), the
    sampling cadence in SB3 runs (one per position, the inputs the game applied).
    These are populated from the step info dict and action arrays; for games
    that don't provide them the lists stay empty.
    """

    pos_x: list  # world X, sampled every TRACE_SAMPLE_EVERY steps
    pos_z: list  # world Z (horizontal plane; Y is up in most engines)
    throttle_state: list  # per step: (accel_val, brake_val, steer_val)
    total_reward: float
    # --- Canonical score inputs (config-independent; None if unavailable) ---
    track_progress: float | None = None
    finished: bool | None = None
    mean_lateral_offset_m: float | None = None
    canonical_score: float | None = None
    speed_trace: list = field(default_factory=list)  # speed_ms, sampled every TRACE_SAMPLE_EVERY steps
    time_ms: list = field(default_factory=list)  # race time in ms, sampled as speed_trace
    throttle_every: int = 1  # env steps per throttle_state entry


@dataclass
class ProbeResult:
    action_idx: int
    action_name: str
    reward: float
    trace: RunTrace | None = None


@dataclass
class ColdStartSimResult:
    sim: int  # 1-based within its restart
    reward: float
    throttle_counts: list  # [brake_steps, coast_steps, accel_steps]
    total_steps: int
    trace: RunTrace | None = None
    termination_reason: str | None = None


@dataclass
class ColdStartRestartResult:
    restart: int
    sims: list  # list[ColdStartSimResult]
    best_reward: float
    beat_probe_floor: bool


# Keys games store in ``GreedySimResult.game_extras``; also the legacy top-level
# field names that ``from_dict`` folds into it when loading old files.
GAME_EXTRAS_KEYS = (
    "action_counts",
    "obs_averages",
    "xy_hist",
    "skipped_frames",
    "supply_capped_fraction",
    "off_track_step_fraction",
    "ever_off_track",
    "native_return",
    "build_order",
    "army_count_series",
    "resource_series",
)
# Large nested values dropped by ``slim()``; scalar extras survive.
_GAME_EXTRAS_BULK_KEYS = frozenset({"army_count_series", "resource_series", "build_order", "obs_averages", "xy_hist"})


@dataclass
class GreedySimResult:
    sim: int
    reward: float
    improved: bool
    throttle_counts: list  # [brake_steps, coast_steps, accel_steps]
    total_steps: int
    trace: RunTrace | None = None
    weights: dict | None = None
    final_track_progress: float = 0.0
    laps_completed: int = 0
    mutation_scale: float | None = None
    termination_reason: str | None = None
    # --- Option A: config-independent task metrics ---
    finish_time_s: float | None = None  # elapsed_s when finished; None if not
    mean_abs_lateral_offset: float | None = None  # mean |lateral_offset| for episode
    # --- Option C: per-component reward totals ---
    reward_components: dict | None = None  # {component_name: total_contribution}
    # --- Per-game telemetry (issue #444) ---
    # Namespaced bag for game-specific per-episode data so the shared contract
    # stays game-agnostic.  Known keys: see GAME_EXTRAS_KEYS.  None when the
    # game supplies nothing.
    game_extras: dict | None = None
    # --- Canonical score (config-independent; see compute_canonical_score) ---
    canonical_score: float | None = None

    def __post_init__(self):
        # JSON turns int dict keys into strings; restore them for action_counts.
        ac = (self.game_extras or {}).get("action_counts")
        if ac is not None:
            normalized_action_counts = {}
            for key, value in ac.items():
                try:
                    normalized_action_counts[int(key)] = value
                except (TypeError, ValueError):
                    normalized_action_counts[key] = value
            self.game_extras = {**self.game_extras, "action_counts": normalized_action_counts}

    def extra(self, key: str, default=None):
        """Return ``game_extras[key]``, or *default* when absent or unset."""
        if not self.game_extras:
            return default
        return self.game_extras.get(key, default)

    def slim(self) -> GreedySimResult:
        """Return a copy with large nested fields stripped (for summary use)."""
        import dataclasses

        return dataclasses.replace(
            self,
            trace=None,
            weights=None,
            game_extras=(
                {k: v for k, v in self.game_extras.items() if k not in _GAME_EXTRAS_BULK_KEYS}
                if self.game_extras is not None
                else None
            ),
        )

    @classmethod
    def from_dict(cls, data: dict) -> GreedySimResult:
        data = dict(data)

        trace = data.get("trace")
        if isinstance(trace, dict):
            data["trace"] = RunTrace(**trace)

        # New shape is a nested ``game_extras`` dict; files written before
        # issue #444 carry the eight SC2 fields at the top level.
        extras = dict(data.get("game_extras") or {})
        for key in GAME_EXTRAS_KEYS:
            if key not in extras and data.get(key) is not None:
                extras[key] = data[key]

        return cls(
            sim=data["sim"],
            reward=data["reward"],
            improved=data["improved"],
            throttle_counts=data["throttle_counts"],
            total_steps=data["total_steps"],
            trace=data.get("trace"),
            weights=data.get("weights"),
            final_track_progress=data.get("final_track_progress", 0.0),
            laps_completed=data.get("laps_completed", 0),
            mutation_scale=data.get("mutation_scale"),
            termination_reason=data.get("termination_reason"),
            finish_time_s=data.get("finish_time_s"),
            mean_abs_lateral_offset=data.get("mean_abs_lateral_offset"),
            reward_components=data.get("reward_components"),
            game_extras=extras or None,
            canonical_score=data.get("canonical_score"),
        )


@dataclass
class ExperimentData:
    experiment_name: str
    probe_results: list  # list[ProbeResult]; empty if weights pre-existed
    cold_start_restarts: list  # list[ColdStartRestartResult]; empty if skipped
    greedy_sims: list  # list[GreedySimResult]
    # Cold-start floor: the best probe action's reward re-measured at full episode
    # length (like for like with cold-start rewards); None if the probe was skipped.
    # Runs saved before that change hold the probe-length best reward instead.
    probe_floor: float | None
    weights_file: str  # absolute or relative path to policy_weights.yaml
    reward_config_file: str  # path to the experiment's reward_config.yaml
    training_params: dict  # hyperparams dict
    timings: dict  # start, end, total_s, probe_s, cold_start_s, greedy_s
    track: str = ""
    early_stopped: bool = False  # True if patience-based early stopping fired
    early_stop_sim: int | None = None  # sim index where early stopping fired
    code_version: str = ""  # framework.version.code_version() at run time

    def slim_for_summary(self) -> ExperimentData:
        """Return a copy with per-sim bulk data stripped, suitable for summary generation.

        Drops probe_results and cold_start_restarts (unused by summary functions)
        and strips each GreedySimResult down to its scalar fields via slim().
        """
        import dataclasses

        return dataclasses.replace(
            self,
            probe_results=[],
            cold_start_restarts=[],
            greedy_sims=[s.slim() for s in self.greedy_sims],
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def sample_note_md(data: ExperimentData) -> str:
    """The ``results.md`` line saying how many episodes the bulk-data plots cover.

    Empty unless some episodes, but not all, still hold a trace, averages, a
    heat map or weights (a long run keeps them for a sample, ``SimRetention``).
    """
    total = len(data.greedy_sims)
    covered = sum(
        s.trace is not None
        or s.weights is not None
        or s.extra("obs_averages") is not None
        or s.extra("xy_hist") is not None
        for s in data.greedy_sims
    )
    if not 0 < covered < total:
        return ""
    return (
        "\n*Trajectories, per-episode averages, heat maps (totals are sample totals) and weights "
        f"cover {covered:,} of {total:,} episodes.*\n\n"
    )


def _save(fig: Figure, path: str) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Generic plots
# ---------------------------------------------------------------------------


def plot_probe_rewards(data: ExperimentData, results_dir: str) -> None:
    if not _HAS_MPL:
        return
    probes = sorted(data.probe_results, key=lambda p: p.action_idx)
    names = [p.action_name for p in probes]
    rewards = [p.reward for p in probes]
    best_r = max(rewards)
    colors = ["#f1c40f" if r == best_r else "#3498db" for r in rewards]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, rewards, color=colors, edgecolor="white", linewidth=0.6)

    # Line sits on the best bar (probe length); the full-length cold-start floor
    # (``data.probe_floor``) is drawn on the cold-start plot instead.
    if rewards:
        ax.axhline(
            best_r,
            color="#e74c3c",
            linestyle="--",
            linewidth=1.4,
            label=f"best probe action ({best_r:+.1f})",
        )
        ax.legend(fontsize=9)

    ax.set_title(f"{data.experiment_name} — Probe Phase: Reward per Constant Action")
    ax.set_xlabel("Action")
    ax.set_ylabel("Total Episode Reward")
    ax.tick_params(axis="x", rotation=20)
    for bar, r in zip(bars, rewards):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + abs(bar.get_height()) * 0.01,
            f"{r:+.0f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "probe_rewards.png"))


def plot_cold_start_rewards(data: ExperimentData, results_dir: str) -> None:
    if not _HAS_MPL:
        return
    restarts = data.cold_start_restarts
    xs = [r.restart for r in restarts]
    rewards = [r.best_reward for r in restarts]
    colors = ["#27ae60" if r.beat_probe_floor else "#c0392b" for r in restarts]

    fig, ax = plt.subplots(figsize=(max(6, len(xs) * 0.8), 5))
    ax.bar(xs, rewards, color=colors, edgecolor="white", linewidth=0.6)
    if data.probe_floor is not None:
        ax.axhline(
            data.probe_floor,
            color="#f39c12",
            linestyle="--",
            linewidth=1.4,
            label=f"cold-start floor: best probe action at full length ({data.probe_floor:+.1f})",
        )
    ax.legend(
        handles=[
            mpatches.Patch(color="#27ae60", label="beat probe floor"),
            mpatches.Patch(color="#c0392b", label="below probe floor"),
        ]
        + ([ax.get_legend_handles_labels()[0][0]] if data.probe_floor is not None else []),
        fontsize=9,
    )
    ax.set_title(f"{data.experiment_name} — Cold-Start: Best Reward per Restart")
    ax.set_xlabel("Restart")
    ax.set_ylabel("Best Episode Reward")
    ax.set_xticks(xs)
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "cold_start_best_rewards.png"))


def plot_greedy_rewards(data: ExperimentData, results_dir: str) -> None:
    if not _HAS_MPL:
        return
    sims = [s.sim for s in data.greedy_sims]
    rewards = [s.reward for s in data.greedy_sims]

    best_so_far = []
    running_best = float("-inf")
    for r in rewards:
        running_best = max(running_best, r)
        best_so_far.append(running_best)

    improvement_xs = [s.sim for s in data.greedy_sims if s.improved]
    improvement_ys = [s.reward for s in data.greedy_sims if s.improved]

    fig, ax = plt.subplots(figsize=(max(8, len(sims) * 0.15), 5))
    ax.scatter(sims, rewards, color="#95a5a6", s=18, alpha=0.7, zorder=2, label="candidate reward")
    ax.step(sims, best_so_far, where="post", color="#e67e22", linewidth=2.0, zorder=3, label="best so far")
    ax.scatter(improvement_xs, improvement_ys, color="#27ae60", s=60, zorder=4, marker="^", label="improvement")
    if getattr(data, "early_stopped", False) and data.early_stop_sim is not None:
        ax.axvline(
            data.early_stop_sim,
            color="#e74c3c",
            linestyle="--",
            linewidth=1.5,
            label=f"early stop (sim {data.early_stop_sim})",
        )
    ax.set_title(f"{data.experiment_name} — Greedy Phase: Reward per Simulation")
    ax.set_xlabel("Simulation")
    ax.set_ylabel("Total Episode Reward")
    ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "greedy_rewards.png"))


def _clamp_window(window: int, n: int) -> int:
    """Clamp a rolling-mean window to [1, n] for n > 0 (n == 0 -> 0). window <= 0 clamps to 1."""
    if n <= 0:
        return 0
    return max(1, min(window, n))


def _rolling_mean(values: list, window: int) -> list:
    """O(n) rolling mean; *window* is clamped to [1, len(values)]."""
    if not values:
        return []
    w = _clamp_window(window, len(values))
    result = []
    running_sum = 0.0
    for i, v in enumerate(values):
        running_sum += v
        if i >= w:
            running_sum -= values[i - w]
        result.append(running_sum / min(i + 1, w))
    return result


def plot_reward_moving_average(
    data: ExperimentData,
    results_dir: str,
    window: int = 100,
    solved_threshold: float | None = None,
) -> None:
    """Plot per-episode greedy reward with a rolling-mean overlay.

    Standard Gym "solved" benchmarks (CartPole, LunarLander, CarRacing, ...)
    are defined as the mean reward over the last *window* consecutive
    episodes crossing *solved_threshold* — a statistic the raw per-sim
    scatter and the running-max "best so far" line in ``plot_greedy_rewards``
    don't surface. Pass *solved_threshold* to draw a reference line.
    """
    if not _HAS_MPL:
        return
    sims = data.greedy_sims
    if not sims:
        return

    xs = [s.sim for s in sims]
    rewards = [s.reward for s in sims]
    w = _clamp_window(window, len(rewards))
    moving_avg = _rolling_mean(rewards, w)

    fig, ax = plt.subplots(figsize=(max(8, len(xs) * 0.12), 5))
    ax.scatter(xs, rewards, color="#95a5a6", s=14, alpha=0.5, zorder=2, label="episode reward")
    ax.plot(xs, moving_avg, color="#2980b9", linewidth=2.0, zorder=3, label=f"rolling mean (window={w})")
    if solved_threshold is not None:
        ax.axhline(
            solved_threshold,
            color="#27ae60",
            linestyle="--",
            linewidth=1.5,
            zorder=1,
            label=f"solved threshold ({solved_threshold:g})",
        )
    ax.set_title(f"{data.experiment_name} — Reward Moving Average")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Episode Reward")
    ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "reward_moving_average.png"))


def plot_reward_trajectory(data: ExperimentData, results_dir: str) -> None:
    if not _HAS_MPL:
        return
    xs, ys, colors = [], [], []
    x = 0

    for p in sorted(data.probe_results, key=lambda p: p.action_idx):
        xs.append(x)
        ys.append(p.reward)
        colors.append("#3498db")
        x += 1

    for restart in data.cold_start_restarts:
        for s in restart.sims:
            xs.append(x)
            ys.append(s.reward)
            colors.append("#9b59b6")
            x += 1

    for s in data.greedy_sims:
        xs.append(x)
        ys.append(s.reward)
        colors.append("#e67e22")
        x += 1

    running_best = float("-inf")
    best_xs, best_ys = [], []
    for xi, yi in zip(xs, ys):
        running_best = max(running_best, yi)
        best_xs.append(xi)
        best_ys.append(running_best)

    fig, ax = plt.subplots(figsize=(max(8, len(xs) * 0.12), 5))
    ax.scatter(xs, ys, c=colors, s=14, alpha=0.6, zorder=2)
    ax.step(best_xs, best_ys, where="post", color="black", linewidth=1.8, zorder=3, label="best so far")

    boundary = len(data.probe_results or [])
    if boundary > 0 and (data.cold_start_restarts or data.greedy_sims):
        ax.axvline(boundary - 0.5, color="#3498db", linestyle=":", linewidth=1, alpha=0.6)
    cs_total = sum(len(r.sims) for r in (data.cold_start_restarts or []))
    if cs_total > 0 and data.greedy_sims:
        ax.axvline(boundary + cs_total - 0.5, color="#9b59b6", linestyle=":", linewidth=1, alpha=0.6)

    legend_patches = []
    if data.probe_results:
        legend_patches.append(mpatches.Patch(color="#3498db", label="probe"))
    if data.cold_start_restarts:
        legend_patches.append(mpatches.Patch(color="#9b59b6", label="cold-start"))
    if data.greedy_sims:
        legend_patches.append(mpatches.Patch(color="#e67e22", label="greedy"))
    ax.legend(handles=legend_patches + [ax.get_legend_handles_labels()[0][-1]], fontsize=9)
    ax.set_title(f"{data.experiment_name} — Reward Trajectory Across All Phases")
    ax.set_xlabel("Cumulative simulation")
    ax.set_ylabel("Total Episode Reward")
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "reward_trajectory.png"))


def plot_task_metrics(
    data: ExperimentData,
    results_dir: str,
    analytics: GameAnalytics | None = None,
    annotate_finish_times: Callable[[Any, float], None] | None = None,
) -> None:
    """Plot config-independent task metrics for the greedy phase.

    Shows finish-time evolution and finish rate in a two-panel figure.
    Runs with no finish data produce only the finish-rate panel.  Skipped when
    *analytics* declares ``supports_finish_time=False``.  A game can add
    reference lines to the finish-time panel with *annotate_finish_times*,
    called with its axes and the best finish time.
    """
    if not _HAS_MPL:
        return
    if analytics is not None and not analytics.supports_finish_time:
        return
    sims = data.greedy_sims
    if not sims:
        return

    xs = [s.sim for s in sims]
    has_finish = any(s.finish_time_s is not None for s in sims)

    n_panels = 2 if has_finish else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]

    # Panel 1 (optional): finish time per sim
    if has_finish:
        ax_ft = axes[0]
        ax_rate = axes[1]
        ft_xs = [s.sim for s in sims if s.finish_time_s is not None]
        ft_ys = [s.finish_time_s for s in sims if s.finish_time_s is not None]
        ax_ft.scatter(ft_xs, ft_ys, color="#27ae60", s=40, zorder=3, label="finish time")
        if ft_ys:
            best_ft = ft_ys[0]
            best_xs_ft, best_ys_ft = [], []
            for xi, yi in zip(ft_xs, ft_ys):
                if yi < best_ft:
                    best_ft = yi
                best_xs_ft.append(xi)
                best_ys_ft.append(best_ft)
            ax_ft.step(best_xs_ft, best_ys_ft, where="post", color="black", linewidth=1.8, label="best so far")
        ax_ft.set_title("Finish Time per Sim")
        ax_ft.set_xlabel("Simulation")
        ax_ft.set_ylabel("Finish time (s)")
        if annotate_finish_times is not None:
            annotate_finish_times(ax_ft, min(ft_ys))
        ax_ft.legend(fontsize=9)
    else:
        ax_rate = axes[0]

    # Panel: rolling finish rate (window = min(20, len(sims)))
    window = min(20, len(sims))
    finished_flags = [1 if s.finish_time_s is not None else 0 for s in sims]
    rates = [sum(finished_flags[max(0, i - window + 1) : i + 1]) / min(i + 1, window) for i in range(len(sims))]
    ax_rate.plot(xs, rates, color="#3498db", linewidth=1.8, label=f"finish rate (window={window})")
    ax_rate.set_ylim(0, 1.05)
    ax_rate.set_title("Rolling Finish Rate")
    ax_rate.set_xlabel("Simulation")
    ax_rate.set_ylabel("Fraction finished")
    ax_rate.legend(fontsize=9)

    fig.suptitle(f"{data.experiment_name} — Task Metrics (config-independent)", fontsize=11)
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "task_metrics.png"))


def plot_reward_components(data: ExperimentData, results_dir: str) -> None:
    """Plot per-component reward totals across greedy-phase simulations.

    Each component (progress, centerline, speed, …) is drawn as a separate
    line.  Components whose total is zero in every sim are omitted.
    """
    if not _HAS_MPL:
        return
    sims = data.greedy_sims
    if not sims:
        return
    # Only plot if at least one sim has component data.
    if not any(s.reward_components for s in sims):
        return

    # Collect all component names present in any sim.
    all_keys: list[str] = []
    seen: set[str] = set()
    for s in sims:
        if s.reward_components:
            for k in s.reward_components:
                if k not in seen:
                    all_keys.append(k)
                    seen.add(k)

    xs = [s.sim for s in sims]
    series: dict[str, list[float]] = {k: [] for k in all_keys}
    for s in sims:
        comps = s.reward_components or {}
        for k in all_keys:
            series[k].append(comps.get(k, 0.0))

    # Drop components that are zero everywhere.
    active_keys = [k for k in all_keys if any(v != 0.0 for v in series[k])]
    if not active_keys:
        return

    cmap = cm.tab10(np.linspace(0, 1, min(len(active_keys), 10)))
    fig, ax = plt.subplots(figsize=(max(8, len(xs) * 0.15), 5))
    for i, k in enumerate(active_keys):
        color = cmap[i % len(cmap)]
        ax.plot(xs, series[k], color=color, linewidth=1.2, alpha=0.85, label=k)

    ax.axhline(0, color="black", linewidth=0.6, linestyle="--")
    ax.set_title(f"{data.experiment_name} — Reward Components per Sim")
    ax.set_xlabel("Simulation")
    ax.set_ylabel("Component total (episode sum)")
    ax.legend(fontsize=8, loc="best", ncol=max(1, len(active_keys) // 5))
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "reward_components.png"))


def plot_reward_component_breakdown(data: ExperimentData, results_dir: str) -> None:
    """Diverging stacked bar chart of reward components per greedy sim.

    Each sim gets one vertical bar stack: positive contributions for a
    component rise above zero, negative contributions descend below zero.
    Each component gets a consistent colour from the tab10 palette across
    both the positive and negative portions of its stack.  Components whose
    total is zero in every sim are omitted.

    Written to ``reward_component_breakdown.png``.  Complements the line chart
    in ``reward_components.png`` by showing how the *mix* of contributions
    changes across sims (push-pull view).
    """
    if not _HAS_MPL:
        return
    sims = data.greedy_sims
    if not sims:
        return
    if not any(s.reward_components for s in sims):
        return

    all_keys: list[str] = []
    seen: set[str] = set()
    for s in sims:
        if s.reward_components:
            for k in s.reward_components:
                if k not in seen:
                    all_keys.append(k)
                    seen.add(k)

    xs = [s.sim for s in sims]
    series: dict[str, list[float]] = {k: [] for k in all_keys}
    for s in sims:
        comps = s.reward_components or {}
        for k in all_keys:
            series[k].append(comps.get(k, 0.0))

    active_keys = [k for k in all_keys if any(v != 0.0 for v in series[k])]
    if not active_keys:
        return

    n_keys = len(active_keys)
    cmap = cm.tab10(np.linspace(0, 1, min(n_keys, 10)))
    colors = {k: cmap[i % len(cmap)] for i, k in enumerate(active_keys)}

    fig, ax = plt.subplots(figsize=(max(8, len(xs) * 0.2), 5))
    pos_bottoms = np.zeros(len(sims))
    neg_bottoms = np.zeros(len(sims))
    labeled: set[str] = set()

    for k in active_keys:
        vals = np.array(series[k])
        pos_vals = np.where(vals > 0, vals, 0.0)
        neg_vals = np.where(vals < 0, vals, 0.0)
        color = colors[k]
        label = k if k not in labeled else None
        if pos_vals.any():
            ax.bar(xs, pos_vals, bottom=pos_bottoms, color=color, label=label, width=0.8, edgecolor="none", alpha=0.85)
            labeled.add(k)
            label = None
            pos_bottoms = pos_bottoms + pos_vals
        if neg_vals.any():
            ax.bar(xs, neg_vals, bottom=neg_bottoms, color=color, label=label, width=0.8, edgecolor="none", alpha=0.85)
            labeled.add(k)
            neg_bottoms = neg_bottoms + neg_vals

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(f"{data.experiment_name} — Reward Component Breakdown per Sim")
    ax.set_xlabel("Simulation")
    ax.set_ylabel("Reward contribution (episode sum)")
    ax.legend(fontsize=8, loc="best", ncol=max(1, n_keys // 5))
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "reward_component_breakdown.png"))


# ---------------------------------------------------------------------------
# Markdown tables
# ---------------------------------------------------------------------------


def _probe_table_md(data: ExperimentData) -> str:
    best_reward = max(p.reward for p in data.probe_results)
    lines = [
        "## Probe Phase\n\n",
        f"Best probe reward: **{best_reward:+.1f}**\n\n",
        "| Action | Name            | Reward   |          |\n",
        "|--------|-----------------|----------|----------|\n",
    ]
    for p in sorted(data.probe_results, key=lambda x: x.action_idx):
        marker = "← best" if p.reward == best_reward else ""
        lines.append(f"| {p.action_idx:6d} | {p.action_name:15s} | {p.reward:+8.1f} | {marker} |\n")
    return "".join(lines)


def _cold_start_table_md(data: ExperimentData) -> str:
    best_r = max(r.best_reward for r in data.cold_start_restarts)
    lines = [
        "## Cold-Start Search\n\n",
        f"Best cold-start reward: **{best_r:+.1f}**\n",
        f"Cold-start floor (best probe action at full length): **{data.probe_floor:+.1f}**\n\n"
        if data.probe_floor is not None
        else "\n",
        "| Restart | Best Reward | Beat Probe Floor |          |\n",
        "|---------|-------------|------------------|----------|\n",
    ]
    for r in data.cold_start_restarts:
        marker = "← best" if r.best_reward == best_r else ""
        beat = "yes" if r.beat_probe_floor else "no"
        lines.append(f"| {r.restart:7d} | {r.best_reward:+11.1f} | {beat:16s} | {marker} |\n")
    return "".join(lines)


DEFAULT_TASK_METRIC_LABEL = "Best Task Metric"


@dataclass(frozen=True)
class GreedyColumn:
    """One extra column of the single-run greedy-phase table.

    *header* is the display name; *fn* maps a ``GreedySimResult`` to the cell
    text; *width* is the minimum cell width (cosmetic padding only).
    """

    header: str
    fn: Callable[[GreedySimResult], str]
    width: int = 8


def _col_progress(s: GreedySimResult) -> str:
    return f"{s.final_track_progress:.3f}"


def _col_finish_time(s: GreedySimResult) -> str:
    return f"{s.finish_time_s:.1f}s" if s.finish_time_s is not None else "—"


def _col_lateral(s: GreedySimResult) -> str:
    return f"{s.mean_abs_lateral_offset:.2f}m" if s.mean_abs_lateral_offset is not None else "—"


def _col_steps(s: GreedySimResult) -> str:
    return str(s.total_steps)


# Built-in columns selectable by name from ``GameAnalytics.greedy_columns``.
GREEDY_COLUMNS: dict[str, GreedyColumn] = {
    "progress": GreedyColumn("Progress", _col_progress, 8),
    "finish_time": GreedyColumn("Finish Time", _col_finish_time, 11),
    "lateral": GreedyColumn("Mean abs lat", _col_lateral, 7),
    "steps": GreedyColumn("Steps", _col_steps, 6),
}

# Racing columns: what every game rendered before issue #443.
RACING_GREEDY_COLUMNS: tuple = ("progress", "finish_time", "lateral")


@dataclass(frozen=True)
class GameAnalytics:
    """Per-game declaration of what the shared single-run report shows.

    A game defines one module-level instance in its ``analytics.py`` and passes
    it to ``_greedy_table_md`` / ``_task_metrics_table_md`` (and, for grid
    summaries, ``save_grid_summary``).  The default instance reproduces the
    racing report exactly, so games that declare nothing are unchanged.

    Attributes:
        greedy_columns: Columns between *Reward* and *Reason* in the greedy
            table; each entry is a key of ``GREEDY_COLUMNS`` or a
            ``GreedyColumn``.  Use ``()`` for none.
        headline_fn: Optional ``callable(ExperimentData) -> float``: the game's
            headline task metric (e.g. SC2 win rate).  When set, the single-run
            "Task Metrics" table reports it instead of the racing
            progress/finish-time rows, and grid summaries rank by it.
        headline_label: Display name of the headline metric.
        headline_fmt: Optional ``callable(float) -> str`` used to format it.
        supports_throttle: The game has an accel/brake action pair, so
            throttle-trace panels and accel/brake distribution plots are
            meaningful.  Gates ``plot_*_best_run`` / ``plot_*_action_dist``
            in ``games/tmnf`` and ``games/torcs`` (the helpers the other
            racing games reuse).
        supports_path: The game's ``RunTrace`` carries 2D world positions
            (``pos_x`` / ``pos_z``), so bird's-eye path panels and probe-path
            plots are meaningful.  Gates the path panel / ``plot_probe_paths``
            in ``games/tmnf``.
        supports_finish_time: Episodes can end by finishing a course/lap, so
            finish-time and finish-rate metrics are meaningful.  Gates
            ``plot_task_metrics`` and the racing rows of
            ``_task_metrics_table_md`` (a ``headline_fn`` replaces those rows
            regardless of this flag).

    The capability flags default to ``True`` (the racing assumption), so a game
    that declares nothing renders exactly what it did before.  A game that
    lacks a capability declares ``GameAnalytics(supports_throttle=False, ...)``
    once in its ``analytics.py``; shared helpers then skip the matching
    plots/tables.  Games still own their ``save_experiment_results``; the
    flags only gate plots reached through shared helpers.
    """

    greedy_columns: tuple[str | GreedyColumn, ...] = RACING_GREEDY_COLUMNS
    headline_fn: Callable[[ExperimentData], float] | None = None
    headline_label: str = DEFAULT_TASK_METRIC_LABEL
    headline_fmt: Callable[[float], str] | None = None
    supports_throttle: bool = True
    supports_path: bool = True
    supports_finish_time: bool = True


RACING_ANALYTICS = GameAnalytics()


def _resolve_columns(analytics: GameAnalytics | None) -> list[GreedyColumn]:
    spec = analytics or RACING_ANALYTICS
    return [GREEDY_COLUMNS[c] if isinstance(c, str) else c for c in spec.greedy_columns]


def _greedy_table_md(data: ExperimentData, analytics: GameAnalytics | None = None) -> str:
    cols = _resolve_columns(analytics)
    best_r = max((s.reward for s in data.greedy_sims), default=float("-inf"))
    head = "| Sim  | Reward   |"
    sep = "|------|----------|"
    for c in cols:
        w = max(c.width, len(c.header)) + 2
        head += f"{(' ' + c.header + ' ').ljust(w)}|"
        sep += "-" * w + "|"
    head += " Reason       | Result       |\n"
    sep += "--------------|-------------|\n"
    lines = ["## Greedy Phase\n\n", f"Best reward: **{best_r:+.1f}**\n\n", head, sep]
    for s in data.greedy_sims:
        tag = "**NEW BEST**" if s.improved else ""
        reason = s.termination_reason or ""
        cells = "".join(f" {c.fn(s):{c.width}s} |" for c in cols)
        lines.append(f"| {s.sim:4d} | {s.reward:+8.1f} |{cells} {reason:12s} | {tag} |\n")
    return "".join(lines)


def _reward_moving_average_md(
    data: ExperimentData,
    window: int = 100,
    solved_threshold: float | None = None,
) -> str:
    """Markdown summary of the rolling-mean reward, e.g. for a Gym-style "solved" check."""
    sims = data.greedy_sims
    if not sims:
        return ""
    rewards = [s.reward for s in sims]
    w = _clamp_window(window, len(rewards))
    final_mean = sum(rewards[-w:]) / w
    lines = [
        "## Reward Moving Average\n\n",
        f"Mean reward over the last {w} episode(s): **{final_mean:+.1f}**\n\n",
    ]
    if solved_threshold is not None:
        status = "solved" if final_mean >= solved_threshold else "not yet solved"
        lines.append(f"Solved threshold: {solved_threshold:g} → **{status}**\n\n")
    return "".join(lines)


def _headline_metric_md(data: ExperimentData, analytics: GameAnalytics) -> str:
    fmt = analytics.headline_fmt or "{:.4f}".format
    return (
        "## Task Metrics\n\n"
        "| Metric | Value |\n"
        "|--------|-------|\n"
        f"| {analytics.headline_label} | {fmt(analytics.headline_fn(data))} |\n\n"
    )


def _task_metrics_table_md(data: ExperimentData, analytics: GameAnalytics | None = None) -> str:
    """Markdown table of config-independent task metrics for the greedy phase.

    With a ``GameAnalytics`` that declares a ``headline_fn`` the table reports
    that metric instead of the racing progress / finish-time rows; one with
    ``supports_finish_time=False`` and no headline yields no table.
    """
    sims = data.greedy_sims
    if not sims:
        return ""
    if analytics is not None and analytics.headline_fn is not None:
        return _headline_metric_md(data, analytics)
    if analytics is not None and not analytics.supports_finish_time:
        return ""
    finished_sims = [s for s in sims if s.finish_time_s is not None]
    finish_rate = len(finished_sims) / len(sims)
    best_progress = max(s.final_track_progress for s in sims)
    mean_progress = sum(s.final_track_progress for s in sims) / len(sims)
    lats = [s.mean_abs_lateral_offset for s in sims if s.mean_abs_lateral_offset is not None]
    mean_lat = sum(lats) / len(lats) if lats else None
    lines = [
        "## Task Metrics (config-independent)\n\n",
        "| Metric | Value |\n",
        "|--------|-------|\n",
        f"| Finish rate | {finish_rate:.1%} ({len(finished_sims)}/{len(sims)} sims) |\n",
        f"| Best track progress | {best_progress:.4f} |\n",
        f"| Mean track progress | {mean_progress:.4f} |\n",
    ]
    if finished_sims:
        finish_times = [s.finish_time_s for s in finished_sims if s.finish_time_s is not None]
        if finish_times:
            best_ft = min(finish_times)
            mean_ft = sum(finish_times) / len(finish_times)
            lines += [
                f"| Best finish time | {best_ft:.1f}s |\n",
                f"| Mean finish time | {mean_ft:.1f}s |\n",
            ]
    if mean_lat is not None:
        lines.append(f"| Mean abs lateral offset | {mean_lat:.3f}m |\n")
    return "".join(lines) + "\n"


def _fmt_duration(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    if h:
        return f"{h}h {m:02d}m {s:04.1f}s"
    if m:
        return f"{m}m {s:04.1f}s"
    return f"{s:.1f}s"


def _timings_md(data: ExperimentData) -> str:
    t = data.timings
    lines = [
        "## Timings\n\n",
        f"- **Start:** {t['start']}\n",
        f"- **End:** {t['end']}\n",
        f"- **Total runtime:** {_fmt_duration(t['total_s'])}\n\n",
        "| Phase | Duration |\n",
        "|-------|----------|\n",
    ]
    if t.get("probe_s") is not None:
        lines.append(f"| Probe | {_fmt_duration(t['probe_s'])} |\n")
    if t.get("cold_start_s") is not None:
        lines.append(f"| Cold-start | {_fmt_duration(t['cold_start_s'])} |\n")
    if t.get("greedy_s") is not None:
        lines.append(f"| Greedy | {_fmt_duration(t['greedy_s'])} |\n")
    return "".join(lines) + "\n"


def _summary_md(data: ExperimentData) -> str:
    lines = ["## Run Parameters\n\n"]
    if data.code_version:
        lines += ["### Code Version\n\n", f"`{data.code_version}`\n\n"]
    lines += ["### Training\n\n", "| Parameter | Value |\n", "|-----------|-------|\n"]
    if data.track:
        lines.append(f"| track | {data.track} |\n")
    for k, v in data.training_params.items():
        lines.append(f"| {k} | {v} |\n")
    lines.append("\n### Reward Config\n\n")
    if os.path.exists(data.reward_config_file):
        with open(data.reward_config_file) as f:
            cfg = yaml.safe_load(f)
        lines.append("| Parameter | Value |\n|-----------|-------|\n")
        for k, v in cfg.items():
            lines.append(f"| {k} | {v} |\n")
    else:
        lines.append(f"_(reward config not found at `{data.reward_config_file}`)_\n")
    return "".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Grid search summary
# ---------------------------------------------------------------------------


def _gs_stats(data: ExperimentData) -> dict:
    sims = data.greedy_sims
    if not sims:
        return {
            "best_reward": float("-inf"),
            "n_improvements": 0,
            "first_improvement_sim": None,
            "accel_pct": None,
            "greedy_runtime_s": data.timings.get("greedy_s"),
            "finish_rate": 0.0,
            "best_track_progress": 0.0,
            "best_finish_time_s": None,
            "best_canonical_score": None,
        }
    best_reward = max(s.reward for s in sims)
    n_improvements = sum(1 for s in sims if s.improved)
    improved_sims = [s.sim for s in sims if s.improved]
    first_improvement_sim = improved_sims[0] if improved_sims else None
    best_sim = max(sims, key=lambda s: s.reward)
    b, c, a = best_sim.throttle_counts
    total = (b + c + a) or 1
    accel_pct = 100 * a / total
    # Task metrics (config-independent).
    finished_sims = [s for s in sims if s.finish_time_s is not None]
    finish_rate = len(finished_sims) / len(sims)
    best_track_progress = max(s.final_track_progress for s in sims)
    finish_times = [s.finish_time_s for s in finished_sims if s.finish_time_s is not None]
    best_finish_time_s = min(finish_times) if finish_times else None
    canonical_scores = [s.canonical_score for s in sims if s.canonical_score is not None]
    best_canonical_score = max(canonical_scores) if canonical_scores else None
    return {
        "best_reward": best_reward,
        "n_improvements": n_improvements,
        "first_improvement_sim": first_improvement_sim,
        "accel_pct": accel_pct,
        "greedy_runtime_s": data.timings.get("greedy_s"),
        "finish_rate": finish_rate,
        "best_track_progress": best_track_progress,
        "best_finish_time_s": best_finish_time_s,
        "best_canonical_score": best_canonical_score,
    }


def plot_gs_comparison_rewards(runs: list[tuple[str, dict]], summary_dir: str) -> None:
    if not _HAS_MPL:
        return
    runs_sorted = sorted(runs, key=lambda x: x[1]["best_reward"])
    names = [r[0] for r in runs_sorted]
    rewards = [r[1]["best_reward"] for r in runs_sorted]
    n = len(names)
    colors = cm.RdYlGn(np.linspace(0.15, 0.85, n))
    fig, ax = plt.subplots(figsize=(10, max(4, n * 0.45)))
    bars = ax.barh(names, rewards, color=colors, edgecolor="white", linewidth=0.5)
    for bar, r in zip(bars, rewards):
        ax.text(r, bar.get_y() + bar.get_height() / 2, f"  {r:+.1f}", va="center", fontsize=8)
    ax.set_xlabel("Best Greedy Reward")
    ax.set_title("Grid Search — Best Reward per Experiment")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    _save(fig, os.path.join(summary_dir, "comparison_rewards.png"))


def plot_gs_comparison_canonical(runs: list[tuple[str, dict]], summary_dir: str) -> None:
    """Horizontal bar chart ranking experiments by best canonical score.

    Config-independent counterpart to plot_gs_comparison_rewards. No-op when
    no run in *runs* has a canonical score (e.g. non-TMNF games, or old data).
    """
    if not _HAS_MPL:
        return
    eligible = [(name, s) for name, s in runs if s.get("best_canonical_score") is not None]
    if not eligible:
        return
    runs_sorted = sorted(eligible, key=lambda x: x[1]["best_canonical_score"])
    names = [r[0] for r in runs_sorted]
    scores = [r[1]["best_canonical_score"] for r in runs_sorted]
    n = len(names)
    colors = cm.RdYlGn(np.linspace(0.15, 0.85, n))
    fig, ax = plt.subplots(figsize=(10, max(4, n * 0.45)))
    bars = ax.barh(names, scores, color=colors, edgecolor="white", linewidth=0.5)
    for bar, s in zip(bars, scores):
        ax.text(s, bar.get_y() + bar.get_height() / 2, f"  {s:+.1f}", va="center", fontsize=8)
    ax.set_xlabel("Best Canonical Score (config-independent)")
    ax.set_title("Grid Search — Best Canonical Score per Experiment")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    _save(fig, os.path.join(summary_dir, "comparison_canonical.png"))


def plot_gs_reward_trajectories(runs: list[tuple[str, ExperimentData]], summary_dir: str) -> None:
    """Cross-run line chart of best-reward-so-far over the greedy sim axis.

    Each experiment is one line.  When normalized rewards have been applied to
    the runs before this call (e.g. via SC2's ``_normalise_rewards_for_summary``),
    the chart reflects those normalized values, satisfying the requirement that
    all summary charts use comparable reward scales.
    """
    if not _HAS_MPL:
        return
    runs_with_sims = [(name, data) for name, data in runs if data.greedy_sims]
    if not runs_with_sims:
        return

    n = len(runs_with_sims)
    cmap = cm.tab10(np.linspace(0, 1, min(n, 10)))
    fig, ax = plt.subplots(figsize=(12, 5))

    for i, (name, data) in enumerate(runs_with_sims):
        sims_sorted = sorted(data.greedy_sims, key=lambda s: s.sim)
        xs = [s.sim for s in sims_sorted]
        running_best: list[float] = []
        best = float("-inf")
        for s in sims_sorted:
            best = max(best, s.reward)
            running_best.append(best)
        color = cmap[i % len(cmap)]
        ax.step(xs, running_best, where="post", color=color, linewidth=1.4, alpha=0.85, label=name)

    ax.axhline(0, color="black", linewidth=0.6, linestyle="--", alpha=0.4)
    ax.set_xlabel("Greedy simulation")
    ax.set_ylabel("Best reward so far")
    ax.set_title("Grid Search — Reward Trajectory per Experiment")
    ax.legend(fontsize=7, loc="lower right", ncol=max(1, n // 8))
    fig.tight_layout()
    _save(fig, os.path.join(summary_dir, "comparison_reward_trajectories.png"))


def _experiment_results_rel(data: ExperimentData, name: str, summary_dir: str) -> str:
    """Path of an experiment's ``results/`` dir relative to *summary_dir*.

    ``grid_search.py`` writes experiments to ``<experiment root>/<base>/<suffix>/``
    and the summary to ``<experiment root>/<base>__summary/``, so the experiment
    folder is located from the run's recorded ``weights_file`` /
    ``reward_config_file`` when that folder exists on this machine.  Falls back
    to the sibling layout ``../<name>/results`` (consolidated / distributed
    runs whose recorded paths are not local).
    """
    for recorded in (data.weights_file, data.reward_config_file):
        if not recorded:
            continue
        results_dir = os.path.join(os.path.dirname(recorded), "results")
        if os.path.isdir(results_dir):
            try:
                return os.path.relpath(results_dir, summary_dir).replace(os.sep, "/")
            except ValueError:  # different drives on Windows
                continue
    return f"../{name}/results"


def plot_gs_comparison_task_metrics(
    runs: list[tuple[str, dict]],
    summary_dir: str,
    metric_label: str = "Best Track Progress",
    fmt: Callable[[float], str] | None = None,
) -> None:
    """Horizontal bar chart of the primary task metric per experiment (config-independent).

    *fmt* formats the bar labels; supplying it also autoscales the
    x-axis instead of the fraction-scaled limit so non-fraction metrics are not squashed.
    """
    if not _HAS_MPL:
        return
    runs_sorted = sorted(runs, key=lambda x: x[1]["task_metric"])
    names = [r[0] for r in runs_sorted]
    progress = [r[1]["task_metric"] for r in runs_sorted]
    n = len(names)
    colors = cm.RdYlGn(np.linspace(0.15, 0.85, n))
    fig, ax = plt.subplots(figsize=(10, max(4, n * 0.45)))
    bars = ax.barh(names, progress, color=colors, edgecolor="white", linewidth=0.5)
    for bar, p in zip(bars, progress):
        ax.text(p, bar.get_y() + bar.get_height() / 2, "  " + (fmt(p) if fmt else f"{p:.3f}"), va="center", fontsize=8)
    ax.set_xlabel(
        f"{metric_label} (fraction, config-independent)" if fmt is None else f"{metric_label} (config-independent)"
    )
    ax.set_title(f"Grid Search — {metric_label} per Experiment")
    if fmt is None:
        ax.set_xlim(0, max(max(progress) * 1.1, 1.05))
    else:
        ax.margins(x=0.15)  # autoscale: custom metrics may be negative or unbounded
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    _save(fig, os.path.join(summary_dir, "comparison_task_metrics.png"))


def infer_varied_summary_keys(runs: list[tuple[str, ExperimentData]]) -> list[str]:
    """Infer varied keys across training params and reward config files.

    This is used by summary-generation paths that reconstruct runs from
    experiment_data.json (e.g. redo/consolidate), keeping their varied-key
    detection aligned with the analytics summary strategy.
    """
    training_keys: set[str] = set()
    reward_keys: set[str] = set()
    reward_cfg_by_run: dict[int, dict] = {}

    for idx, (_, data) in enumerate(runs):
        training_keys.update(data.training_params.keys())
        reward_cfg: dict = {}
        path = data.reward_config_file
        if path and os.path.exists(path):
            try:
                with open(path) as f:
                    parsed = yaml.safe_load(f) or {}
                if isinstance(parsed, dict):
                    reward_cfg = parsed
            except (OSError, UnicodeDecodeError, yaml.YAMLError):
                logger.warning("Failed to read reward config: %s", path)
        reward_cfg_by_run[idx] = reward_cfg
        reward_keys.update(reward_cfg.keys())

    varied_training = {k for k in training_keys if len({str(data.training_params.get(k)) for _, data in runs}) > 1}
    varied_reward = {
        k for k in reward_keys if len({str(reward_cfg_by_run[idx].get(k)) for idx, _ in enumerate(runs)}) > 1
    }
    return sorted(varied_training | varied_reward)


def save_grid_summary(
    runs: list[tuple[str, ExperimentData]],
    varied_keys: list[str],
    summary_dir: str,
    base_name: str,
    extra_plots_fn=None,
    task_metric_fn=None,
    task_metric_label: str = DEFAULT_TASK_METRIC_LABEL,
    task_metric_fmt=None,
    analytics: GameAnalytics | None = None,
) -> None:
    """Generate a cross-experiment summary report and plots in *summary_dir*.

    extra_plots_fn: optional callable(runs, summary_dir) for game-specific plots.
    task_metric_fn: optional callable(ExperimentData) -> float; replaces
        best_track_progress as the primary task metric.  When None, falls back
        to best_track_progress (TMNF) or 0.0 for games that do not populate it.
    task_metric_label: display name used in the chart, table column, and per-
        experiment stats row.
    task_metric_fmt: optional callable(float) -> str for formatting the metric
        value.  When None, defaults to "{:.4f}".format.
        Pass e.g. "{:.1%}".format for rate/percentage metrics.
    analytics: optional ``GameAnalytics``.  When ``task_metric_fn`` is not
        given, its headline metric supplies the fn, and the label / format
        unless those are passed explicitly.  An explicit ``task_metric_fn``
        wins outright: nothing is borrowed from *analytics*.
    The capability flags on *analytics* gate the racing-only output: with
    ``supports_finish_time=False`` the Finish Rate / Best Finish Time columns
    and rows and the per-experiment task-metrics image link are omitted; with
    ``supports_throttle=False`` the Accel % column and row are omitted (and the
    best-run image link too when ``supports_path`` is also ``False``).  With
    ``analytics=None`` or default flags the output is unchanged.
    """
    spec = analytics or RACING_ANALYTICS
    show_finish = spec.supports_finish_time
    show_accel = spec.supports_throttle
    if analytics is not None and analytics.headline_fn is not None and task_metric_fn is None:
        task_metric_fn = analytics.headline_fn
        if task_metric_label == DEFAULT_TASK_METRIC_LABEL:
            task_metric_label = analytics.headline_label
        if task_metric_fmt is None:
            task_metric_fmt = analytics.headline_fmt
    os.makedirs(summary_dir, exist_ok=True)
    stats = [(name, _gs_stats(data)) for name, data in runs]

    # Inject task_metric into each stats dict (custom fn or fallback to track progress).
    stats_by_name = {name: s for name, s in stats}
    if task_metric_fn is not None:
        for name, data in runs:
            stats_by_name[name]["task_metric"] = task_metric_fn(data)
    else:
        for name, s in stats:
            s["task_metric"] = s["best_track_progress"]

    # Primary ranking: task metric (config-independent); secondary: reward.
    ranked_by_progress = sorted(stats, key=lambda x: (-x[1]["task_metric"], -x[1]["best_reward"]))
    ranked_by_reward = sorted(stats, key=lambda x: -x[1]["best_reward"])

    plot_gs_comparison_rewards([(name, s) for name, s in ranked_by_reward], summary_dir)
    plot_gs_comparison_canonical([(name, s) for name, s in ranked_by_reward], summary_dir)
    plot_gs_comparison_task_metrics(
        [(name, s) for name, s in ranked_by_progress],
        summary_dir,
        metric_label=task_metric_label,
        fmt=task_metric_fmt,
    )
    plot_gs_reward_trajectories(runs, summary_dir)
    if extra_plots_fn is not None:
        extra_plots_fn(runs, summary_dir)

    _fmt_task = task_metric_fmt if task_metric_fmt is not None else "{:.4f}".format

    lines = [
        f"# Grid Search Summary: {base_name}\n\n",
        f"{len(runs)} experiments.\n\n",
    ]
    versions_to_runs: dict[str, list[str]] = {}
    for name, data in runs:
        version = data.code_version or "unknown"
        versions_to_runs.setdefault(version, []).append(name)
    lines += [
        "## Code Versions\n\n",
    ]
    for version in sorted(versions_to_runs):
        names = ", ".join(sorted(versions_to_runs[version]))
        lines.append(f"- `{version}` ({len(versions_to_runs[version])}): {names}\n")
    lines += [
        "\n",
        "## Rankings by Task Metrics (config-independent)\n\n",
        f"Ranked by {task_metric_label}, then by best reward.\n\n",
        "![Task metrics comparison](comparison_task_metrics.png)\n\n",
        f"| Rank | Experiment | {task_metric_label}"
        + (" | Finish Rate | Best Finish Time" if show_finish else "")
        + " | Best Reward |\n",
        "|------|-----------|---------------"
        + ("|-------------|-----------------" if show_finish else "")
        + "|-------------|\n",
    ]
    for rank, (name, s) in enumerate(ranked_by_progress, 1):
        prog = _fmt_task(s["task_metric"])
        fr = f"{s['finish_rate']:.1%}"
        bft = f"{s['best_finish_time_s']:.1f}s" if s["best_finish_time_s"] is not None else "—"
        fin_cells = f" {fr} | {bft} |" if show_finish else ""
        lines.append(f"| {rank} | {name} | {prog} |{fin_cells} {s['best_reward']:+.1f} |\n")
    lines.append("\n")

    has_canonical = any(s.get("best_canonical_score") is not None for _, s in stats)
    lines += [
        "## Rankings by Reward\n\n",
        "![Reward comparison](comparison_rewards.png)\n\n",
        "![Reward trajectories](comparison_reward_trajectories.png)\n\n",
    ]
    if has_canonical:
        lines.append("![Canonical score comparison](comparison_canonical.png)\n\n")
    lines += [
        "| Rank | Experiment | Best Reward | Best Canonical | Improvements | First Improv. Sim |"
        + (" Accel % |" if show_accel else "")
        + " Greedy Time |\n",
        "|------|-----------|-------------|-----------------|--------------|-------------------|"
        + ("---------|" if show_accel else "")
        + "-------------|\n",
    ]
    for rank, (name, s) in enumerate(ranked_by_reward, 1):
        fi = str(s["first_improvement_sim"]) if s["first_improvement_sim"] is not None else "—"
        acc = f"{s['accel_pct']:.0f}%" if s["accel_pct"] is not None else "—"
        rt = _fmt_duration(s["greedy_runtime_s"]) if s["greedy_runtime_s"] else "—"
        bcs = f"{s['best_canonical_score']:+.1f}" if s["best_canonical_score"] is not None else "—"
        acc_cell = f" {acc} |" if show_accel else ""
        lines.append(
            f"| {rank} | {name} | {s['best_reward']:+.1f} | {bcs} | {s['n_improvements']} | {fi} |{acc_cell} {rt} |\n"
        )
    lines.append("\n")

    runs_by_name = {n: d for n, d in runs}
    for rank, (name, _) in enumerate(ranked_by_progress, 1):
        data = runs_by_name[name]
        s = stats_by_name[name]
        results_rel = _experiment_results_rel(data, name, summary_dir)
        lines.append(
            f"---\n\n## {rank}. {name}\n\n"
            f"**Best reward: {s['best_reward']:+.1f}** | "
            f"**{task_metric_label}: {_fmt_task(s['task_metric'])}**"
            + (f" | **Finish rate: {s['finish_rate']:.1%}**" if show_finish else "")
            + "\n\n"
        )
        if varied_keys and data.training_params:
            reward_cfg = {}
            if os.path.exists(data.reward_config_file):
                try:
                    with open(data.reward_config_file) as f:
                        parsed = yaml.safe_load(f) or {}
                    if isinstance(parsed, dict):
                        reward_cfg = parsed
                except (OSError, UnicodeDecodeError, yaml.YAMLError):
                    logger.warning("Failed to read reward config: %s", data.reward_config_file)
            all_params = {**data.training_params, **reward_cfg}
            lines.append("| Param | Value |\n|---|---|\n")
            for k in varied_keys:
                lines.append(f"| `{k}` | {all_params.get(k, '?')} |\n")
            lines.append("\n")
        fi = str(s["first_improvement_sim"]) if s["first_improvement_sim"] is not None else "—"
        acc = f"{s['accel_pct']:.1f}%" if s["accel_pct"] is not None else "—"
        bft = f"{s['best_finish_time_s']:.1f}s" if s["best_finish_time_s"] is not None else "—"
        bcs = f"{s['best_canonical_score']:+.1f}" if s["best_canonical_score"] is not None else "—"
        lines += [
            "| Stat | Value |\n|---|---|\n",
            f"| Code version | `{data.code_version or 'unknown'}` |\n",
            f"| {task_metric_label} | {_fmt_task(s['task_metric'])} |\n",
            f"| Best canonical score | {bcs} |\n",
        ]
        if show_finish:
            lines += [
                f"| Finish rate | {s['finish_rate']:.1%} |\n",
                f"| Best finish time | {bft} |\n",
            ]
        lines += [
            f"| Greedy improvements | {s['n_improvements']} |\n",
            f"| First improvement (sim) | {fi} |\n",
        ]
        if show_accel:
            lines.append(f"| Accel % of best run | {acc} |\n")
        if s["greedy_runtime_s"]:
            lines.append(f"| Greedy runtime | {_fmt_duration(s['greedy_runtime_s'])} |\n")
        lines.append("\n")
        # Every per-experiment image link is guarded on file existence: a game
        # that suppresses a plot (or never writes it) must not leave a dead link.
        per_exp_images = []
        if spec.supports_path or spec.supports_throttle:
            per_exp_images.append(("Best run path + throttle", "greedy_best_run.png"))
        per_exp_images.append(("Weight evolution", "greedy_weight_evolution.png"))
        per_exp_images.append(("Reward trajectory", "reward_trajectory.png"))
        if show_finish:
            per_exp_images.append(("Task metrics", "task_metrics.png"))
        for label, fname in per_exp_images:
            if os.path.exists(os.path.join(summary_dir, results_rel, fname)):
                lines.append(f"![{label}]({results_rel}/{fname})\n\n")

    report_path = os.path.join(summary_dir, "summary.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("".join(lines).rstrip("\n") + "\n")
    # Eagerly close all figures to prevent tkinter GC crashes from daemon threads
    if _HAS_MPL:
        plt.close("all")
    logger.info("Saved grid summary → %s", report_path)


# ---------------------------------------------------------------------------
# Experiment data JSON persistence (for grid-search consolidation)
# ---------------------------------------------------------------------------


def save_experiment_data_json(data: ExperimentData, results_dir: str, filename: str = "experiment_data.json") -> str:
    """Serialise *data* to *filename* inside *results_dir*.

    Returns the path to the written file.
    """
    from distributed.protocol import experiment_to_json

    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(experiment_to_json(data))
    logger.info("Saved experiment data → %s", path)
    return path


def load_experiment_data(experiment_dir: str) -> ExperimentData:
    """Load an ``ExperimentData`` from *experiment_dir*/results/experiment_data.json.

    *experiment_dir* is the top-level experiment folder (e.g.
    ``games/tmnf/experiments/a03_centerline/gs_v1__ms0.05``).
    """
    from distributed.protocol import experiment_from_dict

    path = os.path.join(experiment_dir, "results", "experiment_data.json")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    data = experiment_from_dict(d)
    logger.debug("Loaded experiment data ← %s", path)
    return data
