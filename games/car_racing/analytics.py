"""CarRacing-specific analytics.

Reuses the game-agnostic action-distribution / best-run / termination-reason
plots from games/torcs/analytics.py (they only touch generic ExperimentData /
RunTrace fields) and adds two CarRacing-specific plots: action-value
histograms (gas / brake / steering) and a speed trace of the best run.

Entry point called by main.py:
    save_experiment_results(data: ExperimentData, results_dir: str) -> None
"""

from __future__ import annotations

import logging
import os
import sys

import matplotlib
import numpy as np

if "matplotlib.pyplot" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

from framework.analytics import (
    ExperimentData,
    GameAnalytics,
    GreedyColumn,
    GreedySimResult,
    _cold_start_table_md,
    _greedy_table_md,
    _probe_table_md,
    _reward_moving_average_md,
    _summary_md,
    _task_metrics_table_md,
    _timings_md,
    plot_cold_start_rewards,
    plot_greedy_rewards,
    plot_probe_rewards,
    plot_reward_moving_average,
    plot_reward_trajectory,
)
from framework.analytics import save_grid_summary as _framework_save_grid_summary
from games.car_racing.reward import episode_length_note
from games.torcs.analytics import (
    plot_cold_start_action_dist,
    plot_cold_start_best_run,
    plot_greedy_action_dist,
    plot_greedy_best_run,
    plot_termination_reasons,
)

logger = logging.getLogger(__name__)

# CarRacing's published "solved" line: average score >= 900 over 100 consecutive
# episodes.  It applies to the standard score (Gymnasium's own reward), not to
# the shaped training reward (issue #655).
SOLVED_REWARD_THRESHOLD = 900.0
SOLVED_WINDOW_EPISODES = 100


def _best_episode_return(data: ExperimentData) -> float:
    """Headline task metric: best shaped episode return in the greedy phase."""
    return max((s.reward for s in data.greedy_sims), default=0.0)


# CarRacing has gas/brake (throttle plots apply) and an episode-return headline,
# but its env reports no ``track_progress`` / ``finish_time`` / world position
# (``pos_x``/``pos_z``), so path and finish-time panels are declared off.
def _col_standard(s: GreedySimResult) -> str:
    score = s.extra("standard_score")
    if score is None:
        return "—"
    return f"~{score:+.1f}" if s.extra("standard_score_estimated") else f"{score:+.1f}"


def _col_tiles(s: GreedySimResult) -> str:
    visited, total = s.extra("tiles_visited"), s.extra("tiles_total")
    return "—" if visited is None or total is None else f"{visited}/{total}"


def _col_lap_time(s: GreedySimResult) -> str:
    return "—" if s.finish_time_s is None else f"{s.finish_time_s:.1f}s"


CAR_RACING_ANALYTICS = GameAnalytics(
    greedy_columns=(
        "steps",
        GreedyColumn("Standard", _col_standard),
        GreedyColumn("Tiles", _col_tiles, 7),
        GreedyColumn("Lap time", _col_lap_time),
    ),
    headline_fn=_best_episode_return,
    headline_label="Best episode return (shaped)",
    headline_fmt="{:+.1f}".format,
    supports_throttle=True,
    supports_path=False,
    supports_finish_time=False,
)


def _crash_threshold(data: ExperimentData) -> float:
    """``crash_threshold_m`` of this run (reward config file, else the default)."""
    from games.car_racing.reward import CarRacingRewardConfig

    try:
        return CarRacingRewardConfig.from_yaml(data.reward_config_file).crash_threshold_m
    except (OSError, TypeError, ValueError, AttributeError):
        return CarRacingRewardConfig().crash_threshold_m


def _termination_rates_md(data: ExperimentData) -> str:
    """Off-track statistics plus the true termination breakdown (greedy phase).

    *Off-track* is derived from ``crash_threshold_m``: the env counts steps where
    the Euclidean distance to the nearest centreline point exceeds it (world units) and
    reports a per-episode step fraction (``game_extras``).  The same threshold
    drives off-track termination (``off_track_patience_steps`` consecutive steps
    beyond it), so with termination on the fraction is bounded by the patience
    window.  The termination breakdown is the env's real outcome: "crash" is
    either that off-track termination or gymnasium ending the episode because the
    car left the (much wider than the road) playfield.
    """
    sims = data.greedy_sims
    if not sims:
        return ""
    n = len(sims)
    counts = {"crash": 0, "finish": 0, "timeout": 0}
    for s in sims:
        if s.termination_reason in counts:
            counts[s.termination_reason] += 1
    lines = ["## Off-track / Termination\n\n"]
    fracs = [s.extra("off_track_step_fraction") for s in sims]
    fracs = [f for f in fracs if f is not None]
    if fracs:
        went_off = sum(1 for s in sims if s.extra("ever_off_track"))
        lines += [
            f"| Off-track metric (`crash_threshold_m = {_crash_threshold(data)}`) | Value |\n",
            "|--------|-------|\n",
            f"| Episodes that went off track | {went_off / len(fracs):.1%} ({went_off}/{len(fracs)} sims) |\n",
            f"| Mean off-track step fraction | {sum(fracs) / len(fracs):.1%} |\n\n",
        ]
    lines += [
        "| Termination | Rate |\n",
        "|---------|------|\n",
        f"| Crash (off track / left playfield) | {counts['crash'] / n:.1%} ({counts['crash']}/{n} sims) |\n",
        f"| Lap finished | {counts['finish'] / n:.1%} ({counts['finish']}/{n} sims) |\n",
        f"| Timeout | {counts['timeout'] / n:.1%} ({counts['timeout']}/{n} sims) |\n\n",
    ]
    return "".join(lines)


def _standard_sims(data: ExperimentData) -> list[GreedySimResult]:
    return [s for s in data.greedy_sims if s.extra("standard_score") is not None]


def _standard_score_md(data: ExperimentData) -> str:
    """Standard-score section.  Runs recorded before issue #655 have no such score."""
    sims = _standard_sims(data)
    lines = ["## Standard score\n\n"]
    if not sims:
        lines.append(
            "Not recorded for this run. The rewards in this report are shaped by "
            f'`reward_config.yaml` and are not comparable with the {SOLVED_REWARD_THRESHOLD:g} "solved" line.\n\n'
        )
        return "".join(lines)
    recent = sims[-SOLVED_WINDOW_EPISODES:]
    scores = [s.extra("standard_score") for s in recent]
    mean = float(np.mean(scores))
    times = [s.finish_time_s for s in recent if s.finish_time_s is not None]
    laps = sum(1 for s in recent if s.extra("lap_completed"))
    estimated = sum(1 for s in recent if s.extra("standard_score_estimated"))
    lines += [
        f"Gymnasium's own reward (an estimate for episodes cut off off-track, marked `~` below and with a cross in the plot), over the last {len(recent)} recorded training episode(s). "
        "Training episodes use exploration noise and the training tracks, so this is not the benchmark: "
        "measure that with `python main.py <experiment> --game car_racing --eval`. "
        "Population policies (genetic) record one episode per generation, from the best individual.\n\n",
        "| Metric | Value |\n",
        "|--------|-------|\n",
        f"| Estimated episodes (cut off off-track) | {estimated}/{len(recent)} |\n",
        f"| Mean | {mean:+.1f} |\n",
        f"| Median | {float(np.median(scores)):+.1f} |\n",
        f"| Best | {max(scores):+.1f} |\n",
        f"| Share at {SOLVED_REWARD_THRESHOLD:g} or more | "
        f"{sum(s >= SOLVED_REWARD_THRESHOLD for s in scores) / len(scores):.1%} |\n",
        f"| Laps completed | {laps / len(recent):.1%} ({laps}/{len(recent)}) |\n",
    ]
    if times:
        lines.append(f"| Lap time, mean / best | {float(np.mean(times)):.1f}s / {min(times):.1f}s |\n")
    note = episode_length_note(data.training_params)
    if note:
        lines.append(f"\n{note}\n\n")
    else:
        status = "solved" if mean >= SOLVED_REWARD_THRESHOLD else "not yet solved"
        caveat = f" ({estimated} of {len(recent)} scores are estimates)" if estimated else ""
        lines.append(f"\nMean against the {SOLVED_REWARD_THRESHOLD:g} line: **{status}**{caveat}\n\n")
    return "".join(lines)


def plot_standard_scores(data: ExperimentData, results_dir: str) -> None:
    """Standard score per recorded episode with its rolling mean and the 900 line.

    Estimated scores (episodes cut off off-track) are drawn as crosses.
    """
    sims = _standard_sims(data)
    if not sims:
        return
    xs = [s.sim for s in sims]
    scores = [s.extra("standard_score") for s in sims]
    w = min(SOLVED_WINDOW_EPISODES, len(scores))
    cumulative = np.concatenate([[0.0], np.cumsum(scores)])
    means = [(cumulative[i + 1] - cumulative[max(0, i + 1 - w)]) / min(i + 1, w) for i in range(len(scores))]

    fig, ax = plt.subplots(figsize=(10, 5))
    for estimated, marker, color, label in (
        (False, "o", "#95a5a6", "standard score"),
        (True, "x", "#d35400", "estimated (cut off off-track)"),
    ):
        group = [s for s in sims if bool(s.extra("standard_score_estimated")) is estimated]
        if group:
            ax.scatter(
                [s.sim for s in group],
                [s.extra("standard_score") for s in group],
                marker=marker,
                color=color,
                s=14,
                alpha=0.5,
                label=label,
            )
    ax.plot(xs, means, color="#2980b9", linewidth=2.0, label=f"rolling mean (window={w})")
    ax.axhline(SOLVED_REWARD_THRESHOLD, color="#27ae60", linestyle="--", label=f"{SOLVED_REWARD_THRESHOLD:g}")
    ax.set_title(f"{data.experiment_name} — Standard Score")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Standard score")
    ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "standard_score.png"))


def _save(fig, path: str) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _best_sim(data: ExperimentData) -> GreedySimResult | None:
    if not data.greedy_sims:
        return None
    return max(data.greedy_sims, key=lambda s: s.reward)


def plot_action_histograms(data: ExperimentData, results_dir: str) -> None:
    """Gas / brake / steering value histograms over the best greedy run."""
    best = _best_sim(data)
    if best is None or not best.trace or not best.trace.throttle_state:
        return

    gas = [t[0] for t in best.trace.throttle_state]
    brake = [t[1] for t in best.trace.throttle_state]
    steer = [t[2] for t in best.trace.throttle_state if len(t) > 2]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].hist(gas, bins=20, range=(0.0, 1.0), color="#27ae60", edgecolor="white")
    axes[0].set_title("Gas")
    axes[1].hist(brake, bins=20, range=(0.0, 1.0), color="#c0392b", edgecolor="white")
    axes[1].set_title("Brake")
    if steer:
        axes[2].hist(steer, bins=20, range=(-1.0, 1.0), color="#2980b9", edgecolor="white")
    axes[2].set_title("Steering")

    for ax in axes:
        ax.set_xlabel("Value")
        ax.set_ylabel("Steps")
    fig.suptitle(f"{data.experiment_name} — Best Run Action Distribution (sim {best.sim}, reward {best.reward:+.1f})")
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "action_histograms.png"))


def plot_speed_trace(data: ExperimentData, results_dir: str) -> None:
    """Speed trace (m/s) of the best greedy run."""
    best = _best_sim(data)
    if best is None or not best.trace or not best.trace.speed_trace:
        return

    speeds = best.trace.speed_trace
    xs = range(len(speeds))

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(xs, speeds, color="#8e44ad", linewidth=1.0, alpha=0.9)
    ax.set_title(f"{data.experiment_name} — Best Run Speed Trace (sim {best.sim}, reward {best.reward:+.1f})")
    ax.set_xlabel("Sampled step")
    ax.set_ylabel("Speed (m/s)")
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "speed_trace.png"))


def save_experiment_results(data: ExperimentData, results_dir: str) -> None:
    """Generate all plots and write a results.md report to *results_dir*."""
    os.makedirs(results_dir, exist_ok=True)

    sections = [
        f"# Experiment: {data.experiment_name}\n\n**Game:** CarRacing-v3\n\n",
        _timings_md(data),
        _summary_md(data),
    ]

    if data.probe_results:
        plot_probe_rewards(data, results_dir)
        sections.append(_probe_table_md(data))
        sections.append("\n![Probe rewards](probe_rewards.png)\n\n")

    if data.cold_start_restarts:
        plot_cold_start_rewards(data, results_dir)
        plot_cold_start_action_dist(data, results_dir, CAR_RACING_ANALYTICS)
        plot_cold_start_best_run(data, results_dir, CAR_RACING_ANALYTICS)
        sections.append(_cold_start_table_md(data))
        sections.append("\n![Cold-start best rewards](cold_start_best_rewards.png)\n\n")
        if os.path.exists(os.path.join(results_dir, "cold_start_action_dist.png")):
            sections.append("![Cold-start action distribution](cold_start_action_dist.png)\n\n")
        if os.path.exists(os.path.join(results_dir, "cold_start_best_run.png")):
            sections.append("![Cold-start best run](cold_start_best_run.png)\n\n")

    if data.greedy_sims:
        plot_greedy_rewards(data, results_dir)
        plot_greedy_action_dist(data, results_dir, CAR_RACING_ANALYTICS)
        plot_greedy_best_run(data, results_dir, CAR_RACING_ANALYTICS)
        plot_termination_reasons(data, results_dir)
        plot_action_histograms(data, results_dir)
        plot_speed_trace(data, results_dir)
        sections.append(_greedy_table_md(data, CAR_RACING_ANALYTICS))
        sections.append(_task_metrics_table_md(data, CAR_RACING_ANALYTICS))
        sections.append(_termination_rates_md(data))
        sections.append("\n![Greedy rewards](greedy_rewards.png)\n\n")
        if os.path.exists(os.path.join(results_dir, "greedy_action_dist.png")):
            sections.append("![Greedy action distribution](greedy_action_dist.png)\n\n")
        if os.path.exists(os.path.join(results_dir, "greedy_best_run.png")):
            sections.append("![Greedy best run](greedy_best_run.png)\n\n")
        sections.append("![Termination reasons](termination_reasons.png)\n\n")
        if os.path.exists(os.path.join(results_dir, "action_histograms.png")):
            sections.append("![Action histograms](action_histograms.png)\n\n")
        if os.path.exists(os.path.join(results_dir, "speed_trace.png")):
            sections.append("![Speed trace](speed_trace.png)\n\n")

        plot_standard_scores(data, results_dir)
        sections.append(_standard_score_md(data))
        if os.path.exists(os.path.join(results_dir, "standard_score.png")):
            sections.append("![Standard score](standard_score.png)\n\n")

        # The shaped reward: no "solved" line, it is on a different scale.
        plot_reward_moving_average(data, results_dir, window=SOLVED_WINDOW_EPISODES)
        sections.append(_reward_moving_average_md(data, window=SOLVED_WINDOW_EPISODES))
        sections.append("![Reward moving average](reward_moving_average.png)\n\n")

    plot_reward_trajectory(data, results_dir)
    sections.append("## Additional Plots\n\n")
    sections.append("![Reward trajectory](reward_trajectory.png)\n\n")

    report_path = os.path.join(results_dir, "results.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("".join(sections).rstrip("\n") + "\n")

    n = len(os.listdir(results_dir))
    logger.info("Saved %d file(s) to %s/ (report: results.md)", n, results_dir)


def save_grid_summary(
    runs: list[tuple[str, ExperimentData]],
    varied_keys: list[str],
    summary_dir: str,
    base_name: str,
) -> None:
    """Grid summary ranked by episode return, honouring ``CAR_RACING_ANALYTICS`` flags."""
    _framework_save_grid_summary(runs, varied_keys, summary_dir, base_name, analytics=CAR_RACING_ANALYTICS)
