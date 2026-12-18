"""Gymnasium classic-control analytics.

Entry point called by main.py::

    save_experiment_results(data: ExperimentData, results_dir: str) -> None

These envs have no track geometry, so the report focuses on episode return /
length, how episodes ended (finish / crash / timeout), which actions were
chosen, and — where Gymnasium publishes one — progress toward the env's
"solved" reward threshold.
"""

from __future__ import annotations

import logging
import os
from collections import Counter

try:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False

import numpy as np

from framework.analytics import (
    ExperimentData,
    _cold_start_table_md,
    _greedy_table_md,
    _probe_table_md,
    _reward_moving_average_md,
    _summary_md,
    _timings_md,
    plot_cold_start_rewards,
    plot_greedy_rewards,
    plot_probe_rewards,
    plot_reward_moving_average,
    plot_reward_trajectory,
)
from games.gym_classic.env_specs import resolve_env_spec

logger = logging.getLogger(__name__)

#: Rolling window used by Gymnasium's "solved" definitions.
SOLVED_WINDOW_EPISODES = 100

_REASON_COLORS = {"finish": "#27ae60", "crash": "#c0392b", "timeout": "#7f8c8d"}


def _save(fig: "Figure", path: str) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _solved_threshold(data: ExperimentData) -> float | None:
    """Gymnasium's published reward threshold for this run's env, or ``None``."""
    try:
        return resolve_env_spec(data.track).reward_threshold
    except ValueError:
        return None


def plot_episode_returns(data: ExperimentData, results_dir: str) -> bool:
    """Episode return per greedy sim with a best-so-far curve."""
    if not _HAS_MPL or not data.greedy_sims:
        return False
    sims = [s.sim for s in data.greedy_sims]
    returns = [s.reward for s in data.greedy_sims]
    best_so_far = np.maximum.accumulate(returns)

    fig, ax = plt.subplots(figsize=(max(8, len(sims) * 0.15), 5))
    ax.plot(sims, returns, color="#3498db", linewidth=1.2, marker="o", markersize=3, label="episode return")
    ax.step(sims, best_so_far, where="post", color="#e67e22", linewidth=2.0, label="best so far")
    ax.set_title(f"{data.experiment_name} — {data.track or 'gym_classic'} Episode Return")
    ax.set_xlabel("Simulation")
    ax.set_ylabel("Episode return")
    ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "gym_classic_episode_returns.png"))
    return True


def plot_episode_lengths(data: ExperimentData, results_dir: str) -> bool:
    """Env steps per greedy sim (summed over the generation for population-based policies)."""
    if not _HAS_MPL or not data.greedy_sims:
        return False
    sims = [s.sim for s in data.greedy_sims]
    lengths = [s.total_steps for s in data.greedy_sims]

    fig, ax = plt.subplots(figsize=(max(8, len(sims) * 0.15), 4))
    ax.plot(sims, lengths, color="#8e44ad", linewidth=1.2, marker="o", markersize=3)
    ax.set_title(f"{data.experiment_name} — Steps per Simulation")
    ax.set_xlabel("Simulation")
    ax.set_ylabel("Steps")
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "gym_classic_episode_lengths.png"))
    return True


def plot_termination_outcomes(data: ExperimentData, results_dir: str) -> bool:
    """Bar chart of how greedy episodes ended (finish / crash / timeout).

    Population-based loops record the *last* individual evaluated in each generation, not the best one.
    """
    if not _HAS_MPL or not data.greedy_sims:
        return False
    counts = Counter(s.termination_reason or "unknown" for s in data.greedy_sims)
    reasons = sorted(counts)
    fig, ax = plt.subplots(figsize=(max(5, len(reasons) * 1.4), 4))
    ax.bar(reasons, [counts[r] for r in reasons], color=[_REASON_COLORS.get(r, "#34495e") for r in reasons])
    ax.set_title(f"{data.experiment_name} — Episode Outcomes (one per simulation)")
    ax.set_ylabel("Episodes")
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "gym_classic_termination_outcomes.png"))
    return True


def _normalized_action_counts(action_counts: dict | None) -> dict[int, int]:
    normalized: dict[int, int] = {}
    for action_id, count in (action_counts or {}).items():
        try:
            normalized[int(action_id)] = normalized.get(int(action_id), 0) + int(count)
        except (TypeError, ValueError):
            continue
    return normalized


def plot_action_histogram(data: ExperimentData, results_dir: str) -> bool:
    """Aggregate action choices over the greedy phase (Discrete-action envs only)."""
    if not _HAS_MPL:
        return False
    per_sim = [c for c in (_normalized_action_counts(s.extra("action_counts")) for s in data.greedy_sims) if c]
    if not per_sim:
        return False
    action_ids = sorted({a for c in per_sim for a in c})
    totals = [sum(c.get(a, 0) for c in per_sim) for a in action_ids]

    fig, ax = plt.subplots(figsize=(max(5, len(action_ids) * 0.9), 4))
    ax.bar([f"action {a}" for a in action_ids], totals, color="#2980b9", edgecolor="white")
    ax.set_title(f"{data.experiment_name} — Action Histogram")
    ax.set_xlabel("Action index")
    ax.set_ylabel("Steps")
    fig.tight_layout()
    _save(fig, os.path.join(results_dir, "gym_classic_action_histogram.png"))
    return True


def _gym_classic_summary_md(data: ExperimentData) -> str:
    sims = data.greedy_sims
    if not sims:
        return ""
    returns = [s.reward for s in sims]
    lengths = [s.total_steps for s in sims]
    outcomes = Counter(s.termination_reason or "unknown" for s in sims)
    lines = [
        "## Gym Classic Metrics\n\n",
        "| Metric | Value |\n",
        "|--------|-------|\n",
        f"| Best episode return | {max(returns):+.1f} |\n",
        f"| Mean episode return | {float(np.mean(returns)):+.1f} |\n",
        f"| Mean steps per simulation | {float(np.mean(lengths)):.1f} |\n",
        "| Outcomes (one episode per simulation) | "
        + ", ".join(f"{k}: {v}" for k, v in sorted(outcomes.items()))
        + " |\n",
    ]
    return "".join(lines) + "\n"


def save_experiment_results(data: ExperimentData, results_dir: str) -> None:
    """Generate plots and write a results.md report to *results_dir*."""
    os.makedirs(results_dir, exist_ok=True)

    sections = [
        f"# Experiment: {data.experiment_name}\n\n**Game:** Gymnasium classic control ({data.track or 'unknown env'})\n\n",
        _timings_md(data),
        _summary_md(data),
    ]

    if data.probe_results:
        plot_probe_rewards(data, results_dir)
        sections.append(_probe_table_md(data))
        sections.append("\n![Probe rewards](probe_rewards.png)\n\n")

    if data.cold_start_restarts:
        plot_cold_start_rewards(data, results_dir)
        sections.append(_cold_start_table_md(data))
        sections.append("\n![Cold-start best rewards](cold_start_best_rewards.png)\n\n")

    if data.greedy_sims:
        plot_greedy_rewards(data, results_dir)
        sections.append(_greedy_table_md(data))
        sections.append("\n![Greedy rewards](greedy_rewards.png)\n\n")

        threshold = _solved_threshold(data)
        plot_reward_moving_average(data, results_dir, window=SOLVED_WINDOW_EPISODES, solved_threshold=threshold)
        sections.append(_reward_moving_average_md(data, window=SOLVED_WINDOW_EPISODES, solved_threshold=threshold))
        if threshold is not None:
            sections.append(
                "_The solved check compares against Gymnasium's published `reward_threshold` and is only "
                "meaningful with the default `reward_config.yaml` (no shaping)._\n\n"
            )
        sections.append("![Reward moving average](reward_moving_average.png)\n\n")

    plot_reward_trajectory(data, results_dir)
    wrote_returns = plot_episode_returns(data, results_dir)
    wrote_lengths = plot_episode_lengths(data, results_dir)
    wrote_outcomes = plot_termination_outcomes(data, results_dir)
    wrote_actions = plot_action_histogram(data, results_dir)
    sections.append(_gym_classic_summary_md(data))
    sections.append("## Additional Plots\n\n")
    if wrote_returns:
        sections.append("![Episode return](gym_classic_episode_returns.png)\n\n")
    if wrote_lengths:
        sections.append("![Episode length](gym_classic_episode_lengths.png)\n\n")
    if wrote_outcomes:
        sections.append("![Episode outcomes](gym_classic_termination_outcomes.png)\n\n")
    if wrote_actions:
        sections.append("![Action histogram](gym_classic_action_histogram.png)\n\n")
    sections.append("![Reward trajectory](reward_trajectory.png)\n\n")

    report_path = os.path.join(results_dir, "results.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("".join(sections).rstrip("\n") + "\n")

    n = len(os.listdir(results_dir))
    logger.info("Saved %d file(s) to %s/ (report: results.md)", n, results_dir)
