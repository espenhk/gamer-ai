"""Tests for gym_mujoco analytics output."""

from __future__ import annotations

from pathlib import Path

from framework.analytics import ExperimentData, GreedySimResult
from games.gym_mujoco.analytics import (
    _solved_threshold,
    plot_episode_lengths,
    plot_episode_returns,
    plot_termination_outcomes,
    save_experiment_results,
)


def _data(track="Hopper-v5", sims=None):
    sims = (
        sims
        if sims is not None
        else [
            GreedySimResult(
                sim=1,
                reward=35.0,
                improved=True,
                throttle_counts=[0, 0, 0],
                total_steps=40,
                termination_reason="crash",
            ),
            GreedySimResult(
                sim=2,
                reward=900.0,
                improved=True,
                throttle_counts=[0, 0, 0],
                total_steps=1000,
                termination_reason="timeout",
            ),
        ]
    )
    return ExperimentData(
        experiment_name="gm-smoke",
        probe_results=[],
        cold_start_restarts=[],
        greedy_sims=sims,
        probe_floor=None,
        weights_file="policy_weights.yaml",
        reward_config_file="reward_config.yaml",
        training_params={},
        timings={"start": "s", "end": "e", "total_s": 1.0, "probe_s": None, "cold_start_s": None, "greedy_s": 1.0},
        track=track,
    )


def test_report_and_plots_written(tmp_path):
    save_experiment_results(_data(), str(tmp_path))
    report = Path(tmp_path, "results.md").read_text(encoding="utf-8")
    assert "## Gym MuJoCo Metrics" in report
    assert "Best episode return" in report and "crash: 1, timeout: 1" in report
    assert "Episodes ending in a fall | 1 of 2" in report
    assert "Solved threshold: 3800 → **" in report
    for name in (
        "gym_mujoco_episode_returns.png",
        "gym_mujoco_episode_lengths.png",
        "gym_mujoco_termination_outcomes.png",
        "reward_moving_average.png",
    ):
        assert name in report
        assert Path(tmp_path, name).exists()


def test_no_action_histogram_for_continuous_actions(tmp_path):
    save_experiment_results(_data(), str(tmp_path))
    report = Path(tmp_path, "results.md").read_text(encoding="utf-8")
    assert "action_histogram" not in report
    assert not list(Path(tmp_path).glob("*action_histogram*"))


def test_solved_threshold_lookup():
    assert _solved_threshold(_data("Hopper-v5")) == 3800.0
    assert _solved_threshold(_data("HalfCheetah-v5")) == 4800.0
    assert _solved_threshold(_data("Walker2d-v5")) is None  # Gymnasium publishes none
    assert _solved_threshold(_data("not-an-env")) is None


def test_envs_without_a_threshold_omit_the_solved_line(tmp_path):
    save_experiment_results(_data("Humanoid-v5"), str(tmp_path))
    report = Path(tmp_path, "results.md").read_text(encoding="utf-8")
    assert "Solved threshold" not in report


def test_no_greedy_sims_still_writes_a_report(tmp_path):
    save_experiment_results(_data(sims=[]), str(tmp_path))
    assert Path(tmp_path, "results.md").exists()
    for fn in (plot_episode_returns, plot_episode_lengths, plot_termination_outcomes):
        assert fn(_data(sims=[]), str(tmp_path)) is False
