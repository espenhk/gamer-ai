"""Tests for gym_classic analytics output."""

from __future__ import annotations

from pathlib import Path

from framework.analytics import ExperimentData, GreedySimResult
from games.gym_classic.analytics import (
    _solved_threshold,
    plot_action_histogram,
    save_experiment_results,
)


def _data(track="CartPole-v1", sims=None):
    sims = (
        sims
        if sims is not None
        else [
            GreedySimResult(
                sim=1,
                reward=20.0,
                improved=True,
                throttle_counts=[0, 0, 0],
                total_steps=20,
                termination_reason="crash",
                game_extras={"action_counts": {0: 8, 1: 12}},
            ),
            GreedySimResult(
                sim=2,
                reward=500.0,
                improved=True,
                throttle_counts=[0, 0, 0],
                total_steps=500,
                termination_reason="timeout",
                game_extras={"action_counts": {0: 250, 1: 250}},
            ),
        ]
    )
    return ExperimentData(
        experiment_name="gc-smoke",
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
    assert "## Gym Classic Metrics" in report
    assert "Best episode return" in report and "crash: 1, timeout: 1" in report
    assert "Solved threshold: 475 → **" in report
    for name in (
        "gym_classic_episode_returns.png",
        "gym_classic_episode_lengths.png",
        "gym_classic_termination_outcomes.png",
        "gym_classic_action_histogram.png",
        "reward_moving_average.png",
    ):
        assert name in report
        assert Path(tmp_path, name).exists()


def test_solved_threshold_lookup():
    assert _solved_threshold(_data("CartPole-v1")) == 475.0
    assert _solved_threshold(_data("MountainCar-v0")) == -110.0
    assert _solved_threshold(_data("Pendulum-v1")) is None  # Gymnasium publishes none
    assert _solved_threshold(_data("not-an-env")) is None


def test_continuous_env_report_has_no_action_histogram(tmp_path):
    sims = [GreedySimResult(sim=1, reward=-900.0, improved=True, throttle_counts=[0, 0, 0], total_steps=200)]
    save_experiment_results(_data("Pendulum-v1", sims), str(tmp_path))
    report = Path(tmp_path, "results.md").read_text(encoding="utf-8")
    assert "gym_classic_action_histogram.png" not in report
    assert "Solved threshold" not in report
    assert not Path(tmp_path, "gym_classic_action_histogram.png").exists()


def test_no_greedy_sims_still_writes_a_report(tmp_path):
    save_experiment_results(_data(sims=[]), str(tmp_path))
    assert Path(tmp_path, "results.md").exists()
    assert plot_action_histogram(_data(sims=[]), str(tmp_path)) is False
