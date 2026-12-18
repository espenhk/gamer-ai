"""Tests for ViZDoom-specific analytics output."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from framework.analytics import ExperimentData, GreedySimResult
from games.vizdoom.analytics import save_experiment_results


class TestVizDoomAnalytics(unittest.TestCase):
    def test_report_includes_metrics_and_artifacts(self):
        sims = [
            GreedySimResult(
                sim=i,
                reward=r,
                improved=True,
                throttle_counts=[0, 0, 0],
                total_steps=s,
                game_extras={"action_counts": ac},
            )
            for i, (r, s, ac) in enumerate([(-50.0, 40, {0: 10, 1: 30}), (60.0, 12, {1: 5, 4: 7})], start=1)
        ]
        data = ExperimentData(
            experiment_name="vizdoom-smoke",
            probe_results=[],
            cold_start_restarts=[],
            greedy_sims=sims,
            probe_floor=None,
            weights_file="policy_weights.yaml",
            reward_config_file="reward_config.yaml",
            training_params={},
            timings={"start": "s", "end": "e", "total_s": 1.0, "probe_s": None, "cold_start_s": None, "greedy_s": 1.0},
            track="basic",
        )
        with tempfile.TemporaryDirectory() as tmp:
            save_experiment_results(data, tmp)
            report = Path(tmp, "results.md").read_text(encoding="utf-8")
            self.assertIn("## ViZDoom Metrics", report)
            self.assertIn("Best episode return", report)
            for name in ("vizdoom_episode_returns.png", "vizdoom_episode_lengths.png", "vizdoom_action_histogram.png"):
                self.assertTrue(Path(tmp, name).exists(), name)


if __name__ == "__main__":
    unittest.main()
