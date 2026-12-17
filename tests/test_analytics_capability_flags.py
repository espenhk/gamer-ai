"""Tests for the ``GameAnalytics`` capability flags (issue #445)."""

from __future__ import annotations

import os
import tempfile
import unittest

from framework.analytics import (
    RACING_ANALYTICS,
    ExperimentData,
    GameAnalytics,
    GreedySimResult,
    RunTrace,
    _task_metrics_table_md,
    plot_task_metrics,
)


def _sim(i, reward=1.0, finish=None, with_trace=True):
    trace = (
        RunTrace(
            pos_x=[0.0, 1.0, 2.0],
            pos_z=[0.0, 1.0, 0.5],
            throttle_state=[(1.0, 0.0, 0.0)] * 3,
            total_reward=reward,
        )
        if with_trace
        else None
    )
    return GreedySimResult(
        sim=i,
        reward=reward,
        improved=i == 1,
        throttle_counts=[1, 1, 2],
        total_steps=10,
        final_track_progress=0.5,
        finish_time_s=finish,
        trace=trace,
        termination_reason=None,
    )


def _data(sims):
    return ExperimentData(
        experiment_name="t",
        probe_results=[],
        cold_start_restarts=[],
        greedy_sims=sims,
        probe_floor=None,
        weights_file="w.yaml",
        reward_config_file="missing.yaml",
        training_params={},
        timings={"start": "s", "end": "e", "total_s": 1.0},
    )


class TestFlagDefaults(unittest.TestCase):
    def test_defaults_are_racing(self):
        for spec in (GameAnalytics(), RACING_ANALYTICS):
            self.assertTrue(spec.supports_throttle)
            self.assertTrue(spec.supports_path)
            self.assertTrue(spec.supports_finish_time)

    def test_declared_games(self):
        from games.atari.analytics import ATARI_ANALYTICS
        from games.minerl.analytics import MINERL_ANALYTICS
        from games.sc2.analytics import SC2_ANALYTICS

        for spec in (ATARI_ANALYTICS, MINERL_ANALYTICS, SC2_ANALYTICS):
            self.assertFalse(spec.supports_throttle)
            self.assertFalse(spec.supports_path)
            self.assertFalse(spec.supports_finish_time)


class TestFinishTimeGate(unittest.TestCase):
    def test_default_table_unchanged(self):
        d = _data([_sim(1, finish=12.0)])
        self.assertIn("Finish rate", _task_metrics_table_md(d))
        self.assertEqual(_task_metrics_table_md(d), _task_metrics_table_md(d, RACING_ANALYTICS))

    def test_unsupported_without_headline_yields_no_table(self):
        d = _data([_sim(1, finish=12.0)])
        self.assertEqual(_task_metrics_table_md(d, GameAnalytics(supports_finish_time=False)), "")

    def test_headline_wins_over_flag(self):
        d = _data([_sim(1)])
        spec = GameAnalytics(supports_finish_time=False, headline_fn=lambda _d: 0.5, headline_label="Rate")
        self.assertIn("Rate", _task_metrics_table_md(d, spec))

    def test_plot_task_metrics_gated(self):
        d = _data([_sim(1, finish=12.0)])
        with tempfile.TemporaryDirectory() as tmp:
            plot_task_metrics(d, tmp, GameAnalytics(supports_finish_time=False))
            self.assertFalse(os.path.exists(os.path.join(tmp, "task_metrics.png")))
            plot_task_metrics(d, tmp)
            self.assertTrue(os.path.exists(os.path.join(tmp, "task_metrics.png")))


class TestTmnfHelpersGate(unittest.TestCase):
    def _files(self, fn, data, spec):
        with tempfile.TemporaryDirectory() as tmp:
            fn(data, tmp, spec)
            return set(os.listdir(tmp))

    def test_best_run_default_and_gated(self):
        from games.tmnf import analytics as t

        d = _data([_sim(1)])
        self.assertIn("greedy_best_run.png", self._files(t.plot_greedy_best_run, d, None))
        self.assertIn("greedy_best_run.png", self._files(t.plot_greedy_best_run, d, RACING_ANALYTICS))
        # path only / throttle only still render; neither renders nothing
        self.assertIn("greedy_best_run.png", self._files(t.plot_greedy_best_run, d, GameAnalytics(supports_path=False)))
        self.assertIn(
            "greedy_best_run.png", self._files(t.plot_greedy_best_run, d, GameAnalytics(supports_throttle=False))
        )
        both_off = GameAnalytics(supports_path=False, supports_throttle=False)
        self.assertEqual(self._files(t.plot_greedy_best_run, d, both_off), set())

    def test_action_dist_gated(self):
        from games.tmnf import analytics as t

        d = _data([_sim(1)])
        self.assertIn("greedy_action_dist.png", self._files(t.plot_greedy_action_dist, d, None))
        self.assertEqual(self._files(t.plot_greedy_action_dist, d, GameAnalytics(supports_throttle=False)), set())

    def test_probe_paths_gated(self):
        from framework.analytics import ProbeResult
        from games.tmnf import analytics as t

        trace = RunTrace(pos_x=[0.0, 1.0], pos_z=[0.0, 1.0], throttle_state=[], total_reward=1.0)
        probe = ProbeResult(action_idx=0, action_name="a", reward=1.0, trace=trace)
        d = _data([])
        d.probe_results = [probe]
        self.assertIn("probe_paths.png", self._files(t.plot_probe_paths, d, None))
        self.assertEqual(self._files(t.plot_probe_paths, d, GameAnalytics(supports_path=False)), set())


class TestTorcsHelpersGate(unittest.TestCase):
    def test_throttle_plots_gated(self):
        from games.torcs import analytics as t

        d = _data([_sim(1)])
        off = GameAnalytics(supports_throttle=False)
        with tempfile.TemporaryDirectory() as tmp:
            t.plot_greedy_best_run(d, tmp, off)
            t.plot_greedy_action_dist(d, tmp, off)
            self.assertEqual(os.listdir(tmp), [])
            t.plot_greedy_best_run(d, tmp)
            t.plot_greedy_action_dist(d, tmp)
            self.assertEqual(set(os.listdir(tmp)), {"greedy_best_run.png", "greedy_action_dist.png"})


if __name__ == "__main__":
    unittest.main()
