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
            "greedy_best_run.png",
            self._files(t.plot_greedy_best_run, d, GameAnalytics(supports_throttle=False)),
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


# Verbatim grid summary produced by the pre-#445 ``save_grid_summary`` for the
# fixture in ``_grid_runs`` (generated from the parent commit, not by this code).
_GOLDEN_RACING_SUMMARY = """# Grid Search Summary: gs

2 experiments.

## Code Versions

- `unknown` (2): a, b

## Rankings by Task Metrics (config-independent)

Ranked by Best Task Metric, then by best reward.

![Task metrics comparison](comparison_task_metrics.png)

| Rank | Experiment | Best Task Metric | Finish Rate | Best Finish Time | Best Reward |
|------|-----------|---------------|-------------|-----------------|-------------|
| 1 | a | 0.5000 | 50.0% | 12.0s | +3.0 |
| 2 | b | 0.5000 | 0.0% | — | +1.0 |

## Rankings by Reward

![Reward comparison](comparison_rewards.png)

![Reward trajectories](comparison_reward_trajectories.png)

| Rank | Experiment | Best Reward | Best Canonical | Improvements | First Improv. Sim | Accel % | Greedy Time |
|------|-----------|-------------|-----------------|--------------|-------------------|---------|-------------|
| 1 | a | +3.0 | — | 1 | 1 | 50% | — |
| 2 | b | +1.0 | — | 1 | 1 | 50% | — |

---

## 1. a

**Best reward: +3.0** | **Best Task Metric: 0.5000** | **Finish rate: 50.0%**

| Stat | Value |
|---|---|
| Code version | `unknown` |
| Best Task Metric | 0.5000 |
| Best canonical score | — |
| Finish rate | 50.0% |
| Best finish time | 12.0s |
| Greedy improvements | 1 |
| First improvement (sim) | 1 |
| Accel % of best run | 50.0% |

![Best run path + throttle](../a/results/greedy_best_run.png)

![Weight evolution](../a/results/greedy_weight_evolution.png)

![Reward trajectory](../a/results/reward_trajectory.png)

![Task metrics](../a/results/task_metrics.png)

---

## 2. b

**Best reward: +1.0** | **Best Task Metric: 0.5000** | **Finish rate: 0.0%**

| Stat | Value |
|---|---|
| Code version | `unknown` |
| Best Task Metric | 0.5000 |
| Best canonical score | — |
| Finish rate | 0.0% |
| Best finish time | — |
| Greedy improvements | 1 |
| First improvement (sim) | 1 |
| Accel % of best run | 50.0% |

![Best run path + throttle](../b/results/greedy_best_run.png)

![Weight evolution](../b/results/greedy_weight_evolution.png)

![Reward trajectory](../b/results/reward_trajectory.png)

![Task metrics](../b/results/task_metrics.png)
"""


def _grid_runs():
    return [
        ("a", _data([_sim(1, 2.0, finish=12.0), _sim(2, 3.0)])),
        ("b", _data([_sim(1, 1.0)])),
    ]


def _grid_md(analytics=None, save=None, weight_evolution=True):
    from framework.analytics import save_grid_summary

    with tempfile.TemporaryDirectory() as root:
        # Experiments sit beside the summary dir (``../<name>/results``); the
        # summary links ``greedy_weight_evolution.png`` only when it exists.
        for name, _ in _grid_runs():
            results = os.path.join(root, name, "results")
            os.makedirs(results)
            # Every per-experiment image link is guarded on file existence, so
            # the fixture creates the files the golden summary links.
            images = ["greedy_best_run.png", "reward_trajectory.png", "task_metrics.png"]
            if weight_evolution:
                images.append("greedy_weight_evolution.png")
            for fname in images:
                open(os.path.join(results, fname), "wb").close()
        tmp = os.path.join(root, "summary")
        os.makedirs(tmp)
        if save is None:
            save_grid_summary(_grid_runs(), [], tmp, "gs", analytics=analytics)
        else:
            save(_grid_runs(), [], tmp, "gs")
        with open(os.path.join(tmp, "summary.md"), encoding="utf-8") as f:
            return f.read()


class TestGridSummaryGate(unittest.TestCase):
    def test_default_and_none_match_golden(self):
        self.assertEqual(_grid_md(None), _GOLDEN_RACING_SUMMARY)
        self.assertEqual(_grid_md(RACING_ANALYTICS), _GOLDEN_RACING_SUMMARY)

    def test_weight_evolution_link_only_when_file_exists(self):
        md = _grid_md(None, weight_evolution=False)
        self.assertNotIn("greedy_weight_evolution.png", md)
        self.assertIn("reward_trajectory.png", md)
        self.assertIn("greedy_weight_evolution.png", _grid_md(None))

    def test_links_guarded_for_every_per_experiment_image(self):
        import re

        from framework.analytics import save_grid_summary

        with tempfile.TemporaryDirectory() as root:
            for name, _ in _grid_runs():
                results = os.path.join(root, name, "results")
                os.makedirs(results)
                open(os.path.join(results, "reward_trajectory.png"), "wb").close()
            tmp = os.path.join(root, "summary")
            os.makedirs(tmp)
            save_grid_summary(_grid_runs(), [], tmp, "gs")
            md = open(os.path.join(tmp, "summary.md"), encoding="utf-8").read()
            for link in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md):
                self.assertTrue(os.path.exists(os.path.join(tmp, link)), link)
        self.assertNotIn("task_metrics.png)", md.replace("comparison_task_metrics.png", ""))
        self.assertNotIn("greedy_best_run.png", md)

    def test_links_follow_grid_search_directory_layout(self):
        """grid_search.py writes ``<root>/<base>/<suffix>/`` and ``<root>/<base>__summary/``."""
        from framework.analytics import save_grid_summary

        runs = _grid_runs()
        with tempfile.TemporaryDirectory() as root:
            for i, (name, data) in enumerate(runs):
                exp_dir = os.path.join(root, "gs", f"suffix{i}")
                os.makedirs(os.path.join(exp_dir, "results"))
                open(os.path.join(exp_dir, "results", "reward_trajectory.png"), "wb").close()
                data.weights_file = os.path.join(exp_dir, "policy_weights.yaml")
                data.reward_config_file = os.path.join(exp_dir, "reward_config.yaml")
            tmp = os.path.join(root, "gs__summary")
            os.makedirs(tmp)
            save_grid_summary(runs, [], tmp, "gs")
            md = open(os.path.join(tmp, "summary.md"), encoding="utf-8").read()
        self.assertIn("![Reward trajectory](../gs/suffix0/results/reward_trajectory.png)", md)
        self.assertIn("![Reward trajectory](../gs/suffix1/results/reward_trajectory.png)", md)

    def _assert_no_racing(self, md):
        for needle in (
            "Finish Rate",
            "Best Finish Time",
            "Finish rate",
            "Best finish time",
            "Accel %",
            "/results/task_metrics.png",
            "/results/greedy_best_run.png",
        ):
            self.assertNotIn(needle, md)

    def test_sc2_flags_drop_racing_columns(self):
        from games.sc2.analytics import SC2_ANALYTICS

        md = _grid_md(SC2_ANALYTICS)
        self._assert_no_racing(md)
        self.assertIn("Best Reward", md)

    def test_minerl_wrapper_has_no_racing_columns(self):
        from games.minerl.analytics import save_grid_summary

        self._assert_no_racing(_grid_md(save=save_grid_summary))

    def test_atari_wrapper_has_no_racing_columns(self):
        from games.atari.analytics import save_grid_summary

        self._assert_no_racing(_grid_md(save=save_grid_summary))

    def test_flags_gate_independently(self):
        md = _grid_md(GameAnalytics(supports_throttle=False))
        self.assertNotIn("Accel %", md)
        self.assertIn("Finish Rate", md)
        md = _grid_md(GameAnalytics(supports_finish_time=False))
        self.assertIn("Accel %", md)
        self.assertNotIn("Finish Rate", md)


if __name__ == "__main__":
    unittest.main()
