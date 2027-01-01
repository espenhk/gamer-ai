"""Tests for CarRacing-specific analytics output (issue #482 follow-up).

Covers the "Reward Moving Average" section/plot added so a SAC/PPO run's
average reward can be checked against CarRacing-v2's published "solved"
benchmark (average reward >= 900 over 100 consecutive episodes) without
manually computing a rolling mean.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from framework.analytics import ExperimentData, GreedySimResult, RunTrace
from games.car_racing.analytics import (
    CAR_RACING_ANALYTICS,
    SOLVED_REWARD_THRESHOLD,
    SOLVED_WINDOW_EPISODES,
    _termination_rates_md,
    plot_action_histograms,
    plot_speed_trace,
    plot_standard_scores,
    plt,
    save_experiment_results,
)


def _make_trace(reward: float, n_steps: int = 20, with_speed: bool = False) -> RunTrace:
    return RunTrace(
        pos_x=[],
        pos_z=[],
        throttle_state=[(0.8, 0.0, 0.3)] * n_steps,
        total_reward=reward,
        speed_trace=[float(i) for i in range(n_steps)] if with_speed else [],
    )


def _make_data(rewards: list[float], with_trace: bool = False, with_speed: bool = False) -> ExperimentData:
    greedy_sims = [
        GreedySimResult(
            sim=i + 1,
            reward=r,
            improved=(i == 0 or r > max(rewards[:i], default=float("-inf"))),
            throttle_counts=[5, 10, 30],
            total_steps=200,
            trace=_make_trace(r, with_speed=with_speed) if with_trace else None,
            termination_reason="finish" if i % 2 == 0 else "crash",
        )
        for i, r in enumerate(rewards)
    ]
    return ExperimentData(
        experiment_name="car-racing-smoke",
        probe_results=[],
        cold_start_restarts=[],
        greedy_sims=greedy_sims,
        probe_floor=None,
        weights_file="policy_weights.yaml",
        reward_config_file="reward_config.yaml",
        training_params={},
        timings={
            "start": "s",
            "end": "e",
            "total_s": 1.0,
            "probe_s": None,
            "cold_start_s": None,
            "greedy_s": 1.0,
        },
    )


class TestSolvedBenchmarkConstants(unittest.TestCase):
    def test_matches_published_benchmark(self):
        self.assertEqual(SOLVED_REWARD_THRESHOLD, 900.0)
        self.assertEqual(SOLVED_WINDOW_EPISODES, 100)


class TestCarRacingSaveExperimentResults(unittest.TestCase):
    def test_report_includes_reward_moving_average_section(self):
        data = _make_data([100.0, 200.0, 300.0])
        with tempfile.TemporaryDirectory() as tmp:
            save_experiment_results(data, tmp)
            report = Path(tmp, "results.md").read_text(encoding="utf-8")
            self.assertIn("## Reward Moving Average", report)
            self.assertIn("reward_moving_average.png", report)
            self.assertTrue(Path(tmp, "reward_moving_average.png").exists())

    def test_reports_solved_when_threshold_met(self):
        data = _make_data([950.0] * 5)
        for s in data.greedy_sims:
            s.game_extras = {"standard_score": 940.0, "lap_completed": True}
            s.finish_time_s = 14.0
        with tempfile.TemporaryDirectory() as tmp:
            save_experiment_results(data, tmp)
            report = Path(tmp, "results.md").read_text(encoding="utf-8")
            self.assertIn("**solved**", report)
            self.assertIn("| Share at 900 or more | 100.0% |", report)
            self.assertIn("| Laps completed | 100.0% (5/5) |", report)
            self.assertTrue(Path(tmp, "standard_score.png").exists())

    def test_shaped_reward_is_never_compared_with_900(self):
        data = _make_data([950.0] * 5)
        with tempfile.TemporaryDirectory() as tmp:
            save_experiment_results(data, tmp)
            report = Path(tmp, "results.md").read_text(encoding="utf-8")
        self.assertIn("Not recorded for this run", report)
        self.assertNotIn("**solved**", report)
        self.assertNotIn("Solved threshold", report)

    def test_no_moving_average_section_without_greedy_sims(self):
        data = _make_data([])
        with tempfile.TemporaryDirectory() as tmp:
            save_experiment_results(data, tmp)
            report = Path(tmp, "results.md").read_text(encoding="utf-8")
            self.assertNotIn("Reward Moving Average", report)

    def test_report_includes_action_and_termination_plots(self):
        data = _make_data([100.0, 200.0, 300.0], with_trace=True, with_speed=True)
        with tempfile.TemporaryDirectory() as tmp:
            save_experiment_results(data, tmp)
            report = Path(tmp, "results.md").read_text(encoding="utf-8")
            self.assertIn("greedy_action_dist.png", report)
            self.assertIn("greedy_best_run.png", report)
            self.assertIn("termination_reasons.png", report)
            self.assertIn("action_histograms.png", report)
            self.assertIn("speed_trace.png", report)
            for fname in (
                "greedy_action_dist.png",
                "greedy_best_run.png",
                "termination_reasons.png",
                "action_histograms.png",
                "speed_trace.png",
            ):
                self.assertTrue(Path(tmp, fname).exists(), fname)

    def test_report_omits_speed_and_histogram_plots_without_trace_data(self):
        data = _make_data([100.0, 200.0], with_trace=False)
        with tempfile.TemporaryDirectory() as tmp:
            save_experiment_results(data, tmp)
            report = Path(tmp, "results.md").read_text(encoding="utf-8")
            self.assertNotIn("action_histograms.png", report)
            self.assertNotIn("speed_trace.png", report)
            self.assertNotIn("greedy_best_run.png", report)
            self.assertFalse(Path(tmp, "action_histograms.png").exists())
            self.assertFalse(Path(tmp, "speed_trace.png").exists())
            self.assertFalse(Path(tmp, "greedy_best_run.png").exists())


class TestPlotStandardScores(unittest.TestCase):
    def _draw(self, estimated: list[bool]):
        """Return {legend label: (marker vertices, plotted (sim, score) points)} of the scatter series."""
        data = _make_data([0.0] * len(estimated))
        for s, flag in zip(data.greedy_sims, estimated):
            s.game_extras = {"standard_score": 100.0 * s.sim, "standard_score_estimated": flag}
        figs = []
        with mock.patch("games.car_racing.analytics._save", lambda fig, path: figs.append(fig)):
            plot_standard_scores(data, "unused")
        ax = figs[0].axes[0]
        legend = [t.get_text() for t in ax.get_legend().get_texts()]
        series = {
            c.get_label(): (len(c.get_paths()[0].vertices), [tuple(p) for p in c.get_offsets().tolist()])
            for c in ax.collections
        }
        plt.close(figs[0])
        self.assertTrue(set(series) <= set(legend))
        return series

    def test_estimated_scores_have_their_own_marker_and_legend_entry(self):
        series = self._draw([False, True, False, True])
        exact_marker, exact = series["standard score"]
        estimated_marker, estimated = series["estimated (cut off off-track)"]
        self.assertEqual(exact, [(1.0, 100.0), (3.0, 300.0)])
        self.assertEqual(estimated, [(2.0, 200.0), (4.0, 400.0)])
        self.assertNotEqual(exact_marker, estimated_marker)

    def test_only_the_series_present_are_listed(self):
        self.assertEqual(list(self._draw([False, False])), ["standard score"])
        self.assertEqual(list(self._draw([True, True])), ["estimated (cut off off-track)"])


class TestPlotActionHistograms(unittest.TestCase):
    def test_creates_file_with_trace(self):
        data = _make_data([10.0, 20.0], with_trace=True)
        with tempfile.TemporaryDirectory() as tmp:
            plot_action_histograms(data, tmp)
            self.assertTrue(Path(tmp, "action_histograms.png").exists())

    def test_no_crash_without_trace(self):
        data = _make_data([10.0, 20.0], with_trace=False)
        with tempfile.TemporaryDirectory() as tmp:
            plot_action_histograms(data, tmp)
            self.assertFalse(Path(tmp, "action_histograms.png").exists())

    def test_no_crash_with_no_sims(self):
        data = _make_data([])
        with tempfile.TemporaryDirectory() as tmp:
            plot_action_histograms(data, tmp)
            self.assertFalse(Path(tmp, "action_histograms.png").exists())


class TestPlotSpeedTrace(unittest.TestCase):
    def test_creates_file_with_speed_data(self):
        data = _make_data([10.0, 20.0], with_trace=True, with_speed=True)
        with tempfile.TemporaryDirectory() as tmp:
            plot_speed_trace(data, tmp)
            self.assertTrue(Path(tmp, "speed_trace.png").exists())

    def test_no_crash_without_speed_data(self):
        data = _make_data([10.0, 20.0], with_trace=True, with_speed=False)
        with tempfile.TemporaryDirectory() as tmp:
            plot_speed_trace(data, tmp)
            self.assertFalse(Path(tmp, "speed_trace.png").exists())


class TestCarRacingAnalyticsDeclaration(unittest.TestCase):
    def test_flags(self):
        self.assertTrue(CAR_RACING_ANALYTICS.supports_throttle)
        self.assertFalse(CAR_RACING_ANALYTICS.supports_path)
        self.assertFalse(CAR_RACING_ANALYTICS.supports_finish_time)

    def test_headline_is_best_episode_return(self):
        data = _make_data([10.0, 250.0, 40.0])
        self.assertEqual(CAR_RACING_ANALYTICS.headline_fn(data), 250.0)

    def test_termination_rates(self):
        md = _termination_rates_md(_make_data([1.0, 2.0, 3.0, 4.0]))
        self.assertIn("Crash (off track / left playfield) | 50.0% (2/4 sims)", md)
        self.assertIn("Lap finished | 50.0% (2/4 sims)", md)
        self.assertEqual(_termination_rates_md(_make_data([])), "")

    def test_report_has_headline_and_rates_not_racing_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_experiment_results(_make_data([100.0, 200.0]), tmp)
            report = Path(tmp, "results.md").read_text(encoding="utf-8")
        self.assertIn("Best episode return", report)
        self.assertIn("Crash (off track / left playfield)", report)
        self.assertNotIn("Finish Time", report)
        self.assertNotIn("Best track progress", report)

    def test_grid_summary_wrapper_drops_finish_columns(self):
        from games.car_racing.analytics import save_grid_summary

        runs = [("a", _make_data([1.0, 2.0])), ("b", _make_data([3.0, 4.0]))]
        with tempfile.TemporaryDirectory() as tmp:
            save_grid_summary(runs, ["x"], tmp, "gs")
            text = "".join(p.read_text(encoding="utf-8") for p in Path(tmp).glob("*.md"))
        self.assertTrue(text)
        self.assertNotIn("Best Finish Time", text)

    def test_off_track_stats_from_extras(self):
        data = _make_data([1.0, 2.0])
        data.greedy_sims[0].game_extras = {"off_track_step_fraction": 0.5, "ever_off_track": True}
        data.greedy_sims[1].game_extras = {"off_track_step_fraction": 0.0, "ever_off_track": False}
        md = _termination_rates_md(data)
        self.assertIn("Episodes that went off track | 50.0% (1/2 sims)", md)
        self.assertIn("Mean off-track step fraction | 25.0%", md)
        self.assertIn("crash_threshold_m = 25.0", md)

    def test_no_off_track_table_without_extras(self):
        self.assertNotIn("went off track", _termination_rates_md(_make_data([1.0])))


class TestEnvOffTrackCounters(unittest.TestCase):
    """Real CarRacingEnv (needs gymnasium[box2d]); skipped when unavailable."""

    @staticmethod
    def _make_env(threshold, max_steps=50):
        try:
            from games.car_racing.env import CarRacingEnv
            from games.car_racing.reward import CarRacingRewardConfig

            return CarRacingEnv(CarRacingRewardConfig(crash_threshold_m=threshold), max_episode_steps=max_steps)
        except Exception as exc:  # box2d / gymnasium missing
            raise unittest.SkipTest(f"CarRacing env unavailable: {exc}")

    def _run(self, env, n):
        import numpy as np

        info = {}
        for _ in range(n):
            _, _, _, _, info = env.step(np.array([0.0, 0.0, 0.0], dtype=np.float32))
        return info

    def test_offset_above_threshold_counts_and_reset_clears(self):
        env = self._make_env(1e-9)  # any real distance exceeds this
        try:
            env.reset(seed=0)
            info = self._run(env, 5)
            self.assertAlmostEqual(info["episode_off_track_step_fraction"], 1.0)
            self.assertTrue(info["episode_ever_off_track"])
            env.reset(seed=0)
            info = self._run(env, 2)
            self.assertAlmostEqual(info["episode_off_track_step_fraction"], 1.0)  # not 7/2
            self.assertEqual(env._off_track_steps, 2)
        finally:
            env.close()

    def test_driving_off_road_is_detected(self):
        """Full gas, no steering leaves the road; guards against a dead signal."""
        import numpy as np

        results = {}
        for thr in (25.0, 1e9):
            env = self._make_env(thr, 400)
            try:
                env.reset(seed=1)
                info = {}
                for _ in range(150):
                    _, _, term, trunc, info = env.step(np.array([0.0, 1.0, 0.0], dtype=np.float32))
                    if term or trunc:
                        break
                results[thr] = info["episode_off_track_step_fraction"]
            finally:
                env.close()
        self.assertGreater(results[25.0], 0.0)
        self.assertEqual(results[1e9], 0.0)

    def test_offset_below_threshold_not_counted(self):
        env = self._make_env(1e9)
        try:
            env.reset(seed=0)
            info = self._run(env, 5)
            self.assertEqual(info["episode_off_track_step_fraction"], 0.0)
            self.assertFalse(info["episode_ever_off_track"])
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
