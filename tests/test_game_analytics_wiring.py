"""Tests for the per-game ``GameAnalytics`` wiring of beamng / iracing /
assetto_corsa / atari / rocket_league (issue #449).

All data is synthetic ``ExperimentData``; no game binary is needed.
"""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

from framework.analytics import ExperimentData, GreedySimResult


def _data(sims: list[GreedySimResult]) -> ExperimentData:
    return ExperimentData(
        experiment_name="wiring-test",
        probe_results=[],
        cold_start_restarts=[],
        greedy_sims=sims,
        probe_floor=None,
        weights_file="policy_weights.yaml",
        reward_config_file="reward_config.yaml",
        training_params={},
        timings={"start": "s", "end": "e", "total_s": 1.0, "probe_s": None, "cold_start_s": None, "greedy_s": 1.0},
    )


def _sim(i: int, reward: float = 1.0, **kw) -> GreedySimResult:
    kw.setdefault("throttle_counts", [1, 1, 1])
    return GreedySimResult(sim=i, reward=reward, improved=True, total_steps=100, **kw)


def _dead_links(results_dir: str) -> list[str]:
    text = Path(results_dir, "results.md").read_text(encoding="utf-8")
    return [f for f in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text) if not Path(results_dir, f).exists()]


class TestFlags(unittest.TestCase):
    def test_declarations(self):
        from games.assetto_corsa.analytics import ASSETTO_CORSA_ANALYTICS as ac
        from games.atari.analytics import ATARI_ANALYTICS as atari
        from games.beamng.analytics import BEAMNG_ANALYTICS as bng
        from games.iracing.analytics import IRACING_ANALYTICS as ir
        from games.rocket_league.analytics import ROCKET_LEAGUE_ANALYTICS as rl

        self.assertEqual((ac.supports_throttle, ac.supports_path, ac.supports_finish_time), (True, True, True))
        self.assertEqual((bng.supports_throttle, bng.supports_path, bng.supports_finish_time), (True, False, True))
        self.assertEqual((ir.supports_throttle, ir.supports_path, ir.supports_finish_time), (True, False, True))
        self.assertEqual((rl.supports_throttle, rl.supports_path, rl.supports_finish_time), (False, False, False))
        self.assertEqual((atari.supports_throttle, atari.supports_path, atari.supports_finish_time), (False,) * 3)

    def test_grid_wrappers_exist(self):
        import importlib

        for game in ("beamng", "iracing", "assetto_corsa", "atari", "rocket_league"):
            mod = importlib.import_module(f"games.{game}.analytics")
            self.assertTrue(callable(getattr(mod, "save_grid_summary", None)), game)


class TestIracing(unittest.TestCase):
    def test_lap_time_improvement_headline(self):
        from games.iracing.analytics import _lap_time_improvement

        sims = [_sim(1, finish_time_s=100.0), _sim(2), _sim(3, finish_time_s=92.5)]
        self.assertAlmostEqual(_lap_time_improvement(_data(sims)), 7.5)
        self.assertEqual(_lap_time_improvement(_data([_sim(1)])), 0.0)

    def test_report_and_grid(self):
        from games.iracing.analytics import save_experiment_results, save_grid_summary

        data = _data([_sim(1, finish_time_s=100.0), _sim(2, finish_time_s=95.0)])
        with tempfile.TemporaryDirectory() as tmp:
            save_experiment_results(data, tmp)
            text = Path(tmp, "results.md").read_text(encoding="utf-8")
            self.assertIn("Lap-time improvement (s)", text)
            self.assertEqual(_dead_links(tmp), [])
        with tempfile.TemporaryDirectory() as tmp:
            save_grid_summary([("a", data), ("b", data)], ["x"], tmp, "gs")
            text = "".join(p.read_text(encoding="utf-8") for p in Path(tmp).glob("*.md"))
            self.assertIn("Lap-time improvement (s)", text)


class TestRacingGames(unittest.TestCase):
    def _run(self, mod):
        sims = [_sim(1, 5.0, finish_time_s=50.0, termination_reason="finish"), _sim(2, 6.0, termination_reason="crash")]
        data = _data(sims)
        with tempfile.TemporaryDirectory() as tmp:
            mod.save_experiment_results(data, tmp)
            self.assertEqual(_dead_links(tmp), [])
            text = Path(tmp, "results.md").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            mod.save_grid_summary([("a", data), ("b", data)], ["x"], tmp, "gs")
            self.assertTrue(list(Path(tmp).glob("*.md")))
        return text

    def test_beamng(self):
        from games.beamng import analytics

        self.assertIn("Task Metrics", self._run(analytics))

    def test_assetto_corsa(self):
        from games.assetto_corsa import analytics

        self.assertIn("Task Metrics", self._run(analytics))


class TestRocketLeague(unittest.TestCase):
    def _sims(self, with_hist: bool = True):
        grid = [[0] * 8 for _ in range(10)]
        grid[3][4] = 7
        reasons = ["goal_scored", "goal_conceded", "timeout", "goal_scored"]
        return [
            _sim(i + 1, 1.0, termination_reason=r, game_extras={"xy_hist": grid} if with_hist else None)
            for i, r in enumerate(reasons)
        ]

    def test_win_rate_headline(self):
        from games.rocket_league.analytics import _win_rate

        self.assertAlmostEqual(_win_rate(_data(self._sims())), 0.5)
        self.assertEqual(_win_rate(_data([])), 0.0)

    def test_heatmap(self):
        from games.rocket_league.analytics import plot_position_heatmap

        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(plot_position_heatmap(_data(self._sims()), tmp))
            self.assertTrue(Path(tmp, "rl_position_heatmap.png").exists())
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(plot_position_heatmap(_data(self._sims(False)), tmp))

    def test_report_goals_table_and_links(self):
        from games.rocket_league.analytics import save_experiment_results

        with tempfile.TemporaryDirectory() as tmp:
            save_experiment_results(_data(self._sims()), tmp)
            text = Path(tmp, "results.md").read_text(encoding="utf-8")
            self.assertIn("Goals scored | 2", text)
            self.assertIn("Goals conceded | 1", text)
            self.assertIn("Win rate", text)
            self.assertNotIn("Finish Time", text)
            self.assertEqual(_dead_links(tmp), [])

    def test_grid_summary(self):
        from games.rocket_league.analytics import save_grid_summary

        data = _data(self._sims())
        with tempfile.TemporaryDirectory() as tmp:
            save_grid_summary([("a", data), ("b", data)], ["x"], tmp, "gs")
            text = "".join(p.read_text(encoding="utf-8") for p in Path(tmp).glob("*.md"))
            self.assertIn("Win rate", text)
            self.assertNotIn("Best Finish Time", text)


class TestAtariNativeReturn(unittest.TestCase):
    def test_native_return_preferred_over_shaped_reward(self):
        from games.atari.analytics import _atari_task_metric

        sims = [
            _sim(1, 1.0, game_extras={"obs_averages": {"native_return": 120.0}}),
            _sim(2, 3.0, game_extras={"obs_averages": {"native_return": 80.0}}),
        ]
        self.assertEqual(_atari_task_metric(_data(sims)), 120.0)

    def test_falls_back_to_reward_for_old_data(self):
        from games.atari.analytics import _atari_task_metric

        self.assertEqual(_atari_task_metric(_data([_sim(1, 4.0), _sim(2, 2.0)])), 4.0)


if __name__ == "__main__":
    unittest.main()
