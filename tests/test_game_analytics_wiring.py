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


_GAMES = {
    # module, finish/accel columns expected in grid summary
    "beamng": (True, True),
    "iracing": (True, True),
    "assetto_corsa": (True, True),
    "atari": (False, False),
    "rocket_league": (False, False),
}


def _sample_runs():
    sims = [
        _sim(1, 5.0, finish_time_s=50.0, termination_reason="finish"),
        _sim(2, 6.0, finish_time_s=48.0, termination_reason="goal_scored"),
        _sim(3, 4.0, termination_reason="crash"),
    ]
    return [("a", _data(sims)), ("b", _data(sims[:2]))]


class TestReportsPerGame(unittest.TestCase):
    """results.md and summary.md: no dead links, columns follow the flags."""

    def _check(self, game: str):
        import importlib

        mod = importlib.import_module(f"games.{game}.analytics")
        show_finish, show_accel = _GAMES[game]
        runs = _sample_runs()
        with tempfile.TemporaryDirectory() as root:
            # Lay experiments out the way grid_search.py does:
            # <root>/<base>/<suffix>/ with a recorded weights_file.
            for name, data in runs:
                exp_dir = Path(root, "gs", name)
                mod.save_experiment_results(data, str(exp_dir / "results"))
                self.assertEqual(_dead_links(str(exp_dir / "results")), [], game)
                data.weights_file = str(exp_dir / "policy_weights.yaml")
                data.reward_config_file = str(exp_dir / "reward_config.yaml")
            summary = Path(root, "gs__summary")
            mod.save_grid_summary(runs, [], str(summary), "gs")
            text = (summary / "summary.md").read_text(encoding="utf-8")
            for link in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text):
                self.assertTrue((summary / link).exists(), f"{game}: dead summary link {link}")
        self.assertEqual("Best Finish Time" in text, show_finish, game)
        self.assertEqual("Accel %" in text, show_accel, game)

    def test_beamng(self):
        self._check("beamng")

    def test_iracing(self):
        self._check("iracing")

    def test_assetto_corsa(self):
        self._check("assetto_corsa")

    def test_atari(self):
        self._check("atari")

    def test_rocket_league(self):
        self._check("rocket_league")


class TestIracing(unittest.TestCase):
    def test_headline_ranks_by_pace_not_improvement(self):
        from games.iracing.analytics import _best_lap_pace, _fmt_best_lap, _lap_time_improvement

        fast = _data([_sim(1, finish_time_s=90.0), _sim(2, finish_time_s=89.0)])  # improvement 1 s
        slow = _data([_sim(1, finish_time_s=130.0), _sim(2, finish_time_s=100.0)])  # improvement 30 s
        self.assertGreater(_lap_time_improvement(slow), _lap_time_improvement(fast))
        self.assertGreater(_best_lap_pace(fast), _best_lap_pace(slow))
        self.assertEqual(_fmt_best_lap(_best_lap_pace(fast)), "89.000 s")

    def test_no_lap_ranks_last_and_shows_dash(self):
        from games.iracing.analytics import _best_lap_pace, _fmt_best_lap, _lap_time_improvement

        none = _data([_sim(1), _sim(2)])
        one_lap = _data([_sim(1, finish_time_s=200.0)])
        self.assertEqual(_best_lap_pace(none), 0.0)
        self.assertEqual(_fmt_best_lap(0.0), "—")
        self.assertEqual(_lap_time_improvement(none), 0.0)
        self.assertGreater(_best_lap_pace(one_lap), _best_lap_pace(none))

    def test_grid_summary_ranks_faster_run_first(self):
        from games.iracing.analytics import save_grid_summary

        fast = _data([_sim(1, finish_time_s=90.0), _sim(2, finish_time_s=89.0)])
        slow = _data([_sim(1, finish_time_s=130.0), _sim(2, finish_time_s=100.0)])
        none = _data([_sim(1)])
        with tempfile.TemporaryDirectory() as tmp:
            save_grid_summary([("slow", slow), ("none", none), ("fast", fast)], [], tmp, "gs")
            text = Path(tmp, "summary.md").read_text(encoding="utf-8")
        rows = [
            ln
            for ln in text.splitlines()
            if ln.startswith("| ") and ln.split("|")[2].strip() in {"fast", "slow", "none"}
        ]
        order = [ln.split("|")[2].strip() for ln in rows[:3]]
        self.assertEqual(order, ["fast", "slow", "none"])
        self.assertIn("89.000 s", text)
        self.assertIn("| — |", text)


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

    def test_unrecorded_results_are_not_draws(self):
        from games.rocket_league.analytics import (
            _fmt_win_rate,
            _rl_summary_md,
            _win_rate,
            save_experiment_results,
        )

        unrecorded = _data([_sim(i + 1, 1.0, termination_reason=None) for i in range(3)])
        self.assertLess(_win_rate(unrecorded), 0.0)
        self.assertEqual(_fmt_win_rate(_win_rate(unrecorded)), "—")
        md = _rl_summary_md(unrecorded)
        self.assertIn("Result not recorded | 3 of 3", md)
        self.assertNotIn("Draws", md)
        with tempfile.TemporaryDirectory() as tmp:
            save_experiment_results(unrecorded, tmp)
            text = Path(tmp, "results.md").read_text(encoding="utf-8")
            self.assertNotIn("0.0%", text)
            self.assertFalse(Path(tmp, "rl_match_results.png").exists())
            self.assertEqual(_dead_links(tmp), [])

    def test_mixed_recorded_and_unrecorded(self):
        from games.rocket_league.analytics import _rl_summary_md, _win_rate

        sims = self._sims() + [_sim(9, 1.0, termination_reason=None)]
        data = _data(sims)
        self.assertAlmostEqual(_win_rate(data), 0.5)  # denominator = recorded only
        md = _rl_summary_md(data)
        self.assertIn("Draws (no goal) | 1", md)
        self.assertIn("Result not recorded | 1 of 5", md)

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
            _sim(1, 1.0, game_extras={"native_return": 120.0}),
            _sim(2, 3.0, game_extras={"native_return": 80.0}),
        ]
        self.assertEqual(_atari_task_metric(_data(sims)), 120.0)

    def test_headline_survives_slim_for_summary(self):
        from games.atari.analytics import _atari_task_metric

        sims = [
            _sim(1, 1.0, game_extras={"native_return": 120.0, "obs_averages": {"x": 1.0}}),
            _sim(2, 3.0, game_extras={"native_return": 80.0}),
        ]
        slim = _data(sims).slim_for_summary()
        self.assertEqual(_atari_task_metric(slim), 120.0)

    def test_extras_plumbing_from_info(self):
        from framework.training import _game_extras_from_info

        self.assertEqual(_game_extras_from_info({"episode_native_return": 5.0}, False), {"native_return": 5.0})

    def test_sb3_recorder_carries_extras_and_termination_reason(self):
        try:
            import stable_baselines3  # noqa: F401
        except ImportError:
            self.skipTest("stable_baselines3 not installed")
        from unittest.mock import MagicMock

        from framework.sb3_support import _make_sim_recorder

        with tempfile.TemporaryDirectory() as tmp:
            sims: list = []
            rec = _make_sim_recorder(
                sims, weights_file=str(Path(tmp, "w.yaml")), patience=0, checkpoint_freq=0, off_policy=False
            )
            rec.model = MagicMock()
            rec.model.save.side_effect = lambda path: Path(path).write_bytes(b"")
            rec.locals = {
                "infos": [
                    {
                        "episode": {"r": 2.0, "l": 5},
                        "episode_native_return": 42.0,
                        "termination_reason": "finish",
                    }
                ]
            }
            rec._on_step()
        self.assertEqual(len(sims), 1)
        self.assertEqual(sims[0].extra("native_return"), 42.0)
        self.assertEqual(sims[0].termination_reason, "finish")

    def test_falls_back_to_reward_for_old_data(self):
        from games.atari.analytics import _atari_task_metric

        self.assertEqual(_atari_task_metric(_data([_sim(1, 4.0), _sim(2, 2.0)])), 4.0)


if __name__ == "__main__":
    unittest.main()
