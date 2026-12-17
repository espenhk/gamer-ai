"""Tests for the per-game ``GameAnalytics`` declaration (issue #443)."""

from __future__ import annotations

import importlib.util
import pathlib
import tempfile
import unittest

from framework.analytics import (
    RACING_ANALYTICS,
    ExperimentData,
    GameAnalytics,
    GreedyColumn,
    GreedySimResult,
    _greedy_table_md,
    _task_metrics_table_md,
)

_HERE = pathlib.Path(__file__).parent


def _sim(i, reward=1.0, reason=None, progress=0.0, finish=None, lat=None):
    return GreedySimResult(
        sim=i,
        reward=reward,
        improved=i == 1,
        throttle_counts=[0, 0, 0],
        total_steps=10 * i,
        final_track_progress=progress,
        finish_time_s=finish,
        mean_abs_lateral_offset=lat,
        termination_reason=reason,
    )


def _data(sims, tmp="."):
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


def _legacy_table(data):
    """The pre-#443 racing table, copied verbatim as a golden reference."""
    best_r = max((s.reward for s in data.greedy_sims), default=float("-inf"))
    lines = [
        "## Greedy Phase\n\n",
        f"Best reward: **{best_r:+.1f}**\n\n",
        "| Sim  | Reward   | Progress | Finish Time | Mean abs lat | Reason       | Result       |\n",
        "|------|----------|----------|-------------|--------------|--------------|-------------|\n",
    ]
    for s in data.greedy_sims:
        tag = "**NEW BEST**" if s.improved else ""
        reason = s.termination_reason or ""
        prog = f"{s.final_track_progress:.3f}"
        ft = f"{s.finish_time_s:.1f}s" if s.finish_time_s is not None else "—"
        lat = f"{s.mean_abs_lateral_offset:.2f}m" if s.mean_abs_lateral_offset is not None else "—"
        lines.append(f"| {s.sim:4d} | {s.reward:+8.1f} | {prog:8s} | {ft:11s} | {lat:7s} | {reason:12s} | {tag} |\n")
    return "".join(lines)


class TestRacingDefaultUnchanged(unittest.TestCase):
    def test_default_matches_legacy_output(self):
        d = _data([_sim(1, 5.0, "finished", 1.0, 41.2, 0.5), _sim(2, -3.0, "crashed", 0.2)])
        self.assertEqual(_greedy_table_md(d), _legacy_table(d))
        self.assertEqual(_greedy_table_md(d, RACING_ANALYTICS), _legacy_table(d))

    def test_empty_sims_matches_legacy(self):
        d = _data([])
        self.assertEqual(_greedy_table_md(d), _legacy_table(d))

    def test_racing_task_metrics_table_unchanged_without_headline(self):
        d = _data([_sim(1, 1.0, None, 0.5, 30.0, 1.0)])
        self.assertIn("Best track progress", _task_metrics_table_md(d))
        self.assertEqual(_task_metrics_table_md(d), _task_metrics_table_md(d, RACING_ANALYTICS))


class TestCustomDeclaration(unittest.TestCase):
    def test_non_racing_columns_drop_racing_fields(self):
        md = _greedy_table_md(_data([_sim(1)]), GameAnalytics(greedy_columns=("steps",)))
        self.assertNotIn("Progress", md)
        self.assertNotIn("Mean abs lat", md)
        self.assertNotIn("Finish Time", md)
        self.assertIn("Steps", md)

    def test_custom_column_object(self):
        spec = GameAnalytics(greedy_columns=(GreedyColumn("Score", lambda s: f"{s.reward:.0f}", 5),))
        md = _greedy_table_md(_data([_sim(1, 7.0)]), spec)
        self.assertIn("| Score |", md)
        self.assertIn("| 7     |", md)

    def test_rows_have_same_column_count_as_header(self):
        md = _greedy_table_md(_data([_sim(1, reason="win")]), GameAnalytics(greedy_columns=("steps",)))
        rows = [ln for ln in md.splitlines() if ln.startswith("|")]
        self.assertEqual(len({ln.count("|") for ln in rows}), 1)

    def test_headline_task_metrics_table(self):
        spec = GameAnalytics(headline_fn=lambda d: 0.25, headline_label="Win rate", headline_fmt="{:.1%}".format)
        md = _task_metrics_table_md(_data([_sim(1)]), spec)
        self.assertIn("| Win rate | 25.0% |", md)
        self.assertNotIn("track progress", md)

    def test_headline_default_format(self):
        spec = GameAnalytics(headline_fn=lambda d: 1.5, headline_label="X")
        self.assertIn("| X | 1.5000 |", _task_metrics_table_md(_data([_sim(1)]), spec))


class TestGridSummaryUsesDeclaration(unittest.TestCase):
    def test_headline_drives_grid_label_and_format(self):
        from framework.analytics import save_grid_summary

        spec = GameAnalytics(headline_fn=lambda d: 0.5, headline_label="Win rate", headline_fmt="{:.1%}".format)
        with tempfile.TemporaryDirectory() as tmp:
            save_grid_summary([("a", _data([_sim(1)]))], [], tmp, "gs", analytics=spec)
            text = (pathlib.Path(tmp) / "summary.md").read_text(encoding="utf-8")
        self.assertIn("Win rate", text)
        self.assertIn("50.0%", text)


class TestGridSummaryPrecedence(unittest.TestCase):
    def test_explicit_fn_borrows_nothing_from_declaration(self):
        from framework.analytics import save_grid_summary

        spec = GameAnalytics(headline_fn=lambda d: 0.5, headline_label="Win rate", headline_fmt="{:.1%}".format)
        with tempfile.TemporaryDirectory() as tmp:
            save_grid_summary([("a", _data([_sim(1)]))], [], tmp, "gs", task_metric_fn=lambda d: 0.25, analytics=spec)
            text = (pathlib.Path(tmp) / "summary.md").read_text(encoding="utf-8")
        self.assertNotIn("Win rate", text)
        self.assertNotIn("25.0%", text)
        self.assertIn("0.2500", text)


class TestAtariHeadline(unittest.TestCase):
    def test_single_run_report_has_episode_return_headline(self):
        from games.atari.analytics import save_experiment_results

        with tempfile.TemporaryDirectory() as tmp:
            save_experiment_results(_data([_sim(1, 3.0), _sim(2, 5.0)]), tmp)
            text = (pathlib.Path(tmp) / "results.md").read_text(encoding="utf-8")
        self.assertIn("| Best episode return | +5.0 |", text)

    def test_grid_summary_ranks_by_episode_return(self):
        from games.atari.analytics import save_grid_summary

        runs = [("lo", _data([_sim(1, 1.0)])), ("hi", _data([_sim(1, 9.0)]))]
        with tempfile.TemporaryDirectory() as tmp:
            save_grid_summary(runs, [], tmp, "gs")
            text = (pathlib.Path(tmp) / "summary.md").read_text(encoding="utf-8")
        self.assertIn("Best episode return", text)
        self.assertNotIn("Best Task Metric", text)
        self.assertLess(text.index("hi"), text.index("lo"))


class TestGamesReportNoRacingColumns(unittest.TestCase):
    def _report(self, module_path, sims):
        spec = importlib.util.spec_from_file_location("game_analytics_under_test", module_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as tmp:
            mod.save_experiment_results(_data(sims), tmp)
            return (pathlib.Path(tmp) / "results.md").read_text(encoding="utf-8")

    def test_atari_report(self):
        text = self._report(_HERE.parent / "games/atari/analytics.py", [_sim(1, 3.0), _sim(2, 5.0)])
        self.assertNotIn("Progress", text)
        self.assertNotIn("Mean abs lat", text)
        self.assertNotIn("Finish Time", text)

    def test_sc2_report(self):
        sims = [_sim(1, 3.0, "win"), _sim(2, 5.0, "loss")]
        import games.sc2.analytics as sc2

        with tempfile.TemporaryDirectory() as tmp:
            sc2.save_experiment_results(_data(sims), tmp)
            text = (pathlib.Path(tmp) / "results.md").read_text(encoding="utf-8")
        self.assertNotIn("Progress", text)
        self.assertNotIn("Mean abs lat", text)
        self.assertNotIn("Finish Time", text)
        self.assertNotIn("track progress", text)
        self.assertIn("Win/Success Rate", text)

    def test_minerl_report(self):
        text = self._report(_HERE.parent / "games/minerl/analytics.py", [_sim(1)])
        self.assertNotIn("Progress", text)


if __name__ == "__main__":
    unittest.main()
