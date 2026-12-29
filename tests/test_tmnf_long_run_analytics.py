"""Long-run TMNF analytics (issue #560), on the synthetic fixture.

Covers games.tmnf.long_run_plots, its wiring into the TMNF report and
redo_analytics, and the bounded SB3 trajectory sampler.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from PIL import Image

from framework.analytics import ExperimentData, GreedySimResult, save_experiment_data_json
from games.tmnf import analytics, long_run_plots
from tests.long_run_fixture import make_long_run

_PLOTS = [name for _, name in long_run_plots.PLOT_FILES]
_PER_SIM = ["greedy_rewards.png", "greedy_progress.png", "reward_trajectory.png", "task_metrics.png"]


def _assert_bounded_images(directory: str) -> None:
    for name in os.listdir(directory):
        if name.endswith(".png"):
            with Image.open(os.path.join(directory, name)) as image:
                assert max(image.size) < 3000, f"{name} is {image.size}"


def test_long_run_report_renders_every_plot_and_stays_bounded(tmp_path):
    data = make_long_run(3000, trace_every=20)
    analytics.save_experiment_results(data, str(tmp_path))

    files = set(os.listdir(tmp_path))
    assert set(_PLOTS) <= files
    assert not files & set(_PER_SIM)
    _assert_bounded_images(str(tmp_path))

    report = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "long_run_dashboard.png" in report
    assert "| Sim " not in report
    assert len(report.splitlines()) < 150
    for line in report.splitlines():
        if line.startswith("!["):
            assert line.split("(")[1].rstrip(")") in files, line

    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "3,000 episodes" in summary
    assert "PB " in summary
    assert len(summary.splitlines()) < 80


def test_short_run_keeps_per_sim_output(tmp_path):
    data = make_long_run(60, trace_every=1)
    analytics.save_experiment_results(data, str(tmp_path))

    files = set(os.listdir(tmp_path))
    assert set(_PER_SIM) <= files
    assert "long_run_dashboard.png" in files
    assert "| Sim " in (tmp_path / "results.md").read_text(encoding="utf-8")


def test_run_without_traces_or_finishes(tmp_path):
    """An early run with scalar-only sims (old SB3 saves) still renders."""
    sims = [
        GreedySimResult(sim=i, reward=float(i), improved=True, throttle_counts=[0, 0, 0], total_steps=5)
        for i in range(3)
    ]
    data = ExperimentData("bare", [], [], sims, None, "w.yaml", "r.yaml", {}, {})
    long_run_plots.save_long_run_plots(data, str(tmp_path))

    files = set(os.listdir(tmp_path))
    assert {"long_run_dashboard.png", "learning_curves.png", "summary.md"} <= files
    assert not files & {"finish_progression.png", "trajectory_overlay.png", "speed_map.png", "action_mix_trend.png"}


def test_redo_analytics_regenerates_long_run_plots(tmp_path):
    from redo_analytics import redo_analytics

    experiment = tmp_path / "exp"
    save_experiment_data_json(make_long_run(400, trace_every=10), str(experiment / "results"))

    redo_analytics([str(experiment)], game="tmnf")

    assert set(_PLOTS) <= set(os.listdir(experiment / "results"))


@pytest.mark.parametrize("track", ["a03", "a03_centerline"])
def test_load_centerline(track):
    line = long_run_plots.load_centerline(track)
    assert line is not None and line.shape[1] == 2


def test_load_centerline_unknown_track():
    assert long_run_plots.load_centerline("nope") is None
    assert long_run_plots.load_centerline("") is None


def test_pb_indices_skip_unfinished_and_slower():
    times = np.array([np.nan, 30.0, 31.0, np.nan, 29.0])
    assert long_run_plots._pb_indices(times) == [1, 4]


def test_speed_per_point_interpolates_gaps_but_not_beyond():
    points = np.column_stack([np.arange(10.0), np.zeros(10)])
    trace = make_long_run(3, trace_every=1).greedy_sims[0].trace
    trace.pos_x, trace.pos_z, trace.speed_trace = [0.0, 4.0], [0.0, 0.0], [10.0, 30.0]
    speeds = long_run_plots._speed_per_point([(1, trace)], points)
    assert speeds[:5].tolist() == [10.0, 15.0, 20.0, 25.0, 30.0]
    assert np.isnan(speeds[5:]).all()


def test_sb3_trace_sampler_is_bounded_and_keeps_best(monkeypatch):
    from framework import sb3_support

    monkeypatch.setattr(sb3_support, "_MAX_SB3_TRACES", 8)
    sampler = sb3_support._TraceSampler()
    sims = []
    best = None
    for i in range(500):
        sim = GreedySimResult(sim=i, reward=0.0, improved=i == 3, throttle_counts=[0, 0, 0], total_steps=4)
        sims.append(sim)
        best = sim if sim.improved else best
        for step in range(4):
            sampler.step(0, {"pos_x": float(step), "pos_z": 1.0, "speed_ms": 2.0})
        sampler.finish(0, sim, {"track_progress": 0.5}, best)

    kept = [s for s in sims if s.trace is not None]
    assert 1 <= len(kept) <= 8
    assert sims[3] in kept
    assert kept[-1].sim > 350  # still sampling late in the run
    assert kept[0].trace.pos_x == [1.0, 3.0]
    assert kept[0].trace.speed_trace == [2.0, 2.0]
    assert sampler._buffers == {}


def test_sb3_trace_sampler_ignores_games_without_positions():
    from framework import sb3_support

    sampler = sb3_support._TraceSampler()
    sim = GreedySimResult(sim=0, reward=0.0, improved=True, throttle_counts=[0, 0, 0], total_steps=1)
    sampler.step(0, {})
    sampler.finish(0, sim, {}, sim)
    assert sim.trace is None


def _sim(**kwargs) -> GreedySimResult:
    base = {"sim": 0, "reward": 1.0, "improved": False, "throttle_counts": [0, 0, 0], "total_steps": 10}
    return GreedySimResult(**{**base, **kwargs})


def _data(sims: list, speed: float = 10.0) -> ExperimentData:
    timings = {"start": "-", "end": "-", "total_s": 1.0}
    return ExperimentData("d", [], [], sims, None, "w.yaml", "r.yaml", {"speed": speed}, timings)


def test_old_wall_clock_finish_times_are_shown_in_race_seconds(tmp_path):
    old = _sim(finish_time_s=3.0)
    new = _sim(finish_time_s=28.0, game_extras={"finish_time_clock": "race"})
    data = _data([old, new])

    converted = long_run_plots.in_race_time(data)
    assert [s.finish_time_s for s in converted.greedy_sims] == [30.0, 28.0]
    assert long_run_plots.in_race_time(converted).greedy_sims == converted.greedy_sims
    assert old.finish_time_s == 3.0  # the saved data is not modified

    analytics.save_experiment_results(_data([old]), str(tmp_path))
    for name in ("summary.md", "results.md"):
        text = (tmp_path / name).read_text(encoding="utf-8")
        assert "30.0" in text and " 3.0" not in text, name


def test_lapped_episodes_without_times_do_not_read_as_unfinished():
    import matplotlib.pyplot as plt

    run = long_run_plots._extract(_data([_sim(laps_completed=1, final_track_progress=0.4)]))
    fig, ax = plt.subplots()
    long_run_plots._draw_finish_times(ax, run)
    assert [t.get_text() for t in ax.texts] == ["Laps completed, but no lap times were recorded"]
    plt.close(fig)


def test_best_episodes_table_counts_completed_laps():
    run = long_run_plots._extract(_data([_sim(laps_completed=1, final_track_progress=0.4)]))
    assert "| 140% |" in long_run_plots._best_episodes_table(run)[-1]


def test_respawn_splits_the_path():
    segments = long_run_plots.split_respawns([190.0, 200.0, 210.0, 0.0, 10.0], [0.0] * 5)
    assert [s[:, 0].tolist() for s in segments] == [[190.0, 200.0, 210.0], [0.0, 10.0]]

    trace = make_long_run(3, trace_every=1).greedy_sims[0].trace
    trace.pos_x, trace.pos_z = [190.0, 200.0, 210.0, 0.0, 10.0], [0.0] * 5
    path = long_run_plots._path(trace)
    assert np.isnan(path[3]).all()
    assert np.isfinite(np.delete(path, 3, axis=0)).all()


def test_lapped_fixture_reports_finish_times(tmp_path):
    data = make_long_run(800, trace_every=20, respawn_share=1.0)
    assert not any(s.termination_reason == "finish" for s in data.greedy_sims)
    analytics.save_experiment_results(data, str(tmp_path))

    assert "finish_progression.png" in os.listdir(tmp_path)
    assert "PB " in (tmp_path / "summary.md").read_text(encoding="utf-8")
