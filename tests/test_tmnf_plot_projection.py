"""Top-down TMNF plots are seen from above (issue #739).

World x must increase to the left when z runs up the page.  Each plot is drawn
from a path with a known left turn (heading +z, then +x) and the turn is
measured in screen coordinates on the finished figure.
"""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from framework.analytics import (
    ColdStartRestartResult,
    ColdStartSimResult,
    ExperimentData,
    GreedySimResult,
    ProbeResult,
    RunTrace,
)
from games.tmnf import analytics, lap_trace, long_run_plots
from games.tmnf.topdown import view_from_above

# Up the +z axis, then a left turn towards +x (as both corners of A03 are driven).
_LEG = np.linspace(0.0, 100.0, 21)
_X = np.concatenate([np.zeros(21), _LEG[1:]])
_Z = np.concatenate([_LEG, np.full(20, 100.0)])


def _screen_turn(ax) -> float:
    """Cross product of the two legs on screen: positive for a left turn."""
    ax.figure.canvas.draw()
    start, corner, end = ax.transData.transform([(_X[0], _Z[0]), (_X[20], _Z[20]), (_X[-1], _Z[-1])])
    a, b = corner - start, end - corner
    return float(a[0] * b[1] - a[1] * b[0])


@pytest.fixture
def figures(monkeypatch):
    """Every figure the code under test saves, kept open for inspection."""
    kept = []
    close = plt.close
    monkeypatch.setattr(plt, "close", lambda fig=None: kept.append(fig))
    yield kept
    for fig in kept:
        close(fig)


def _map_axes(figures) -> list:
    return [ax for fig in figures for ax in fig.axes if ax.get_aspect() == 1.0]


def _assert_left_turns(figures, expected: int) -> None:
    axes = _map_axes(figures)
    assert len(axes) == expected
    for ax in axes:
        assert _screen_turn(ax) > 0, ax.get_title()


def _trace() -> RunTrace:
    n = len(_X)
    return RunTrace(
        pos_x=_X.tolist(),
        pos_z=_Z.tolist(),
        throttle_state=[],
        total_reward=1.0,
        speed_trace=[20.0] * n,
    )


def _data(n: int = 10) -> ExperimentData:
    sims = [
        GreedySimResult(
            sim=i, reward=float(i), improved=True, throttle_counts=[0, 0, 1], total_steps=41, trace=_trace()
        )
        for i in range(1, n + 1)
    ]
    probes = [ProbeResult(action_idx=0, action_name="a", reward=1.0, trace=_trace())]
    cold = ColdStartRestartResult(
        restart=1,
        sims=[ColdStartSimResult(sim=1, reward=1.0, throttle_counts=[0, 0, 1], total_steps=41, trace=_trace())],
        best_reward=1.0,
        beat_probe_floor=True,
    )
    return ExperimentData("left", probes, [cold], sims, None, "w.yaml", "r.yaml", {}, {}, track="no_such_track")


def test_unprojected_axes_would_fail_and_the_helper_is_idempotent(figures):
    fig, (plain, above) = plt.subplots(1, 2)
    plain.plot(_X, _Z)
    plain.set_aspect("equal", adjustable="datalim")
    view_from_above(above)
    above.plot(_X, _Z)
    view_from_above(above)
    assert _screen_turn(plain) < 0  # mirrored: the bug
    assert _screen_turn(above) > 0
    figures.append(fig)


@pytest.mark.parametrize(
    "plot, maps",
    [
        (analytics.plot_probe_paths, 1),
        (analytics.plot_cold_start_best_run, 1),
        (analytics.plot_greedy_best_run, 1),
        (long_run_plots.plot_trajectory_overlay, 5),
        (long_run_plots.plot_speed_map, 3),
        (long_run_plots.plot_long_run_dashboard, 1),
    ],
)
def test_left_turn_is_drawn_as_a_left_turn(plot, maps, figures, tmp_path):
    plot(_data(), str(tmp_path))
    _assert_left_turns(figures, maps)


def test_grid_comparison_paths(figures, tmp_path):
    analytics.plot_gs_comparison_paths([("one", _data()), ("two", _data())], str(tmp_path))
    _assert_left_turns(figures, 1)


def test_best_lap_trace(figures, tmp_path):
    n = len(_X)
    lap = lap_trace.Lap(
        x=_X,
        z=_Z,
        speed=np.full(n, 20.0),
        time_s=np.linspace(0.0, 10.0, n),
        distance=np.linspace(0.0, 200.0, n),
        offset=np.zeros(n),
        controls=None,
        lap_time_s=10.0,
        exact_time=True,
        derived_timing=False,
        episode=1,
    )
    centreline = np.column_stack([_X, _Z])
    lap_trace.plot_lap_trace(lap, lap, centreline, str(tmp_path / "lap.png"), "left")
    _assert_left_turns(figures, 1)
