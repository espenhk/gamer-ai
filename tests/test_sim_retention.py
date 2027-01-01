"""A run holds bulk data for a bounded number of episodes (issue #729)."""

from __future__ import annotations

import dataclasses
import json
import shutil

import pytest

from distributed.protocol import experiment_to_json
from framework import run_budget, training
from framework.analytics import ExperimentData, GreedySimResult, RunTrace
from framework.run_config import RunConfig
from framework.sim_retention import SimRetention
from games.gym_classic.adapter import GymClassicAdapter


def _sim(i: int, **kw) -> GreedySimResult:
    return GreedySimResult(
        **{
            "sim": i,
            "reward": 0.0,
            "improved": False,
            "throttle_counts": [0, 0, 0],
            "total_steps": 2,
            "trace": RunTrace(pos_x=[float(i)], pos_z=[0.0], throttle_state=[(1.0, 0.0, 0.0)] * 2, total_reward=0.0),
            "weights": {"w": float(i)},
            "game_extras": {"obs_averages": {"speed": float(i)}, "xy_hist": [[i]], "skipped_frames": i},
            **kw,
        }
    )


def _bulk(sim: GreedySimResult) -> bool:
    return sim.trace is not None or sim.weights is not None or sim.extra("obs_averages") is not None


def _json(sims: list) -> str:
    data = ExperimentData("d", [], [], sims, None, "w.yaml", "r.yaml", {}, {})
    return experiment_to_json(data.slim_for_summary())


def _feed(retention: SimRetention, sims: list) -> None:
    for sim in sims:
        retention.add(sim)


def test_bulk_data_is_held_for_a_thinned_sample_only():
    sims = [_sim(i) for i in range(1, 2001)]
    saved = _json([dataclasses.replace(s) for s in sims])

    _feed(SimRetention(cap=8), sims)

    held = [s.sim for s in sims if _bulk(s)]
    assert len(held) <= 8 + 4
    assert 1 in held  # the best reward: the first of equals, as max() picks it
    assert held[-1] > 1500  # still sampling late in the run
    dropped = sims[-2]
    assert (dropped.trace, dropped.weights) == (None, None)
    assert dropped.game_extras == {"skipped_frames": dropped.sim}
    assert _json(sims) == saved  # experiment_data.json holds exactly what it did


def test_notable_records_keep_their_bulk_data():
    notable = {
        37: {"reward": 9.0},  # best reward
        41: {"finish_time_s": 30.0},  # first finish
        53: {"finish_time_s": 20.0},  # fastest finish
        61: {"finish_time_s": 25.0},
        71: {"improved": True},
        83: {"improved": True},  # latest improvement
    }
    sims = [_sim(i, **notable.get(i, {})) for i in range(1, 1001)]

    _feed(SimRetention(cap=4), sims)

    held = {s.sim for s in sims if _bulk(s)}
    assert {37, 41, 53, 83} <= held
    assert not {61, 71} & held


def test_new_bests_stay_until_the_sample_is_thinned():
    sims = [_sim(i, improved=i in (3, 5)) for i in range(1, 8)]
    _feed(SimRetention(cap=100), sims)
    assert all(_bulk(s) for s in sims)


def test_without_a_cap_everything_is_kept():
    sims = [_sim(i) for i in range(1, 51)]
    _feed(SimRetention(cap=None), sims)
    assert all(_bulk(s) for s in sims)


def _train(tmp_path, policy_type: str, n_sims: int) -> list:
    """The records an in-process run holds when it writes its results."""
    adapter = GymClassicAdapter()
    params = {
        "map_name": "CartPole-v1",
        "speed": 1.0,
        "use_env_episode_length": True,
        "in_game_episode_s": 10.0,
        "max_episode_steps": 20,
        "n_sims": n_sims,
        "mutation_scale": 0.05,
        "policy_type": policy_type,
        "policy_params": {"population_size": 3, "elite_k": 1} if policy_type == "genetic" else {},
    }
    if policy_type == "cmaes":
        params["policy_params"] = {"population_size": 3}
    reward_cfg = tmp_path / "reward_config.yaml"
    shutil.copy(f"{adapter.config_dir}/reward_config.yaml", reward_cfg)
    seen: list = []
    spec = adapter.build_game_spec(
        "t", str(tmp_path), str(tmp_path / "policy_weights.yaml"), str(reward_cfg), params, None
    )
    spec = dataclasses.replace(spec, save_results_fn=lambda data, _dir: seen.extend(data.greedy_sims))
    training.train_rl(spec, RunConfig.from_training_params(params), no_interrupt=True)
    return seen


@pytest.mark.parametrize("policy_type", ["hill_climbing", "epsilon_greedy", "genetic", "cmaes"])
def test_every_framework_loop_bounds_an_unbudgeted_run(tmp_path, monkeypatch, policy_type):
    monkeypatch.delenv(run_budget.PROGRESS_ENV, raising=False)
    monkeypatch.setattr(training, "MAX_BULK_SIMS", 4, raising=False)
    monkeypatch.setattr(training.time, "sleep", lambda s: None)

    sims = _train(tmp_path, policy_type, 60)

    assert len(sims) == 60
    assert sum(s.trace is not None for s in sims) <= 4 + 4
    assert sum(s.weights is not None for s in sims) <= 4 + 4
    assert max(sims, key=lambda s: s.reward).trace is not None


def test_a_budgeted_chunk_writes_every_record_in_full(tmp_path, monkeypatch):
    monkeypatch.setenv(run_budget.PROGRESS_ENV, str(tmp_path / "run_progress.json"))
    monkeypatch.setattr(training, "MAX_BULK_SIMS", 4, raising=False)
    monkeypatch.setattr(training.time, "sleep", lambda s: None)

    _train(tmp_path, "epsilon_greedy", 30)

    chunk = json.loads((tmp_path / "results" / run_budget.CHUNK_DATA_NAME).read_text())
    assert [s["trace"] is not None for s in chunk["greedy_sims"]] == [True] * 30


@pytest.mark.parametrize("game", ["tmnf", "torcs"])
def test_weight_evolution_plot_does_not_need_get_cmap(tmp_path, monkeypatch, game):
    """``plt.cm.get_cmap`` is gone in matplotlib 3.11."""
    import importlib

    import matplotlib.pyplot as plt

    analytics = importlib.import_module(f"games.{game}.analytics")
    monkeypatch.delattr(plt.cm, "get_cmap", raising=False)
    weights = {f"{h}_weights": {analytics.OBS_NAMES[0]: 1.0} for h in ("steer", "accel", "brake")}
    sims = [_sim(i, weights=weights) for i in (1, 2)]
    analytics.plot_weight_evolution(ExperimentData("d", [], [], sims, None, "w", "r", {}, {}), str(tmp_path))
    assert (tmp_path / "greedy_weight_evolution.png").exists()


@pytest.mark.parametrize("budgeted", [False, True])
def test_sb3_thins_the_other_bulk_fields_only_without_a_budget(monkeypatch, budgeted):
    from framework import sb3_support
    from framework.sim_retention import drop_bulk, drop_trace

    monkeypatch.setattr(sb3_support, "_MAX_SB3_TRACES", 4)
    sampler = sb3_support._TraceSampler(drop_trace if budgeted else drop_bulk)
    sims = [_sim(i, trace=None) for i in range(200)]
    for sim in sims:
        sampler.step(0, {})  # a game without positions still has its extras thinned
        sampler.finish(0, sim, {})

    held = sum(sim.extra("obs_averages") is not None for sim in sims)
    assert held == 200 if budgeted else held <= 4 + 4


def _capture_weight_figure(monkeypatch, analytics, data, tmp_path):
    """``(episodes drawn, episodes with an improvement line)`` of the weight-evolution plot."""
    figures: list = []
    monkeypatch.setattr(analytics, "_save", lambda fig, path: figures.append(fig))
    analytics.plot_weight_evolution(data, str(tmp_path))
    assert figures, "no weight-evolution plot"
    lines = figures[0].axes[0].lines
    marked = {int(line.get_xdata()[0]) for line in lines if len(set(line.get_xdata())) == 1}
    drawn = max(len(line.get_xdata()) for line in lines)
    analytics.plt.close(figures[0])
    return drawn, marked


def _long_run(analytics, n: int, improved: set) -> ExperimentData:
    """*n* linear-policy records as an unbudgeted run holds them at its end."""
    weights = {f"{h}_weights": {analytics.OBS_NAMES[0]: 1.0} for h in ("steer", "accel", "brake")}
    sims = [_sim(i, weights=weights, improved=i in improved) for i in range(1, n + 1)]
    _feed(SimRetention(), sims)
    return ExperimentData("d", [], [], sims, None, "w", "r", {}, {})


@pytest.mark.parametrize("game", ["tmnf", "torcs"])
@pytest.mark.parametrize("episodes", [900, 1500, 2000, 3000, 3500])
def test_weight_evolution_of_a_long_run_draws_the_sample_and_every_improvement(tmp_path, monkeypatch, game, episodes):
    import importlib

    analytics = importlib.import_module(f"games.{game}.analytics")
    improved = {2, 3, 5, 9, 17, 101, 333, 555, 777, episodes - 1}
    data = _long_run(analytics, episodes, improved)

    drawn, marked = _capture_weight_figure(monkeypatch, analytics, data, tmp_path)

    assert 200 <= drawn <= 1000
    assert marked == improved


_GAMES = ["tmnf", "torcs", "sc2", "rocket_league", "beamng", "assetto_corsa", "iracing"]


def _feature_names() -> list[str]:
    from games.iracing.analytics import _OBS_AVG_PLOTS

    corners = ("fl", "fr", "rl", "rr")
    return (
        [name for features, *_ in _OBS_AVG_PLOTS for name in features]
        + [f"{kind}_{c}" for kind in ("wheel_slip", "wheel_contact") for c in corners]
        + ["engine_rpm", "gear", "abs_lateral_offset_m", "airborne", "speed_ms"]
        + ["ball_touches", "boost_amount", "dist_to_ball", "vel_towards_ball"]
    )


def _report_sims(game: str, n: int) -> list:
    names = _feature_names()
    weights = None
    if game in ("tmnf", "torcs"):
        from games.tmnf.obs_spec import OBS_NAMES

        weights = {f"{h}_weights": {OBS_NAMES[0]: 1.0} for h in ("steer", "accel", "brake")}
    shape = (10, 8) if game == "rocket_league" else (8, 8)
    sims = []
    for i in range(1, n + 1):
        sims.append(
            _sim(
                i,
                reward=float(i % 97),
                improved=i in (1, 5, 900),
                throttle_counts=[i % 3, i % 5, i % 7],
                total_steps=10 + i % 11,
                finish_time_s=30.0 + i % 13 if i % 4 == 0 else None,
                mean_abs_lateral_offset=(i % 9) / 10,
                final_track_progress=(i % 10) / 10,
                termination_reason=("finish", "timeout", "crash", "goal_scored")[i % 4],
                reward_components={"progress": float(i % 6)},
                canonical_score=float(i % 101),
                weights=weights,
                game_extras={
                    "obs_averages": {name: float(i % 23) for name in names},
                    "xy_hist": [[i % 3] * shape[1] for _ in range(shape[0])],
                    "action_counts": {1: i % 5 + 1},
                    "skipped_frames": i % 2,
                    "finish_time_clock": "race",
                },
            )
        )
    return sims


def _reports(analytics, sims: list, directory) -> dict[str, str]:
    data = ExperimentData("d", [], [], sims, None, "w", "r", {}, {"start": "-", "end": "-", "total_s": 1.0})
    analytics.save_experiment_results(data, str(directory))
    return {path.name: path.read_text(encoding="utf-8") for path in directory.glob("*.md")}


def _numbers_only(text: str) -> list[str]:
    """The report without blank lines and the two lines that state coverage."""
    coverage = (" cover ", "Trajectories were recorded")
    return [line for line in text.splitlines() if line and not any(c in line for c in coverage)]


@pytest.mark.parametrize("game", _GAMES)
def test_no_report_number_comes_from_the_sample(tmp_path, monkeypatch, game):
    import importlib
    from pathlib import Path

    from matplotlib.figure import Figure

    analytics = importlib.import_module(f"games.{game}.analytics")
    # The images are not under test; an empty file keeps the report's links.
    monkeypatch.setattr(Figure, "savefig", lambda self, path, *a, **kw: Path(path).touch())
    monkeypatch.setattr(Figure, "tight_layout", lambda self, *a, **kw: None)

    full = _reports(analytics, _report_sims(game, 3000), tmp_path / "full")
    sims = _report_sims(game, 3000)
    _feed(SimRetention(), sims)
    covered = sum(s.trace is not None for s in sims)
    thinned = _reports(analytics, sims, tmp_path / "thinned")

    assert covered < 500
    assert full.keys() == thinned.keys()
    for name in full:
        assert _numbers_only(thinned[name]) == _numbers_only(full[name]), name
    assert f"cover {covered:,} of 3,000 episodes" in thinned["results.md"]
    assert " cover " not in full["results.md"]
