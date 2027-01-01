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
