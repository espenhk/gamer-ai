"""Tests for framework/run_budget.py and its wiring into the training loops (issue #558)."""

from __future__ import annotations

import json
import math

import pytest

from framework import run_budget
from framework.run_budget import RunBudget


def test_inert_without_progress_file(monkeypatch):
    monkeypatch.delenv(run_budget.PROGRESS_ENV, raising=False)
    budget = RunBudget.from_env()
    budget.tick(5, 1.0, target=5, save=lambda: pytest.fail("must not save"))
    assert not budget.active and not budget.exhausted(10**9)


def test_stops_on_deadline_or_iteration_count(tmp_path):
    now = [100.0]
    budget = RunBudget(str(tmp_path / "p.json"), deadline=110.0, stop_at=7, clock=lambda: now[0])
    assert not budget.exhausted(6)
    assert budget.exhausted(7)
    now[0] = 110.0
    assert budget.exhausted(0)


def test_tick_flushes_when_due_and_next_chunk_continues(tmp_path):
    path = str(tmp_path / "p.json")
    now, saves = [0.0], []
    budget = RunBudget(path, flush_s=60, clock=lambda: now[0])
    budget.tick(1, -math.inf, target=10, save=lambda: saves.append(1))
    assert not saves
    budget.tick(2, 5.0, target=10, save=lambda: saves.append(2))
    assert saves == [2]  # a new best is persisted at once, not at the next timer
    assert RunBudget(path).best_reward == 5.0
    budget.tick(3, 5.0, target=10, save=lambda: saves.append(3))
    assert saves == [2]
    now[0] = 61.0
    budget.tick(4, -math.inf, target=10, save=lambda: saves.append(4), mutation_scale=0.2, baseline_s=7.0)
    assert saves == [2, 4]

    resumed = RunBudget(path)
    assert (resumed.done, resumed.episodes, resumed.best_reward, resumed.mutation_scale) == (4, 4, 5.0, 0.2)
    assert resumed.baseline_s == 7.0
    assert json.loads((tmp_path / "p.json").read_text())["complete"] is False


def test_unreadable_progress_starts_at_zero(tmp_path):
    (tmp_path / "p.json").write_text("{half")
    budget = RunBudget(str(tmp_path / "p.json"))
    assert budget.done == 0 and budget.best_reward == -math.inf


@pytest.mark.parametrize("policy_type", ["genetic", "epsilon_greedy"])
def test_train_rl_in_chunks_matches_one_target(tmp_path, monkeypatch, policy_type):
    """Two budgeted calls continue the numbering and stop at n_sims instead of restarting."""
    import shutil

    from framework.run_config import RunConfig
    from framework.training import train_rl
    from games.gym_classic.adapter import GymClassicAdapter

    adapter = GymClassicAdapter()
    params = {
        "map_name": "CartPole-v1",
        "speed": 1.0,
        "use_env_episode_length": True,
        "in_game_episode_s": 10.0,
        "max_episode_steps": 30,
        "n_sims": 5,
        "mutation_scale": 0.05,
        "policy_type": policy_type,
        "policy_params": {"population_size": 3, "elite_k": 1} if policy_type == "genetic" else {},
    }
    reward_cfg = tmp_path / "reward_config.yaml"
    shutil.copy(f"{adapter.config_dir}/reward_config.yaml", reward_cfg)
    weights = tmp_path / "policy_weights.yaml"
    progress = tmp_path / "run_progress.json"
    monkeypatch.setenv(run_budget.PROGRESS_ENV, str(progress))

    def chunk(stop_at):
        monkeypatch.setenv(run_budget.STOP_AT_ENV, str(stop_at))
        spec = adapter.build_game_spec("t", str(tmp_path), str(weights), str(reward_cfg), params, None)
        data = train_rl(spec, RunConfig.from_training_params(params), no_interrupt=True)
        return [s.sim for s in data.greedy_sims], json.loads(progress.read_text())

    sims, first = chunk(3)
    assert sims == [1, 2, 3] and not first["complete"]
    sims, second = chunk(100)
    assert sims == [4, 5] and second["complete"]
    assert second["best_reward"] >= first["best_reward"]
    assert (tmp_path / "results" / run_budget.CHUNK_DATA_NAME).exists()


class _StubEnv:
    """Just enough of an env for the greedy loops; rewards come from a stubbed episode runner."""

    def get_episode_time_limit(self):
        return None

    def reset(self):
        return None, {}


def _episode(reward):
    from framework.training import EpisodeResult

    return EpisodeResult(reward=reward, info={}, throttle_counts=[0, 0, 0], total_steps=1, trace=None)


def test_q_learning_keeps_champion_and_latest_learner_apart(tmp_path, monkeypatch):
    from framework import training

    class Learner:
        episodes = 0

        def on_episode_end(self):
            self.episodes += 1

        def to_cfg(self):
            return {}

        def save(self, path):
            with open(path, "w") as fh:
                fh.write(f"episode: {self.episodes}\n")

        def save_trainer_state(self, path):
            self.save(path)

    rewards = iter([1.0, 500.0, 3.0, 2.0])
    monkeypatch.setattr(training, "_run_episode", lambda *a, **kw: _episode(next(rewards)))
    weights = tmp_path / "policy_weights.yaml"
    budget = RunBudget(str(tmp_path / "p.json"), stop_at=4)
    training._greedy_loop_q_learning(_StubEnv(), Learner(), 10, str(weights), budget=budget)

    assert weights.read_text() == "episode: 2\n"  # the 500, as without a budget
    latest = training.resume_weights_path(str(weights))
    assert open(latest).read() == "episode: 4\n"
    assert (tmp_path / "resume" / "trainer_state.npz").read_text() == "episode: 4\n"
    assert RunBudget(str(tmp_path / "p.json")).best_reward == 500.0


def test_crash_after_a_new_best_does_not_let_a_worse_candidate_win(tmp_path, monkeypatch):
    from framework import training
    from framework.policies import NeuralNetPolicy
    from games.gym_classic.env_specs import resolve_env_spec
    from games.gym_classic.obs_spec import build_obs_spec_for

    obs_spec = build_obs_spec_for(resolve_env_spec("CartPole-v1"))
    weights = str(tmp_path / "policy_weights.yaml")
    progress = str(tmp_path / "p.json")

    def policy():
        return NeuralNetPolicy(obs_spec, action_dim=1, hidden_sizes=[4])

    def crash(*a, **kw):
        raise OSError("killed")

    episodes = iter([_episode(100.0)])
    monkeypatch.setattr(training, "_run_episode", lambda *a, **kw: next(episodes, None) or crash())
    with pytest.raises(OSError):
        training._greedy_loop(_StubEnv(), policy(), 5, 0.1, weights, budget=RunBudget(progress, flush_s=10**9))
    champion = open(weights).read()

    monkeypatch.setattr(training, "_run_episode", lambda *a, **kw: _episode(1.0))
    resumed = RunBudget(progress, stop_at=2)
    training._greedy_loop(_StubEnv(), policy(), 5, 0.1, weights, budget=resumed)
    assert open(weights).read() == champion


def test_es_search_centre_survives_a_chunk_boundary(tmp_path, monkeypatch):
    import numpy as np

    from framework import training
    from framework.policies import WeightedLinearPolicy
    from games.gym_classic.env_specs import resolve_env_spec
    from games.gym_classic.obs_spec import build_obs_spec_for

    obs_spec = build_obs_spec_for(resolve_env_spec("CartPole-v1"))
    weights = str(tmp_path / "policy_weights.yaml")
    progress = str(tmp_path / "p.json")
    centres = []

    def run(env, policy, *a, **kw):
        centres.append(policy.to_flat())
        return _episode(float(len(centres) % 2))

    monkeypatch.setattr(training, "_run_episode", run)
    for stop_at in (3, 4):
        start = WeightedLinearPolicy(obs_spec, ["action"], weights)
        training._greedy_loop(_StubEnv(), start, 10, 0.1, weights, budget=RunBudget(progress, stop_at=stop_at))
        if stop_at == 3:
            saved = np.load(tmp_path / "es_theta.npy")
    assert not np.allclose(saved, WeightedLinearPolicy(obs_spec, ["action"], weights).to_flat())
    plus, minus = centres[-2], centres[-1]
    assert np.allclose((plus + minus) / 2, saved, atol=1e-5)


def test_empty_replay_buffer_defers_updates_without_compounding():
    from framework.sb3_policies import SACPolicy
    from games.gym_classic.env_specs import resolve_env_spec
    from games.gym_classic.obs_spec import build_obs_spec_for

    class Algo:
        def __init__(self, learning_starts: int = 100):
            pass

    class Model:
        num_timesteps = 3000
        learning_starts = 2100  # offset left in the checkpoint by an earlier resume

    obs_spec = build_obs_spec_for(resolve_env_spec("Pendulum-v1"))
    for params, expected in (({}, 3100), ({"learning_starts": 500}, 3500)):
        policy = SACPolicy(obs_spec, policy_params=params)
        policy._model = Model()
        policy._defer_updates(Algo)
        assert policy._model.learning_starts == expected


def test_note_step_records_the_logged_step_without_moving_the_saved_one(tmp_path):
    path = str(tmp_path / "progress.json")
    budget = RunBudget(path)
    budget.done, budget.target = 100, 1000
    budget.note_step(180)
    record = run_budget.read_progress(path)
    assert (record["iterations_done"], record["last_step"], record["complete"]) == (100, 180, False)
    assert RunBudget(path).last_step is None  # a new invocation has logged nothing yet
    RunBudget().note_step(5)  # inert without a progress file
