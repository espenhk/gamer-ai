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
    budget.tick(1, 5.0, target=10, save=lambda: saves.append(1))
    assert not saves
    now[0] = 61.0
    budget.tick(2, 3.0, target=10, save=lambda: saves.append(2), mutation_scale=0.2)
    assert saves == [2]

    resumed = RunBudget(path)
    assert (resumed.done, resumed.episodes, resumed.best_reward, resumed.mutation_scale) == (2, 2, 5.0, 0.2)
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
