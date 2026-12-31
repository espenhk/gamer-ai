"""Confirming a challenger before it replaces the champion (issue #612).

No game is needed: episodes are scripted per policy object.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import yaml

from framework.parallel_eval import EpisodeResult
from framework.run_config import RunConfig
from framework.training import EpisodeResult as LoopEpisodeResult
from framework.training import (
    _confirm_seed,
    _generation_seed,
    _greedy_loop_cmaes,
    _greedy_loop_genetic,
    _resolve_confirm_episodes,
    train_rl,
)
from games.sc2.adapter import SC2Adapter
from games.sc2.sc2_policies import SC2CMAESPolicy, SC2GeneticPolicy, SC2MultiHeadLinearPolicy

_POP = 4
_EVAL = 2
_CONFIRM = 5
_CHAMPION_SCORE = 10.0
_LUCKY = 50.0


class _Env:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.seeds: list[tuple | None] = []
        self._next: tuple | None = None

    def set_episode_seed(self, seed: int, episode: int = 0) -> None:
        self._next = (seed, episode)

    def get_episode_time_limit(self):
        return None

    def set_episode_time_limit(self, seconds) -> None:
        pass

    def reset(self):
        self.seeds.append(self._next)
        self._next = None
        return np.zeros(self.dim, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(self.dim, dtype=np.float32), 0.0, True, False, {}

    def save_replay(self, *args, **kwargs):
        return None

    def close(self) -> None:
        pass


def _setup(kind: str):
    """A policy whose champion, outside the generation, scores ``_CHAMPION_SCORE``."""
    if kind == "cmaes":
        policy = SC2CMAESPolicy(population_size=_POP, eval_episodes=_EVAL, fn_subset="minigame_move", seed=0)
        loop = _greedy_loop_cmaes
    else:
        policy = SC2GeneticPolicy(population_size=_POP, elite_k=2, eval_episodes=_EVAL, fn_subset="minigame_move")
        policy.initialize_random()
        loop = _greedy_loop_genetic
    champion = SC2MultiHeadLinearPolicy(policy._obs_spec, fn_ids=policy._fn_ids)
    policy._champion, policy._champion_reward = champion, _CHAMPION_SCORE
    return policy, loop, champion


def _script(monkeypatch, champion, later: float) -> None:
    """The first challenger scores ``_LUCKY`` on its ranking episodes, then *later*.

    Keyed on weights: CMA-ES rebuilds the challenger as a new object.
    """
    played: list[int] = [0]  # episodes of the lucky challenger
    lucky: list[bytes] = []

    def run(env, policy, obs, **kwargs):
        if policy is champion:
            reward = _CHAMPION_SCORE
        else:
            key = policy.to_flat().tobytes()
            if not lucky:
                lucky.append(key)
            if key == lucky[0]:
                played[0] += 1
                reward = _LUCKY if played[0] <= _EVAL else later
            else:
                reward = 0.0
        return LoopEpisodeResult(reward=reward, info={}, throttle_counts=[0, 0, 0], total_steps=1, trace=None)

    monkeypatch.setattr("framework.training._run_episode", run)


class _Evaluator:
    """Ranking batch: candidate 0 is lucky.  Confirmation batch: it scores *later*."""

    n_workers = 2

    def __init__(self, later: float) -> None:
        self.later = later
        self.confirm_seeds: list = []

    def evaluate(self, candidates, **kwargs):
        if candidates[0].eval_episodes == _CONFIRM:
            self.confirm_seeds.append(candidates[0].episode_seed)
            scores = [self.later, _CHAMPION_SCORE]
        else:
            # A champion appended to the generation is candidate _POP.
            scores = [_LUCKY] + [0.0] * (_POP - 1) + [_CHAMPION_SCORE]
        return [EpisodeResult(c.individual_idx, scores[i], {}, None, c.eval_episodes) for i, c in enumerate(candidates)]


def _run(policy, loop, tmp_path, *, evaluator=None, **kwargs):
    return loop(_Env(policy._obs_spec.dim), policy, 1, str(tmp_path / "weights.yaml"), evaluator=evaluator, **kwargs)


@pytest.mark.parametrize("parallel", [False, True], ids=["serial", "parallel"])
@pytest.mark.parametrize("seed_base", [None, 0], ids=["unseeded", "seeded"])
@pytest.mark.parametrize("kind", ["cmaes", "genetic"])
def test_lucky_challenger_does_not_take_the_title(kind, seed_base, parallel, tmp_path, monkeypatch):
    policy, loop, champion = _setup(kind)
    _script(monkeypatch, champion, later=1.0)

    result = _run(
        policy,
        loop,
        tmp_path,
        evaluator=_Evaluator(1.0) if parallel else None,
        episode_seed_base=seed_base,
        confirm_episodes=_CONFIRM,
    )

    assert policy._champion is champion
    assert policy.champion_reward == _CHAMPION_SCORE
    assert not result.greedy_sims[0].improved
    assert result.greedy_sims[0].reward == _LUCKY  # the record still describes the generation
    assert not (tmp_path / "weights.yaml").exists()  # nothing overwrote the saved champion
    if seed_base is None:
        assert result.best_reward == _CHAMPION_SCORE  # resume must not restore the lucky score


@pytest.mark.parametrize("parallel", [False, True], ids=["serial", "parallel"])
@pytest.mark.parametrize("seed_base", [None, 0], ids=["unseeded", "seeded"])
@pytest.mark.parametrize("kind", ["cmaes", "genetic"])
def test_confirmed_challenger_replaces_the_champion(kind, seed_base, parallel, tmp_path, monkeypatch):
    policy, loop, champion = _setup(kind)
    _script(monkeypatch, champion, later=30.0)

    result = _run(
        policy,
        loop,
        tmp_path,
        evaluator=_Evaluator(30.0) if parallel else None,
        episode_seed_base=seed_base,
        confirm_episodes=_CONFIRM,
    )

    assert policy._champion is not champion
    # Seeded: the score on the generation's episodes.  Unseeded: the confirmed mean.
    assert policy.champion_reward == (_LUCKY if seed_base == 0 else 30.0)
    assert result.greedy_sims[0].improved
    assert (tmp_path / "weights.yaml").exists()


@pytest.mark.parametrize("kind", ["cmaes", "genetic"])
def test_off_by_default_a_lucky_challenger_replaces_the_champion(kind, tmp_path, monkeypatch):
    policy, loop, champion = _setup(kind)
    _script(monkeypatch, champion, later=1.0)

    result = _run(policy, loop, tmp_path)

    assert policy._champion is not champion
    assert policy.champion_reward == _LUCKY
    assert result.greedy_sims[0].total_steps == _POP * _EVAL


@pytest.mark.parametrize("kind", ["cmaes", "genetic"])
def test_confirmation_episodes_have_their_own_seed_shared_by_both(kind, tmp_path, monkeypatch):
    policy, loop, champion = _setup(kind)
    _script(monkeypatch, champion, later=1.0)
    env = _Env(policy._obs_spec.dim)

    result = loop(env, policy, 1, str(tmp_path / "weights.yaml"), episode_seed_base=7, confirm_episodes=_CONFIRM)

    seed = _confirm_seed(7, 1)
    assert seed != _generation_seed(7, 1)
    assert env.seeds[-2 * _CONFIRM :] == [(seed, e) for e in range(_CONFIRM)] * 2
    assert result.greedy_sims[0].total_steps == (_POP + 1) * _EVAL + 2 * _CONFIRM


@pytest.mark.parametrize("later", [float("-inf"), _CHAMPION_SCORE], ids=["worker_failed", "tie"])
def test_champion_survives_a_failed_or_tied_confirmation(later, tmp_path):
    policy, loop, champion = _setup("cmaes")

    _run(policy, loop, tmp_path, evaluator=_Evaluator(later), confirm_episodes=_CONFIRM)

    assert policy._champion is champion
    assert policy.champion_reward == _CHAMPION_SCORE


def test_champion_outscoring_itself_does_not_raise_the_unseeded_bar(tmp_path, monkeypatch):
    """A genetic elite is re-scored every generation; a lucky repeat is not a new champion."""
    policy, loop, _ = _setup("genetic")
    elite = policy.population[0]
    policy._champion = elite

    def run(env, individual, obs, **kwargs):
        reward = _LUCKY if individual is elite else 0.0
        return LoopEpisodeResult(reward=reward, info={}, throttle_counts=[0, 0, 0], total_steps=1, trace=None)

    monkeypatch.setattr("framework.training._run_episode", run)

    result = _run(policy, loop, tmp_path, confirm_episodes=_CONFIRM)

    assert policy._champion is elite
    assert policy.champion_reward == _CHAMPION_SCORE
    assert not result.greedy_sims[0].improved


@pytest.mark.parametrize("placeholder_later", [100.0, 1.0], ids=["would_lose", "would_tie"])
@pytest.mark.parametrize("seed_base", [None, 0], ids=["unseeded", "seeded"])
@pytest.mark.parametrize("kind", ["cmaes", "genetic"])
def test_fresh_run_saves_its_first_champion(kind, seed_base, placeholder_later, tmp_path, monkeypatch):
    """No champion on disk yet: confirmation must not leave the run without one."""
    if kind == "cmaes":
        policy = SC2CMAESPolicy(population_size=_POP, eval_episodes=_EVAL, fn_subset="minigame_move", seed=0)
        loop, placeholder = _greedy_loop_cmaes, None
    else:
        policy = SC2GeneticPolicy(population_size=_POP, elite_k=2, eval_episodes=_EVAL, fn_subset="minigame_move")
        loop = _greedy_loop_genetic
    policy.initialize_random()
    if kind == "genetic":
        placeholder = policy._champion
        assert placeholder is policy.population[0]
    played: dict[bytes, int] = {}

    def run(env, individual, obs, **kwargs):
        # The placeholder ranks last; a confirmation against it would be lost or tied.
        key = individual.to_flat().tobytes()
        n = played[key] = played.get(key, 0) + 1
        if individual is placeholder:
            reward = -1.0 if n <= _EVAL else placeholder_later
        else:
            reward = 1.0
        return LoopEpisodeResult(reward=reward, info={}, throttle_counts=[0, 0, 0], total_steps=1, trace=None)

    monkeypatch.setattr("framework.training._run_episode", run)

    result = _run(policy, loop, tmp_path, episode_seed_base=seed_base, confirm_episodes=_CONFIRM)

    assert result.greedy_sims[0].improved
    assert policy._champion is not None
    assert (tmp_path / "weights.yaml").exists()


@pytest.mark.parametrize("seed_base", [None, 0], ids=["unseeded", "seeded"])
def test_champion_loaded_without_a_reward_is_still_defended(seed_base, tmp_path, monkeypatch):
    """A re-run seeds the champion from file with no reward; that one is on disk."""
    policy, loop, _ = _setup("genetic")
    champion = SC2MultiHeadLinearPolicy(policy._obs_spec, fn_ids=policy._fn_ids)
    policy.initialize_from_champion(champion)
    policy._champion_reward = float("-inf")
    lucky = policy.population[1]
    played: list[int] = [0]  # episodes of the lucky member

    def run(env, individual, obs, **kwargs):
        reward = _CHAMPION_SCORE if individual is champion else 0.0
        if individual is lucky:
            played[0] += 1
            reward = _LUCKY if played[0] <= _EVAL else 0.0
        return LoopEpisodeResult(reward=reward, info={}, throttle_counts=[0, 0, 0], total_steps=1, trace=None)

    monkeypatch.setattr("framework.training._run_episode", run)

    _run(policy, loop, tmp_path, episode_seed_base=seed_base, confirm_episodes=_CONFIRM)

    assert played[0] == _EVAL + _CONFIRM  # it was challenged and lost
    assert policy._champion is champion


def test_cmaes_loop_saves_the_distribution_mean_as_a_loadable_policy(tmp_path, monkeypatch):
    policy, loop, champion = _setup("cmaes")
    _script(monkeypatch, champion, later=1.0)

    _run(policy, loop, tmp_path, confirm_episodes=_CONFIRM)

    with open(tmp_path / "weights_mean.yaml") as f:
        saved = SC2MultiHeadLinearPolicy.from_cfg(yaml.safe_load(f), policy._obs_spec, fn_ids=policy._fn_ids)
    np.testing.assert_allclose(saved.to_flat(), policy._mean.astype(np.float32), rtol=1e-6)


def test_train_rl_passes_the_config_key_to_the_loop(tmp_path, monkeypatch):
    params = {
        "policy_type": "sc2_cmaes",
        "champion_confirm_episodes": _CONFIRM,
        "map_name": "MoveToBeacon",
        "n_sims": 2,
        "in_game_episode_s": 60.0,
        "policy_params": {"population_size": _POP, "eval_episodes": _EVAL},
    }
    spec = SC2Adapter().build_game_spec(
        "confirm", str(tmp_path), str(tmp_path / "weights.yaml"), str(tmp_path / "reward_config.yaml"), params, None
    )
    env = _Env(spec.obs_spec.dim)
    spec = dataclasses.replace(spec, make_env_fn=lambda: env, save_results_fn=lambda *args, **kwargs: None)
    monkeypatch.setattr("framework.training.time.sleep", lambda seconds: None)
    seen: list[int] = []

    def confirm(env, policy, previous, previous_reward, *, confirm_episodes, **kwargs):
        seen.append(confirm_episodes)
        return True, 0

    monkeypatch.setattr("framework.training._confirm_champion", confirm)

    train_rl(spec, RunConfig.from_training_params(params), no_interrupt=True)

    assert seen and set(seen) == {_CONFIRM}


def test_config_key_validation():
    assert _resolve_confirm_episodes({}, "q_learning", "ucb_q") == 0
    assert _resolve_confirm_episodes({"champion_confirm_episodes": None}, "cmaes", "sc2_cmaes") == 0
    assert _resolve_confirm_episodes({"champion_confirm_episodes": 10}, "genetic", "sc2_genetic") == 10
    with pytest.raises(ValueError, match=">= 0"):
        _resolve_confirm_episodes({"champion_confirm_episodes": -1}, "cmaes", "sc2_cmaes")
    with pytest.raises(ValueError, match="genetic / cmaes"):
        _resolve_confirm_episodes({"champion_confirm_episodes": 3}, "q_learning", "ucb_q")
