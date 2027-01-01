"""The score head: one output per discrete action, chosen by argmax (issue #699)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import yaml

from framework.action_head import ScoredActions, scored_table
from framework.obs_spec import ObsDim, ObsSpec
from framework.training import _make_policy

_TYPES = ("hill_climbing", "neural_net", "genetic", "cmaes", "lstm")
_SPEC = ObsSpec([ObsDim(f"f{i}", 1.0, "") for i in range(5)])
#: Three actions of two values each, so that a returned row is unmistakable.
_TABLE = ScoredActions([[10.0, 11.0], [20.0, 21.0], [30.0, 31.0]])


@pytest.fixture(autouse=True)
def _seeded(monkeypatch):
    real = np.random.default_rng
    seeds = itertools.count(0)
    monkeypatch.setattr(np.random, "default_rng", lambda seed=None: real(next(seeds) if seed is None else seed))
    np.random.seed(0)


def _make(policy_type, weights_file, *, actions=_TABLE, spec=_SPEC, re_initialize=False, **params):
    if policy_type in ("genetic", "cmaes", "lstm"):
        params.setdefault("population_size", 6)
    return _make_policy(
        policy_type,
        obs_spec=spec,
        head_names=["action"],
        discrete_actions=actions,
        weights_file=str(weights_file),
        policy_params=params,
        re_initialize=re_initialize,
        game_name="gym_classic",
    )


def _individuals(policy):
    if hasattr(policy, "sample_population"):
        return policy.sample_population()
    return getattr(policy, "population", [policy])


def _rows(actor) -> list[int]:
    actor.on_episode_start(info={})
    table = np.asarray(_TABLE)
    observations = np.random.Generator(np.random.PCG64(3)).normal(size=(60, _SPEC.dim)).astype(np.float32)
    rows = []
    for obs in observations:
        action = actor(obs)
        [row] = np.flatnonzero((table == action).all(axis=1))
        rows.append(int(row))
    return rows


def test_table_marker():
    assert scored_table(np.asarray(_TABLE)) is None
    assert type(scored_table(_TABLE)) is np.ndarray
    with pytest.raises(ValueError, match="N>=2"):
        ScoredActions([[0.0]])


@pytest.mark.parametrize("policy_type", _TYPES)
def test_policy_returns_rows_of_the_table(policy_type, tmp_path):
    policy = _make(policy_type, tmp_path / "w.yaml")
    assert {row for actor in _individuals(policy) for row in _rows(actor)} == {0, 1, 2}


def test_linear_output_is_the_highest_scoring_row(tmp_path):
    weights = {f"action_{i}_weights": {n: 0.0 for n in _SPEC.names} for i in range(3)}
    for i, feature in enumerate(("f0", "f1", "f2")):
        weights[f"action_{i}_weights"][feature] = 100.0
    path = tmp_path / "w.yaml"
    path.write_text(yaml.safe_dump(weights))
    policy = _make("hill_climbing", path)
    for i in range(3):
        obs = np.zeros(_SPEC.dim, dtype=np.float32)
        obs[i] = 1.0
        np.testing.assert_array_equal(policy(obs), _TABLE[i])


@pytest.mark.parametrize("policy_type", _TYPES)
def test_saved_champion_reloads_and_acts_the_same(policy_type, tmp_path):
    path = tmp_path / "w.yaml"
    policy = _make(policy_type, path)
    actor = _individuals(policy)[0]
    if hasattr(policy, "update_distribution"):
        policy.update_distribution([float(i == 0) for i in range(6)])
    elif hasattr(policy, "evaluate_and_evolve"):
        policy.evaluate_and_evolve([float(i == 0) for i in range(6)])
    policy.save(str(path))
    assert _rows(_make(policy_type, path)) == _rows(actor)


def test_mutation_and_flat_weights_keep_the_head(tmp_path):
    policy = _make("hill_climbing", tmp_path / "w.yaml")
    assert set(_rows(policy.mutated(0.5))) <= {0, 1, 2}
    assert _rows(policy.with_flat(policy.to_flat())) == _rows(policy)
    assert policy.to_flat().size == 3 * _SPEC.dim


def _save_ordinary(policy_type, path):
    """A champion with the steer / accel / brake (or single value) head."""
    policy = _make(policy_type, path, actions=np.asarray(_TABLE))
    if hasattr(policy, "sample_population"):
        policy.sample_population()
        policy.update_distribution([float(i) for i in range(6)])
    elif hasattr(policy, "evaluate_and_evolve"):
        policy.evaluate_and_evolve([float(i) for i in range(6)])
    policy.save(str(path))


@pytest.mark.parametrize("policy_type", _TYPES)
def test_weights_without_a_head_per_action_are_refused(policy_type, tmp_path):
    path = tmp_path / "w.yaml"
    _save_ordinary(policy_type, path)
    with pytest.raises(ValueError, match="new experiment name"):
        _make(policy_type, path)


@pytest.mark.parametrize("policy_type", _TYPES)
def test_weights_for_another_number_of_actions_are_refused(policy_type, tmp_path):
    path = tmp_path / "w.yaml"
    policy = _make(policy_type, path)
    _individuals(policy)
    if hasattr(policy, "update_distribution"):
        policy.update_distribution([float(i) for i in range(6)])
    elif hasattr(policy, "evaluate_and_evolve"):
        policy.evaluate_and_evolve([float(i) for i in range(6)])
    policy.save(str(path))
    with pytest.raises(ValueError, match="new experiment name"):
        _make(policy_type, path, actions=ScoredActions(np.zeros((4, 1))))


@pytest.mark.parametrize("policy_type", ["hill_climbing", "genetic", "cmaes"])
def test_proportional_pedals_is_refused(policy_type, tmp_path):
    with pytest.raises(ValueError, match="proportional_pedals"):
        _make(policy_type, tmp_path / "w.yaml", proportional_pedals=True)


def test_genetic_run_on_cartpole_improves_through_the_score_head(tmp_path):
    pytest.importorskip("gymnasium")
    from games.gym_classic.adapter import GymClassicAdapter

    params = {"map_name": "CartPole-v1", "policy_type": "genetic", "use_env_episode_length": True}
    spec = GymClassicAdapter().build_game_spec(
        "x", str(tmp_path), str(tmp_path / "w.yaml"), str(tmp_path / "r.yaml"), params, None
    )
    policy = _make(
        "genetic",
        tmp_path / "w.yaml",
        actions=ScoredActions(spec.discrete_actions),
        spec=spec.obs_spec,
        population_size=16,
        elite_k=4,
        mutation_scale=0.3,
    )
    env = spec.make_env_fn()
    try:
        means, bests = [], []
        for _ in range(8):
            returns = []
            for individual in policy.population:
                obs, _ = env.reset(seed=0)
                total, done = 0.0, False
                while not done:
                    obs, reward, terminated, truncated, _ = env.step(individual(obs))
                    total += reward
                    done = terminated or truncated
                returns.append(total)
            means.append(np.mean(returns))
            bests.append(max(returns))
            policy.evaluate_and_evolve(returns)
    finally:
        env.close()
    assert means[-1] > 2 * means[0], means
    assert bests[-1] >= bests[0]
