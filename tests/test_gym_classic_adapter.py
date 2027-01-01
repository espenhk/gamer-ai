"""Tests for the gym_classic game adapter."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

import games.gym_classic.env as classic_env
from framework.game_adapter import GAME_ADAPTERS
from framework.policies import POLICY_REGISTRY


@pytest.fixture
def adapter():
    return GAME_ADAPTERS["gym_classic"]()


def _spec(adapter, tp, track=None, tmp_path=None):
    return adapter.build_game_spec("exp", str(tmp_path or "."), "w.yaml", "r.yaml", tp, track)


def test_registered_with_expected_identity(adapter):
    assert adapter.name == "gym_classic"
    assert adapter.config_dir == "games/gym_classic/config"


def test_experiment_dir_embeds_game_policy_and_env(adapter):
    d = adapter.experiment_dir("myrun", {"map_name": "CartPole-v1", "policy_type": "genetic"}, None)
    assert d == "experiments/gym_classic/genetic/CartPole-v1/myrun"
    assert adapter.experiment_dir_root({"map_name": "CartPole-v1", "policy_type": "genetic"}, None) == (
        "experiments/gym_classic/genetic/CartPole-v1"
    )


def test_track_override_replaces_map_name(adapter):
    d = adapter.experiment_dir("r", {"map_name": "CartPole-v1", "policy_type": "cmaes"}, "Acrobot-v1")
    assert "Acrobot-v1" in d and "CartPole" not in d
    assert adapter.track_label({}, None) == "CartPole-v1"


def test_no_probe_or_warmup_and_decorate_is_noop(adapter):
    assert adapter.build_probe({}) is None
    assert adapter.build_warmup({}) is None
    cfg = {"a": 1}
    adapter.decorate_reward_cfg(cfg, {}, None)
    assert cfg == {"a": 1}


@pytest.mark.parametrize(
    "env_id,obs_dim,n_rows",
    [("CartPole-v1", 4, 2), ("MountainCar-v0", 2, 3), ("Acrobot-v1", 6, 3), ("Pendulum-v1", 3, 5)],
)
def test_game_spec_shapes(adapter, env_id, obs_dim, n_rows):
    spec = _spec(adapter, {"map_name": env_id, "in_game_episode_s": 10.0})
    assert spec.obs_spec.dim == obs_dim
    assert spec.discrete_actions.shape == (n_rows, 1)
    assert spec.discrete_actions.dtype == np.float32
    assert len(spec.head_names) == 1
    assert spec.track == env_id
    assert spec.game_name == "gym_classic"
    assert callable(spec.make_env_fn) and callable(spec.save_results_fn)


def test_head_names_follow_action_space(adapter):
    assert _spec(adapter, {"map_name": "CartPole-v1"}).head_names == ["action"]
    assert _spec(adapter, {"map_name": "Pendulum-v1"}).head_names == ["action_0"]


def test_discrete_levels_param_sizes_the_pendulum_table(adapter):
    assert _spec(adapter, {"map_name": "Pendulum-v1", "discrete_levels": 9}).discrete_actions.shape == (9, 1)


def test_default_map_is_cartpole(adapter):
    assert _spec(adapter, {}).obs_spec.dim == 4


def test_track_override_selects_env(adapter):
    assert _spec(adapter, {"map_name": "CartPole-v1"}, track="Acrobot-v1").obs_spec.dim == 6


def test_unsupported_env_fails_at_spec_build(adapter):
    with pytest.raises(ValueError, match="Supported environments"):
        _spec(adapter, {"map_name": "Hopper-v5"})


def test_lunar_lander_without_box2d_fails_at_spec_build_with_hint(adapter):
    with patch.object(classic_env.importlib.util, "find_spec", return_value=None):
        with pytest.raises(ImportError, match=r"gymnasium\[box2d\]"):
            _spec(adapter, {"map_name": "LunarLander-v3"})


def test_make_env_fn_builds_a_working_env(adapter, tmp_path):
    spec = _spec(adapter, {"map_name": "CartPole-v1", "in_game_episode_s": 1.0}, tmp_path=tmp_path)
    env = spec.make_env_fn()
    try:
        obs, _ = env.reset(seed=0)
        assert obs.shape == (spec.obs_spec.dim,)
        assert env.action_space.shape == (len(spec.head_names),)
    finally:
        env.close()


def _episode_length(env):
    env.reset(seed=0)
    steps, truncated = 0, False
    while not truncated:
        _, _, _, truncated, _ = env.step(np.zeros(1, dtype=np.float32))
        steps += 1
    return steps


@pytest.mark.parametrize("env_id,native", [("Pendulum-v1", 200), ("MountainCar-v0", 200)])
def test_env_native_episode_length_by_default_in_the_master_config(adapter, tmp_path, env_id, native):
    import yaml

    master = yaml.safe_load(open("games/gym_classic/config/training_params.yaml"))
    assert master["use_env_episode_length"] is True
    env = _spec(adapter, {**master, "map_name": env_id}, tmp_path=tmp_path).make_env_fn()
    try:
        assert _episode_length(env) == native  # not the 500 steps of the master's in_game_episode_s: 10.0
    finally:
        env.close()


def test_explicit_episode_seconds_override_when_flag_is_off(adapter, tmp_path):
    tp = {"map_name": "Pendulum-v1", "in_game_episode_s": 1.0, "use_env_episode_length": False}
    env = _spec(adapter, tp, tmp_path=tmp_path).make_env_fn()
    try:
        assert _episode_length(env) == 50
    finally:
        env.close()


def test_max_episode_steps_beats_env_native_length(adapter, tmp_path):
    tp = {"map_name": "Pendulum-v1", "use_env_episode_length": True, "max_episode_steps": 7}
    env = _spec(adapter, tp, tmp_path=tmp_path).make_env_fn()
    try:
        assert _episode_length(env) == 7
    finally:
        env.close()


def test_max_episode_steps_param_reaches_the_env(adapter, tmp_path):
    spec = _spec(adapter, {"map_name": "Pendulum-v1", "max_episode_steps": 3}, tmp_path=tmp_path)
    env = spec.make_env_fn()
    try:
        env.reset(seed=0)
        truncated, steps = False, 0
        while not truncated:
            _, _, _, truncated, _ = env.step(np.zeros(1, dtype=np.float32))
            steps += 1
        assert steps == 3
    finally:
        env.close()


def test_building_a_spec_registers_the_policy_shells(adapter):
    _spec(adapter, {"map_name": "CartPole-v1"})
    for policy_type in ("cmaes", "neural_dqn", "reinforce", "lstm", "genetic", "hill_climbing"):
        assert policy_type in POLICY_REGISTRY


def test_policies_accept_gym_classic_game_name():
    _spec(GAME_ADAPTERS["gym_classic"](), {"map_name": "CartPole-v1"})
    # cnn / cnn_discrete need {"flat", "spatial"} dict observations; gym_classic
    # has vector observations only, so they are correctly gated (checked below).
    pixel_only = ("cnn", "cnn_discrete")
    # The registry is process-wide: leave out what other tests imported for
    # other games (the SC2 policies) or registered themselves.
    ours = ("framework.", "games.gym_classic.")
    for policy_type, cls in POLICY_REGISTRY.items():
        if not cls.__module__.startswith(ours) or policy_type in ("alphazero_mcts", *pixel_only):
            continue
        ok, hint = cls.compatible_with("gym_classic")
        assert ok, f"{policy_type} unexpectedly incompatible with gym_classic: {hint}"


def test_pixel_observation_policies_are_gated_off():
    _spec(GAME_ADAPTERS["gym_classic"](), {"map_name": "CartPole-v1"})
    for policy_type in ("cnn", "cnn_discrete"):
        ok, hint = POLICY_REGISTRY[policy_type].compatible_with("gym_classic")
        assert ok is False and "dict observations" in hint


def test_alphazero_is_gated_off():
    from framework.alphazero import AlphaZeroMCTSPolicy

    ok, hint = AlphaZeroMCTSPolicy.compatible_with("gym_classic")
    assert ok is False and "clone" in hint.lower()
