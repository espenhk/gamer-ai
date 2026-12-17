"""Tests for the gym_classic observation specs and env-spec table."""

from __future__ import annotations

import numpy as np
import pytest

from games.gym_classic.env_specs import CLASSIC_ENV_SPECS, SUPPORTED_ENV_IDS, resolve_env_spec
from games.gym_classic.obs_spec import OBS_SPECS, build_obs_spec

EXPECTED_DIMS = {
    "CartPole-v1": 4,
    "MountainCar-v0": 2,
    "Acrobot-v1": 6,
    "Pendulum-v1": 3,
    "LunarLander-v3": 8,
}


@pytest.mark.parametrize("env_id,dim", EXPECTED_DIMS.items())
def test_spec_dimensions(env_id, dim):
    spec = build_obs_spec(env_id)
    assert spec.dim == dim
    assert len(spec.names) == len(set(spec.names)) == dim
    assert spec.scales.dtype == np.float32
    assert (spec.scales > 0).all()
    assert all(d.description for d in spec.dims)


def test_cartpole_feature_names_are_documented_order():
    assert build_obs_spec("CartPole-v1").names == [
        "cart_position",
        "cart_velocity",
        "pole_angle",
        "pole_angular_velocity",
    ]


def test_supported_ids_cover_every_table_entry():
    assert {resolve_env_spec(i).base_name for i in SUPPORTED_ENV_IDS} == set(CLASSIC_ENV_SPECS)
    assert set(OBS_SPECS) == set(CLASSIC_ENV_SPECS)


@pytest.mark.parametrize("env_id", ["CartPole-v0", "LunarLander-v2", "MountainCar-v0"])
def test_other_versions_of_known_envs_resolve(env_id):
    assert resolve_env_spec(env_id).base_name == env_id.split("-")[0]


@pytest.mark.parametrize("bad", ["", "Hopper-v5", "CartPole", "CartPole-v", "ALE/Pong-v5", "cartpole-v1"])
def test_unsupported_ids_raise_with_supported_list(bad):
    with pytest.raises(ValueError, match="CartPole-v1"):
        resolve_env_spec(bad)


@pytest.mark.parametrize("env_id", ["CartPole-v1", "MountainCar-v0", "Acrobot-v1", "Pendulum-v1", "LunarLander-v3"])
def test_spec_matches_real_gymnasium_spaces(env_id):
    """Guards the hand-written tables against a Gymnasium release changing an env."""
    gym = pytest.importorskip("gymnasium")
    if resolve_env_spec(env_id).requires_box2d:
        pytest.importorskip("Box2D")
    env = gym.make(env_id)
    try:
        spec = resolve_env_spec(env_id)
        assert env.observation_space.shape == (build_obs_spec(env_id).dim,)
        assert type(env.action_space) is type(spec.action_space)
        if hasattr(spec.action_space, "n"):
            assert env.action_space.n == spec.action_space.n
        else:
            np.testing.assert_allclose(env.action_space.low, spec.action_space.low)
            np.testing.assert_allclose(env.action_space.high, spec.action_space.high)
        assert env.spec.reward_threshold == spec.reward_threshold
    finally:
        env.close()
