"""Tests for the gym_mujoco observation specs and env-spec table."""

from __future__ import annotations

import numpy as np
import pytest

from games.gym_mujoco.env_specs import MUJOCO_ENV_SPECS, SUPPORTED_ENV_IDS, resolve_env_spec
from games.gym_mujoco.obs_spec import OBS_SPECS, build_obs_spec

EXPECTED_DIMS = {
    "Hopper-v5": 11,
    "HalfCheetah-v5": 17,
    "Walker2d-v5": 17,
    "Ant-v5": 105,
    "Humanoid-v5": 348,
}
EXPECTED_ACTION_DIMS = {"Hopper-v5": 3, "HalfCheetah-v5": 6, "Walker2d-v5": 6, "Ant-v5": 8, "Humanoid-v5": 17}


@pytest.mark.parametrize("env_id,dim", EXPECTED_DIMS.items())
def test_spec_dimensions(env_id, dim):
    spec = build_obs_spec(env_id)
    assert spec.dim == dim
    assert len(spec.names) == len(set(spec.names)) == dim
    assert spec.scales.dtype == np.float32
    assert (spec.scales > 0).all()
    assert all(d.description for d in spec.dims)


@pytest.mark.parametrize("env_id", EXPECTED_DIMS)
def test_features_are_meaningfully_named_not_generic(env_id):
    names = build_obs_spec(env_id).names
    assert not any(n.startswith("obs_") for n in names)


def test_hopper_feature_names_follow_gymnasium_layout():
    assert build_obs_spec("Hopper-v5").names == [
        "torso_z",
        "torso_angle",
        "thigh_angle",
        "leg_angle",
        "foot_angle",
        "torso_vx",
        "torso_vz",
        "torso_angular_vel",
        "thigh_angular_vel",
        "leg_angular_vel",
        "foot_angular_vel",
    ]


def test_ant_and_humanoid_blocks_are_laid_out_in_gymnasium_order():
    # Ant-v5: qpos[2:] (13) | qvel (14) | cfrc_ext[1:] (13 bodies x 6)
    ant = build_obs_spec("Ant-v5").names
    assert ant[0] == "torso_z" and ant[1:5] == [f"torso_quat_{c}" for c in "wxyz"]
    assert ant[5] == "hip_1_angle" and ant[12] == "ankle_4_angle"
    assert ant[13:16] == ["torso_vx", "torso_vy", "torso_vz"]
    assert ant[19] == "hip_1_angular_vel" and ant[26] == "ankle_4_angular_vel"
    assert ant[27] == "torso_cfrc_fx" and len(ant) - 27 == 78
    # Humanoid-v5: qpos[2:] (22) | qvel (23) | cinert (130) | cvel (78) | qfrc_actuator (17) | cfrc_ext (78)
    hum = build_obs_spec("Humanoid-v5").names
    assert hum[0] == "torso_z" and hum[22:25] == ["torso_vx", "torso_vy", "torso_vz"]
    assert hum[45] == "torso_cinert_ixx" and hum[175] == "torso_cvel_wx"
    assert hum[253] == "abdomen_z_actuator_force" and hum[270] == "torso_cfrc_fx"


def test_unbounded_dims_get_deliberate_scales_not_the_default_one():
    # obs_spec_from_box_space would default unbounded dims to 1.0; the tables must override that for velocities.
    hopper = build_obs_spec("Hopper-v5")
    assert hopper.scales[hopper.names.index("torso_vx")] == 3.0
    assert hopper.scales[hopper.names.index("leg_angular_vel")] == 10.0
    cheetah = build_obs_spec("HalfCheetah-v5")
    assert cheetah.scales[cheetah.names.index("fshin_angular_vel")] == 20.0


def test_supported_ids_cover_every_table_entry():
    assert {resolve_env_spec(i).base_name for i in SUPPORTED_ENV_IDS} == set(MUJOCO_ENV_SPECS)
    assert set(OBS_SPECS) == set(MUJOCO_ENV_SPECS)


@pytest.mark.parametrize("env_id", ["Hopper-v4", "Ant-v3", "Humanoid-v5"])
def test_other_versions_of_known_envs_resolve(env_id):
    assert resolve_env_spec(env_id).base_name == env_id.split("-")[0]


@pytest.mark.parametrize("bad", ["", "CartPole-v1", "Hopper", "Hopper-v", "ALE/Pong-v5", "hopper-v5"])
def test_unsupported_ids_raise_with_supported_list(bad):
    with pytest.raises(ValueError, match="Hopper-v5"):
        resolve_env_spec(bad)


@pytest.mark.parametrize("env_id", EXPECTED_ACTION_DIMS)
def test_action_names_match_action_space(env_id):
    spec = resolve_env_spec(env_id)
    assert len(spec.action_names) == len(set(spec.action_names)) == EXPECTED_ACTION_DIMS[env_id]
    assert spec.action_space.shape == (EXPECTED_ACTION_DIMS[env_id],)


@pytest.mark.parametrize("env_id", list(EXPECTED_DIMS))
def test_spec_matches_real_gymnasium_spaces(env_id):
    """Guards the hand-written tables against a Gymnasium release changing an env."""
    gym = pytest.importorskip("gymnasium")
    pytest.importorskip("mujoco")
    env = gym.make(env_id)
    try:
        spec = resolve_env_spec(env_id)
        assert env.observation_space.shape == (build_obs_spec(env_id).dim,)
        np.testing.assert_allclose(env.action_space.low, spec.action_space.low)
        np.testing.assert_allclose(env.action_space.high, spec.action_space.high)
        assert env.spec.reward_threshold == spec.reward_threshold
        assert env.spec.max_episode_steps == int(spec.default_episode_s * 50)
    finally:
        env.close()
