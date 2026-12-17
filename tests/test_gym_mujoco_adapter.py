"""Tests for the gym_mujoco game adapter and its policy-compatibility gate."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

import games.gym_mujoco.env as mujoco_env
from framework.game_adapter import GAME_ADAPTERS
from framework.policies import POLICY_REGISTRY
from games.gym_mujoco.policies import SUPPORTED_POLICY_TYPES

#: policy types that follow the steer/accel/brake head convention and so cannot drive k > 1 continuous joints
GATED = ("hill_climbing", "neural_net", "genetic", "cmaes", "lstm")
#: pick rows of the game's discrete_actions table, so they are not gated (README: table-based tier)
TABLE_BASED = ("neural_dqn", "reinforce", "qr_dqn", "epsilon_greedy", "ucb_q")


@pytest.fixture
def adapter():
    return GAME_ADAPTERS["gym_mujoco"]()


def _spec(adapter, tp, track=None, tmp_path=None):
    return adapter.build_game_spec("exp", str(tmp_path or "."), "w.yaml", "r.yaml", tp, track)


def test_registered_with_expected_identity(adapter):
    assert adapter.name == "gym_mujoco"
    assert adapter.config_dir == "games/gym_mujoco/config"


def test_experiment_dir_embeds_game_policy_and_env(adapter):
    d = adapter.experiment_dir("myrun", {"map_name": "Hopper-v5", "policy_type": "sac"}, None)
    assert d == "experiments/gym_mujoco/sac/Hopper-v5/myrun"
    assert adapter.experiment_dir_root({"map_name": "Hopper-v5", "policy_type": "sac"}, None) == (
        "experiments/gym_mujoco/sac/Hopper-v5"
    )


def test_track_override_replaces_map_name(adapter):
    d = adapter.experiment_dir("r", {"map_name": "Hopper-v5", "policy_type": "ppo"}, "Ant-v5")
    assert "Ant-v5" in d and "Hopper" not in d
    assert adapter.track_label({}, None) == "Hopper-v5"


def test_no_probe_or_warmup_and_decorate_is_noop(adapter):
    assert adapter.build_probe({}) is None
    assert adapter.build_warmup({}) is None
    cfg = {"a": 1}
    adapter.decorate_reward_cfg(cfg, {}, None)
    assert cfg == {"a": 1}


@pytest.mark.parametrize(
    "env_id,obs_dim,n_heads",
    [
        ("Hopper-v5", 11, 3),
        ("HalfCheetah-v5", 17, 6),
        ("Walker2d-v5", 17, 6),
        ("Ant-v5", 105, 8),
        ("Humanoid-v5", 348, 17),
    ],
)
def test_game_spec_shapes(adapter, env_id, obs_dim, n_heads):
    spec = _spec(adapter, {"map_name": env_id})
    assert spec.obs_spec.dim == obs_dim
    assert len(spec.head_names) == n_heads
    assert spec.discrete_actions.shape[1] == n_heads
    assert spec.discrete_actions.dtype == np.float32
    assert spec.track == env_id
    assert spec.game_name == "gym_mujoco"
    assert callable(spec.make_env_fn) and callable(spec.save_results_fn)


def test_discrete_table_is_full_grid_when_small_else_axis_aligned(adapter):
    assert _spec(adapter, {"map_name": "Hopper-v5"}).discrete_actions.shape == (27, 3)  # 3 levels ** 3
    assert _spec(adapter, {"map_name": "Ant-v5"}).discrete_actions.shape == (17, 8)  # 3 ** 8 > 4096 -> 2k + 1


def test_default_map_is_hopper(adapter):
    assert _spec(adapter, {}).obs_spec.dim == 11


def test_track_override_selects_env(adapter):
    assert _spec(adapter, {"map_name": "Hopper-v5"}, track="Ant-v5").obs_spec.dim == 105


def test_unsupported_env_fails_at_spec_build(adapter):
    with pytest.raises(ValueError, match="Supported environments"):
        _spec(adapter, {"map_name": "CartPole-v1"})


def test_missing_mujoco_fails_at_spec_build_with_hint(adapter):
    with patch.object(mujoco_env.importlib.util, "find_spec", return_value=None):
        with pytest.raises(ImportError, match=r"gymnasium\[mujoco\]"):
            _spec(adapter, {"map_name": "Hopper-v5"})


def test_use_env_episode_length_ignores_in_game_episode_s(adapter, tmp_path):
    pytest.importorskip("mujoco")
    from unittest.mock import patch as _patch

    import framework.gym_support as gs

    for flag, expected in ((True, 1000), (False, 100), (None, 100)):
        tp = {"map_name": "Hopper-v5", "in_game_episode_s": 2.0}
        if flag is not None:
            tp["use_env_episode_length"] = flag
        env_spec = _spec(adapter, tp, tmp_path=tmp_path)
        with _patch.object(gs.gym, "make", wraps=gs.gym.make) as make:
            env_spec.make_env_fn().close()
        assert make.call_args.kwargs["max_episode_steps"] == expected
    tp = {"map_name": "Hopper-v5", "use_env_episode_length": True, "max_episode_steps": 7}
    with _patch.object(gs.gym, "make", wraps=gs.gym.make) as make:
        _spec(adapter, tp, tmp_path=tmp_path).make_env_fn().close()
    assert make.call_args.kwargs["max_episode_steps"] == 7


def test_make_env_fn_builds_a_working_env(adapter, tmp_path):
    pytest.importorskip("mujoco")
    spec = _spec(adapter, {"map_name": "Hopper-v5", "max_episode_steps": 5}, tmp_path=tmp_path)
    env = spec.make_env_fn()
    try:
        obs, _ = env.reset(seed=0)
        assert obs.shape == (spec.obs_spec.dim,)
        assert env.action_space.shape == (len(spec.head_names),)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Policy compatibility gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("policy_type", GATED)
def test_steer_accel_brake_policies_are_gated_off_with_a_pointer_to_sb3(adapter, policy_type):
    _spec(adapter, {})  # registers the gate and the policy shells
    ok, hint = POLICY_REGISTRY[policy_type].compatible_with("gym_mujoco")
    assert ok is False
    assert "gym_mujoco" in hint and "thresholded to binary" in hint
    assert any(alt in hint for alt in SUPPORTED_POLICY_TYPES)


@pytest.mark.parametrize("policy_type", TABLE_BASED)
def test_table_based_policies_are_not_gated(adapter, policy_type):
    _spec(adapter, {})
    ok, hint = POLICY_REGISTRY[policy_type].compatible_with("gym_mujoco")
    assert ok, f"{policy_type} picks discrete_actions rows and must not be gated: {hint}"


def test_table_sizes_documented_in_readme(adapter):
    rows = {
        e: _spec(adapter, {"map_name": e}).discrete_actions.shape[0]
        for e in ("Hopper-v5", "HalfCheetah-v5", "Walker2d-v5", "Ant-v5", "Humanoid-v5")
    }
    assert rows == {"Hopper-v5": 27, "HalfCheetah-v5": 729, "Walker2d-v5": 729, "Ant-v5": 17, "Humanoid-v5": 35}


@pytest.mark.parametrize("policy_type", SUPPORTED_POLICY_TYPES)
def test_sb3_continuous_control_policies_are_accepted(adapter, policy_type):
    _spec(adapter, {})
    ok, hint = POLICY_REGISTRY[policy_type].compatible_with("gym_mujoco")
    assert ok, f"{policy_type} unexpectedly incompatible with gym_mujoco: {hint}"


def test_gate_does_not_leak_to_other_games(adapter):
    _spec(adapter, {})
    for game in ("gym_classic", "tmnf", "car_racing"):
        ok, _ = POLICY_REGISTRY["hill_climbing"].compatible_with(game)
        assert ok, f"hill_climbing must stay compatible with {game}"


def test_train_rl_preflight_rejects_a_gated_policy(adapter):
    from framework.training import _assert_policy_compatible

    _spec(adapter, {})
    with pytest.raises(ValueError, match="not compatible with game='gym_mujoco'"):
        _assert_policy_compatible(POLICY_REGISTRY["genetic"], "genetic", "gym_mujoco")


def test_alphazero_is_gated_off():
    from framework.alphazero import AlphaZeroMCTSPolicy

    ok, hint = AlphaZeroMCTSPolicy.compatible_with("gym_mujoco")
    assert ok is False and "clone" in hint.lower()


def test_registry_only_argument_restricts_the_gate_and_default_gates_everything():
    from framework import policies as P

    try:
        P.register_continuous_action_incompatible("zz_game", {"a": "x"}, only={"a"})
        assert P.check_continuous_action_compatible("zz_game", "a")[0] is False
        assert P.check_continuous_action_compatible("zz_game", "b") == (True, None)
        P.register_continuous_action_incompatible("zz_game", {"a": "x"})  # re-register without `only`
        assert P.check_continuous_action_compatible("zz_game", "b")[0] is False
    finally:
        P._CONTINUOUS_ACTION_INCOMPATIBLE_GAMES.pop("zz_game", None)
        P._CONTINUOUS_ACTION_ONLY.pop("zz_game", None)
