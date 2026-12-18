"""Tests for the gym_mujoco env factory.

The first half drives ``GymnasiumEnv`` through ``make_env`` against a patched
``gymnasium.make`` (a mocked env step, no simulator).  The second half runs the
real MuJoCo envs and skips when the ``mujoco`` package is not installed.
"""

from __future__ import annotations

import importlib.util
from unittest.mock import patch

import numpy as np
import pytest

import framework.gym_support as gs
import games.gym_mujoco.env as mujoco_env
from games.gym_mujoco.env import STEPS_PER_SECOND, check_dependencies, make_env
from games.gym_mujoco.env_specs import resolve_env_spec
from games.gym_mujoco.obs_spec import build_obs_spec

_HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None


class _ScriptedInner:
    """Replays a fixed list of (reward, terminated, truncated) step outcomes."""

    def __init__(self, obs_dim, script):
        self.obs_dim = obs_dim
        self.script = list(script)
        self.t = 0
        self.actions = []
        self._max_episode_steps = 0
        self.env = None

    def reset(self, *, seed=None, options=None):
        self.t = 0
        return np.zeros(self.obs_dim, dtype=np.float32), {}

    def step(self, action):
        reward, terminated, truncated = self.script[self.t]
        self.t += 1
        self.actions.append(action)
        return np.full(self.obs_dim, self.t, dtype=np.float32), reward, terminated, truncated, {}

    def close(self):
        pass


def _env_with_script(tmp_path, env_id, script, **kwargs):
    inner = _ScriptedInner(build_obs_spec(env_id).dim, script)
    with patch.object(gs.gym, "make", return_value=inner) as make:
        env = make_env(tmp_path, map_name=env_id, **kwargs)
    return env, inner, make


class TestMockedStep:
    def test_hopper_step_rescales_every_action_head_and_reports_crash(self, tmp_path):
        env, inner, make = _env_with_script(tmp_path, "Hopper-v5", [(1.5, False, False), (-0.5, True, False)])
        make.assert_called_once()
        assert make.call_args.args == ("Hopper-v5",)
        assert make.call_args.kwargs["max_episode_steps"] == int(20.0 * STEPS_PER_SECOND) == 1000

        obs, _ = env.reset()
        assert obs.shape == (11,)
        assert env.action_space.shape == (3,)
        _, r1, te1, tr1, info1 = env.step(np.array([0.25, -0.5, 1.0], dtype=np.float32))
        _, r2, te2, tr2, info2 = env.step(np.array([0.0, 0.0, 0.0], dtype=np.float32))
        # Each of the three heads is independently continuous (the point of this game).
        np.testing.assert_allclose(inner.actions[0], [0.25, -0.5, 1.0])
        assert (r1, te1, tr1) == (1.5, False, False)
        assert info1["termination_reason"] is None
        assert te2 and not tr2 and info2["termination_reason"] == "crash"  # `terminated` = fell
        assert "action_index" not in info2  # Box actions: no discrete bookkeeping

    def test_humanoid_actions_are_rescaled_onto_the_0_4_bound(self, tmp_path):
        env, inner, _ = _env_with_script(tmp_path, "Humanoid-v5", [(1.0, False, False)])
        env.reset()
        env.step(np.linspace(-1.0, 1.0, 17, dtype=np.float32))
        np.testing.assert_allclose(inner.actions[0], np.linspace(-0.4, 0.4, 17), atol=1e-6)

    def test_head_names_are_the_actuator_names(self, tmp_path):
        env, _, _ = _env_with_script(tmp_path, "HalfCheetah-v5", [])
        assert env.codec.head_names == [
            "bthigh_torque",
            "bshin_torque",
            "bfoot_torque",
            "fthigh_torque",
            "fshin_torque",
            "ffoot_torque",
        ]

    def test_truncation_is_timeout_and_crash_penalty_only_on_fall(self, tmp_path):
        (tmp_path / "reward_config.yaml").write_text("crash_penalty: -100.0\nfinish_bonus: 50.0\n")
        env, _, _ = _env_with_script(tmp_path, "HalfCheetah-v5", [(2.0, False, True)])
        env.reset()
        _, reward, terminated, truncated, info = env.step(np.zeros(6, dtype=np.float32))
        assert truncated and not terminated
        assert info["termination_reason"] == "timeout"
        assert reward == 2.0

    def test_fall_gets_crash_penalty(self, tmp_path):
        (tmp_path / "reward_config.yaml").write_text("crash_penalty: -100.0\n")
        env, _, _ = _env_with_script(tmp_path, "Walker2d-v5", [(1.0, True, False)])
        env.reset()
        _, reward, _, _, _ = env.step(np.zeros(6, dtype=np.float32))
        assert reward == pytest.approx(-99.0)

    def test_step_cap_precedence(self, tmp_path):
        _, _, make = _env_with_script(tmp_path, "Hopper-v5", [], max_episode_time_s=2.0)
        assert make.call_args.kwargs["max_episode_steps"] == 100
        _, _, make = _env_with_script(tmp_path, "Hopper-v5", [], max_episode_time_s=2.0, max_episode_steps=37)
        assert make.call_args.kwargs["max_episode_steps"] == 37

    def test_time_scaling_is_disabled(self, tmp_path):
        env, _, _ = _env_with_script(tmp_path, "Hopper-v5", [])
        assert env.get_episode_time_limit() is None

    def test_reward_config_is_read_from_experiment_dir(self, tmp_path):
        (tmp_path / "reward_config.yaml").write_text("native_reward_scale: 0.5\nstep_penalty: -1.0\n")
        env, _, _ = _env_with_script(tmp_path, "Hopper-v5", [(2.0, False, False)])
        env.reset()
        _, reward, _, _, _ = env.step(np.zeros(3, dtype=np.float32))
        assert reward == pytest.approx(0.0)  # 2.0 * 0.5 - 1.0

    def test_wrong_observation_length_is_rejected(self, tmp_path):
        env, inner, _ = _env_with_script(tmp_path, "Hopper-v5", [(0.0, False, False)])
        inner.obs_dim = 27  # e.g. an older Gymnasium layout
        with pytest.raises(ValueError, match="27-dim observation"):
            env.reset()

    def test_unsupported_map_name_fails_before_gym_make(self, tmp_path):
        with patch.object(gs.gym, "make") as make:
            with pytest.raises(ValueError, match="Supported environments"):
                make_env(tmp_path, map_name="CartPole-v1")
        make.assert_not_called()


class TestMujocoAvailability:
    def test_missing_mujoco_raises_actionable_import_error(self):
        spec = resolve_env_spec("Hopper-v5")
        with patch.object(mujoco_env.importlib.util, "find_spec", return_value=None):
            with pytest.raises(ImportError, match=r"gymnasium\[mujoco\]"):
                check_dependencies(spec, "Hopper-v5")

    def test_make_env_surfaces_the_error_before_building(self, tmp_path):
        with (
            patch.object(mujoco_env.importlib.util, "find_spec", return_value=None),
            patch.object(gs.gym, "make") as make,
        ):
            with pytest.raises(ImportError, match="MuJoCo"):
                make_env(tmp_path, map_name="Ant-v5")
        make.assert_not_called()


# ---------------------------------------------------------------------------
# Real MuJoCo envs
# ---------------------------------------------------------------------------

needs_mujoco = pytest.mark.skipif(not _HAS_MUJOCO, reason="mujoco not installed")


@needs_mujoco
@pytest.mark.parametrize("env_id", ["Hopper-v5", "HalfCheetah-v5", "Walker2d-v5", "Ant-v5", "Humanoid-v5"])
def test_real_env_reset_and_step_match_obs_spec(tmp_path, env_id):
    env = make_env(tmp_path, map_name=env_id, max_episode_steps=20)
    try:
        dim = build_obs_spec(env_id).dim
        n_heads = len(env.codec.head_names)
        obs, _ = env.reset(seed=0)
        assert obs.shape == (dim,) and obs.dtype == np.float32
        rng = np.random.default_rng(0)
        for _ in range(5):
            obs, reward, _, _, info = env.step(rng.uniform(-1, 1, n_heads).astype(np.float32))
            assert obs.shape == (dim,) and np.isfinite(obs).all()
            assert np.isfinite(reward)
            assert "native_reward" in info
    finally:
        env.close()


@needs_mujoco
def test_real_hopper_falls_when_unactuated_and_resets(tmp_path):
    env = make_env(tmp_path, map_name="Hopper-v5")
    try:
        env.reset(seed=0)
        info = {}
        for _ in range(1000):
            _, _, terminated, truncated, info = env.step(np.zeros(3, dtype=np.float32))
            if terminated or truncated:
                break
        assert info["termination_reason"] == "crash"
        obs, _ = env.reset(seed=0)
        assert obs.shape == (11,)
    finally:
        env.close()


@needs_mujoco
def test_real_half_cheetah_never_terminates_and_times_out(tmp_path):
    env = make_env(tmp_path, map_name="HalfCheetah-v5", max_episode_steps=15)
    try:
        env.reset(seed=0)
        steps, info = 0, {}
        terminated = truncated = False
        while not (terminated or truncated):
            _, _, terminated, truncated, info = env.step(np.zeros(6, dtype=np.float32))
            steps += 1
        assert steps == 15 and truncated and not terminated
        assert info["termination_reason"] == "timeout"
    finally:
        env.close()


@needs_mujoco
def test_real_env_action_heads_are_independent(tmp_path):
    """Driving one joint must change the state differently from driving another (no head is dropped)."""
    env = make_env(tmp_path, map_name="HalfCheetah-v5", max_episode_steps=10)
    try:
        finals = []
        for head in (0, 5):
            env.reset(seed=1)
            action = np.zeros(6, dtype=np.float32)
            action[head] = 1.0
            for _ in range(5):
                obs, *_ = env.step(action)
            finals.append(obs)
        assert not np.allclose(finals[0], finals[1])
    finally:
        env.close()


@needs_mujoco
def test_real_env_seed_makes_reset_deterministic(tmp_path):
    env = make_env(tmp_path, map_name="Hopper-v5")
    try:
        a, _ = env.reset(seed=123)
        b, _ = env.reset(seed=123)
        np.testing.assert_array_equal(a, b)
    finally:
        env.close()


@needs_mujoco
def test_mujoco_warnings_go_to_logging_not_a_log_file(tmp_path, monkeypatch, caplog):
    import logging

    import mujoco

    monkeypatch.chdir(tmp_path)
    mujoco_env._logged_warnings.clear()
    mujoco_env._route_mujoco_warnings()
    try:
        with caplog.at_level(logging.WARNING, logger=mujoco_env.logger.name):
            env = make_env(
                tmp_path, map_name="HalfCheetah-v5", max_episode_steps=2
            )  # compiler emits a deprecation warning
            env.close()
        assert not (tmp_path / "MUJOCO_LOG.TXT").exists()
        assert len(mujoco_env._logged_warnings) <= mujoco_env._MAX_LOGGED_WARNINGS
    finally:
        mujoco.set_mju_user_warning(None)
