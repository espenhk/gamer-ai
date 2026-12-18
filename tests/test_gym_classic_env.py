"""Tests for the gym_classic env factory.

The first half drives ``GymnasiumEnv`` through ``make_env`` against a patched
``gymnasium.make`` (a mocked env step, no simulator).  The second half runs the
real pure-Python classic-control envs, which need nothing beyond gymnasium.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

import framework.gym_support as gs
import games.gym_classic.env as classic_env
from games.gym_classic.env import STEPS_PER_SECOND, check_dependencies, make_env
from games.gym_classic.env_specs import resolve_env_spec
from games.gym_classic.obs_spec import build_obs_spec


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
    def test_cartpole_step_maps_action_and_reports_crash(self, tmp_path):
        env, inner, make = _env_with_script(tmp_path, "CartPole-v1", [(1.0, False, False), (1.0, True, False)])
        make.assert_called_once()
        assert make.call_args.args == ("CartPole-v1",)
        assert make.call_args.kwargs["max_episode_steps"] == int(10.0 * STEPS_PER_SECOND)

        obs, _ = env.reset()
        assert obs.shape == (4,)
        _, r1, te1, tr1, info1 = env.step(np.array([1.0], dtype=np.float32))
        _, r2, te2, tr2, info2 = env.step(np.array([-1.0], dtype=np.float32))
        assert inner.actions == [1, 0]
        assert (r1, te1, tr1) == (1.0, False, False)
        assert info1["termination_reason"] is None
        assert te2 and not tr2
        assert info2["termination_reason"] == "crash"  # CartPole `terminated` = failure
        assert info2["episode_action_counts"] == {1: 1, 0: 1}

    def test_mountain_car_terminated_is_finish_and_gets_bonus(self, tmp_path):
        (tmp_path / "reward_config.yaml").write_text("finish_bonus: 100.0\n")
        env, _, _ = _env_with_script(tmp_path, "MountainCar-v0", [(-1.0, True, False)])
        env.reset()
        _, reward, terminated, _, info = env.step(np.array([1.0], dtype=np.float32))
        assert terminated and info["termination_reason"] == "finish"
        assert reward == pytest.approx(99.0)

    def test_truncation_is_timeout_without_bonus(self, tmp_path):
        (tmp_path / "reward_config.yaml").write_text("finish_bonus: 100.0\ncrash_penalty: -100.0\n")
        env, _, _ = _env_with_script(tmp_path, "Acrobot-v1", [(-1.0, False, True)])
        env.reset()
        _, reward, terminated, truncated, info = env.step(np.array([0.0], dtype=np.float32))
        assert truncated and not terminated
        assert info["termination_reason"] == "timeout"
        assert reward == -1.0

    @pytest.mark.parametrize("final_reward,expected", [(100.0, "finish"), (-100.0, "crash")])
    def test_lunar_lander_terminal_reward_sign_decides_outcome(self, tmp_path, final_reward, expected):
        with patch.object(classic_env, "check_dependencies"):
            env, _, _ = _env_with_script(tmp_path, "LunarLander-v3", [(final_reward, True, False)])
        env.reset()
        _, _, _, _, info = env.step(np.array([0.0], dtype=np.float32))
        assert info["termination_reason"] == expected

    def test_pendulum_box_action_is_rescaled_and_never_finishes(self, tmp_path):
        env, inner, _ = _env_with_script(tmp_path, "Pendulum-v1", [(-3.0, False, False), (-3.0, False, True)])
        env.reset()
        _, _, _, _, info = env.step(np.array([1.0], dtype=np.float32))
        np.testing.assert_allclose(inner.actions[0], [2.0])  # torque bound of Pendulum
        assert info["termination_reason"] is None and "action_index" not in info
        _, _, _, _, info = env.step(np.array([-1.0], dtype=np.float32))
        np.testing.assert_allclose(inner.actions[1], [-2.0])
        assert info["termination_reason"] == "timeout"

    def test_step_cap_precedence(self, tmp_path):
        _, _, make = _env_with_script(tmp_path, "CartPole-v1", [], max_episode_time_s=2.0)
        assert make.call_args.kwargs["max_episode_steps"] == 100
        _, _, make = _env_with_script(tmp_path, "CartPole-v1", [], max_episode_time_s=2.0, max_episode_steps=37)
        assert make.call_args.kwargs["max_episode_steps"] == 37
        _, _, make = _env_with_script(tmp_path, "MountainCar-v0", [])
        assert make.call_args.kwargs["max_episode_steps"] == 200  # Gymnasium's own MountainCar limit

    def test_time_scaling_is_disabled(self, tmp_path):
        env, _, _ = _env_with_script(tmp_path, "MountainCar-v0", [])
        assert env.get_episode_time_limit() is None

    def test_reward_config_is_read_from_experiment_dir(self, tmp_path):
        (tmp_path / "reward_config.yaml").write_text("native_reward_scale: 0.5\nstep_penalty: -1.0\n")
        env, _, _ = _env_with_script(tmp_path, "CartPole-v1", [(2.0, False, False)])
        env.reset()
        _, reward, _, _, _ = env.step(np.array([0.0], dtype=np.float32))
        assert reward == pytest.approx(0.0)  # 2.0 * 0.5 - 1.0

    def test_discrete_levels_only_affect_box_envs(self, tmp_path):
        env, _, _ = _env_with_script(tmp_path, "Pendulum-v1", [], discrete_levels=7)
        assert env.codec.discrete_actions.shape == (7, 1)
        env, _, _ = _env_with_script(tmp_path, "CartPole-v1", [], discrete_levels=7)
        assert env.codec.discrete_actions.shape == (2, 1)

    def test_unsupported_map_name_fails_before_gym_make(self, tmp_path):
        with patch.object(gs.gym, "make") as make:
            with pytest.raises(ValueError, match="Supported environments"):
                make_env(tmp_path, map_name="Hopper-v5")
        make.assert_not_called()


class TestBox2DAvailability:
    def test_missing_box2d_raises_actionable_import_error(self):
        spec = resolve_env_spec("LunarLander-v3")
        with patch.object(classic_env.importlib.util, "find_spec", return_value=None):
            with pytest.raises(ImportError, match=r"gymnasium\[box2d\]"):
                check_dependencies(spec, "LunarLander-v3")

    def test_make_env_surfaces_the_error_before_building(self, tmp_path):
        with (
            patch.object(classic_env.importlib.util, "find_spec", return_value=None),
            patch.object(gs.gym, "make") as make,
        ):
            with pytest.raises(ImportError, match="Box2D"):
                make_env(tmp_path, map_name="LunarLander-v3")
        make.assert_not_called()

    def test_classic_control_envs_never_need_box2d(self):
        with patch.object(classic_env.importlib.util, "find_spec", return_value=None):
            for env_id in ("CartPole-v1", "MountainCar-v0", "Acrobot-v1", "Pendulum-v1"):
                check_dependencies(resolve_env_spec(env_id), env_id)  # no raise


# ---------------------------------------------------------------------------
# Real classic-control envs (pure Python, no extras)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("env_id", ["CartPole-v1", "MountainCar-v0", "Acrobot-v1", "Pendulum-v1"])
def test_real_env_reset_and_step_match_obs_spec(tmp_path, env_id):
    env = make_env(tmp_path, map_name=env_id)
    try:
        dim = build_obs_spec(env_id).dim
        obs, _ = env.reset(seed=0)
        assert obs.shape == (dim,) and obs.dtype == np.float32
        for value in (-1.0, 0.0, 1.0):
            obs, reward, terminated, truncated, info = env.step(np.array([value], dtype=np.float32))
            assert obs.shape == (dim,) and np.isfinite(obs).all()
            assert np.isfinite(reward)
            assert "native_reward" in info
    finally:
        env.close()


def test_real_cartpole_runs_to_a_crash_and_resets(tmp_path):
    env = make_env(tmp_path, map_name="CartPole-v1")
    try:
        env.reset(seed=0)
        info = {}
        for _ in range(500):
            _, _, terminated, truncated, info = env.step(np.array([1.0], dtype=np.float32))  # always push right
            if terminated or truncated:
                break
        assert info["termination_reason"] == "crash"
        assert sum(info["episode_action_counts"].values()) == info["episode_action_counts"][1]
        obs, _ = env.reset(seed=0)
        assert obs.shape == (4,)
    finally:
        env.close()


def test_real_env_respects_step_cap(tmp_path):
    env = make_env(tmp_path, map_name="Pendulum-v1", max_episode_steps=5)
    try:
        env.reset(seed=0)
        steps, truncated = 0, False
        while not truncated:
            _, _, _, truncated, info = env.step(np.array([0.0], dtype=np.float32))
            steps += 1
        assert steps == 5 and info["termination_reason"] == "timeout"
    finally:
        env.close()


def test_real_env_seed_makes_reset_deterministic(tmp_path):
    env = make_env(tmp_path, map_name="CartPole-v1")
    try:
        a, _ = env.reset(seed=123)
        b, _ = env.reset(seed=123)
        np.testing.assert_array_equal(a, b)
    finally:
        env.close()


def test_real_lunar_lander_when_box2d_installed(tmp_path):
    pytest.importorskip("Box2D")
    env = make_env(tmp_path, map_name="LunarLander-v3", max_episode_steps=20)
    try:
        obs, _ = env.reset(seed=0)
        assert obs.shape == (8,)
        obs, _, _, _, info = env.step(np.array([1.0], dtype=np.float32))
        assert obs.shape == (8,) and info["action_index"] == 3
    finally:
        env.close()
