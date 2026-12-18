"""Tests for framework/gym_support.py — the shared Gymnasium-family plumbing.

``GymnasiumEnv`` is exercised against a scripted fake env (``gym.make`` is
patched) so these tests need no simulator.  Game-specific coverage lives in
``tests/test_gym_classic_*.py``.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from gymnasium import spaces

import framework.gym_support as gs
from framework.gym_support import (
    GymActionCodec,
    GymnasiumEnv,
    GymRewardCalculator,
    GymRewardConfig,
    default_termination_classifier,
    obs_spec_from_box_space,
)

# ---------------------------------------------------------------------------
# obs_spec_from_box_space
# ---------------------------------------------------------------------------


class TestObsSpecFromBoxSpace:
    def test_default_names_and_scales_from_bounds(self):
        space = spaces.Box(
            low=np.array([-2.0, -0.5], dtype=np.float32), high=np.array([1.0, 4.0], dtype=np.float32), dtype=np.float32
        )
        spec = obs_spec_from_box_space(space)
        assert spec.dim == 2
        assert spec.names == ["obs_000", "obs_001"]
        np.testing.assert_allclose(spec.scales, [2.0, 4.0])

    def test_unbounded_and_degenerate_dims_get_unit_scale(self):
        space = spaces.Box(
            low=np.array([-np.inf, 0.0], dtype=np.float32),
            high=np.array([np.inf, 0.0], dtype=np.float32),
            dtype=np.float32,
        )
        spec = obs_spec_from_box_space(space)
        np.testing.assert_allclose(spec.scales, [1.0, 1.0])

    def test_explicit_names_scales_descriptions_win(self):
        space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        spec = obs_spec_from_box_space(space, names=["a", "b"], scales=[3.0, 4.0], descriptions=["A", "B"])
        assert spec.names == ["a", "b"]
        np.testing.assert_allclose(spec.scales, [3.0, 4.0])
        assert [d.description for d in spec.dims] == ["A", "B"]

    def test_custom_prefix(self):
        space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        assert obs_spec_from_box_space(space, prefix="qpos").names == ["qpos_000", "qpos_001"]

    @pytest.mark.parametrize("kwarg", ["names", "scales", "descriptions"])
    def test_length_mismatch_raises(self, kwarg):
        space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        with pytest.raises(ValueError, match=kwarg):
            obs_spec_from_box_space(space, **{kwarg: ["x"] if kwarg != "scales" else [1.0]})

    def test_non_positive_scale_raises(self):
        space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        with pytest.raises(ValueError, match="scale"):
            obs_spec_from_box_space(space, scales=[0.0])

    def test_non_flat_space_raises(self):
        with pytest.raises(TypeError):
            obs_spec_from_box_space(spaces.Box(-1.0, 1.0, shape=(2, 2), dtype=np.float32))
        with pytest.raises(TypeError):
            obs_spec_from_box_space(spaces.Discrete(3))


# ---------------------------------------------------------------------------
# GymActionCodec
# ---------------------------------------------------------------------------


class TestCodecDiscrete:
    def test_table_holds_equal_width_bin_centres(self):
        codec = GymActionCodec(spaces.Discrete(3))
        assert codec.is_discrete and codec.n_heads == 1 and codec.n_actions == 3
        assert codec.head_names == ["action"]
        np.testing.assert_allclose(codec.discrete_actions, [[-2 / 3], [0.0], [2 / 3]])
        assert codec.discrete_actions.dtype == np.float32

    @pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 18])
    def test_every_table_row_round_trips_to_its_own_index(self, n):
        codec = GymActionCodec(spaces.Discrete(n))
        for i, row in enumerate(codec.discrete_actions):
            assert codec.decode(row) == i

    def test_continuous_head_values_fall_in_equal_width_bins(self):
        codec = GymActionCodec(spaces.Discrete(3))
        assert codec.decode([-1.0]) == 0
        assert codec.decode([-0.4]) == 0  # [-1, -1/3) -> 0
        assert codec.decode([-0.2]) == 1
        assert codec.decode([0.0]) == 1
        assert codec.decode([0.2]) == 1
        assert codec.decode([0.4]) == 2
        assert codec.decode([1.0]) == 2

    @pytest.mark.parametrize("n", [2, 3, 4, 5])
    def test_every_action_owns_the_same_share_of_the_range(self, n):
        codec = GymActionCodec(spaces.Discrete(n))
        # midpoints of 1000 equal slices of [-1, 1]
        values = -1.0 + (np.arange(1000) + 0.5) * 0.002
        counts = np.bincount([codec.decode([v]) for v in values], minlength=n)
        assert counts.max() - counts.min() <= 1

    def test_bin_edges_are_deterministic_no_half_to_even(self):
        codec = GymActionCodec(spaces.Discrete(2))
        assert codec.decode([0.0]) == 1  # the edge belongs to the upper bin
        assert codec.decode([-1e-9]) == 0

    def test_zero_and_one_are_continuous_values_not_indices(self):
        # Regression guard for the "integer-valued means index" heuristic:
        # a clipped head output of exactly 1.0 must select the *last* action.
        codec = GymActionCodec(spaces.Discrete(4))
        assert codec.decode([1.0]) == 3
        assert codec.decode([0.0]) == 2  # edge of the middle pair belongs to the upper bin

    def test_out_of_range_nan_and_empty_inputs_never_raise(self):
        codec = GymActionCodec(spaces.Discrete(2))
        assert codec.decode([99.0]) == 1
        assert codec.decode([-99.0]) == 0
        assert codec.decode([float("nan")]) in (0, 1)
        assert codec.decode([]) in (0, 1)

    def test_single_action_space(self):
        codec = GymActionCodec(spaces.Discrete(1))
        assert codec.decode([0.7]) == 0
        assert codec.discrete_actions.shape == (1, 1)

    def test_start_offset_is_applied(self):
        codec = GymActionCodec(spaces.Discrete(3, start=5))
        assert codec.decode([-1.0]) == 5
        assert codec.decode([1.0]) == 7

    def test_normalised_space(self):
        space = GymActionCodec(spaces.Discrete(4)).normalised_space
        assert isinstance(space, spaces.Box) and space.shape == (1,)
        assert float(space.low[0]) == -1.0 and float(space.high[0]) == 1.0

    def test_discrete_actions_returns_a_copy(self):
        codec = GymActionCodec(spaces.Discrete(2))
        codec.discrete_actions[0, 0] = 42.0
        assert codec.discrete_actions[0, 0] == pytest.approx(-0.5)


class TestCodecBox:
    def test_one_dim_rescales_onto_bounds(self):
        codec = GymActionCodec(spaces.Box(-2.0, 2.0, shape=(1,)))
        assert codec.head_names == ["action_0"]
        np.testing.assert_allclose(codec.decode([-1.0]), [-2.0])
        np.testing.assert_allclose(codec.decode([0.0]), [0.0])
        np.testing.assert_allclose(codec.decode([1.0]), [2.0])
        np.testing.assert_allclose(codec.decode([5.0]), [2.0])  # clipped

    def test_one_dim_table_rows_decode_to_exact_torque_levels(self):
        # Pendulum: the Box path keeps endpoint-inclusive rows, unaffected by the Discrete binning.
        codec = GymActionCodec(spaces.Box(-2.0, 2.0, shape=(1,)))
        torques = [float(codec.decode(row)[0]) for row in codec.discrete_actions]
        np.testing.assert_allclose(torques, [-2.0, -1.0, 0.0, 1.0, 2.0])

    def test_one_dim_table_levels(self):
        assert GymActionCodec(spaces.Box(-2.0, 2.0, shape=(1,))).discrete_actions.shape == (5, 1)
        assert GymActionCodec(spaces.Box(-2.0, 2.0, shape=(1,)), n_levels=3).discrete_actions.shape == (3, 1)

    def test_asymmetric_bounds(self):
        codec = GymActionCodec(
            spaces.Box(
                low=np.array([0.0, -4.0], dtype=np.float32),
                high=np.array([1.0, 0.0], dtype=np.float32),
                dtype=np.float32,
            )
        )
        np.testing.assert_allclose(codec.decode([-1.0, -1.0]), [0.0, -4.0])
        np.testing.assert_allclose(codec.decode([1.0, 1.0]), [1.0, 0.0])
        assert codec.decode([0.0, 0.0]).dtype == np.float32

    def test_short_action_is_zero_padded(self):
        codec = GymActionCodec(spaces.Box(-1.0, 1.0, shape=(3,)))
        np.testing.assert_allclose(codec.decode([1.0]), [1.0, 0.0, 0.0])

    def test_head_names_override_and_length_check(self):
        space = spaces.Box(-1.0, 1.0, shape=(2,))
        assert GymActionCodec(space, head_names=["x", "y"]).head_names == ["x", "y"]
        with pytest.raises(ValueError, match="head_names"):
            GymActionCodec(space, head_names=["only_one"])

    def test_multi_dim_full_table_when_small(self):
        codec = GymActionCodec(spaces.Box(-1.0, 1.0, shape=(3,)))
        assert codec.discrete_actions.shape == (27, 3)  # 3 levels ** 3 dims

    def test_multi_dim_falls_back_to_axis_aligned_rows(self):
        codec = GymActionCodec(spaces.Box(-1.0, 1.0, shape=(8,)))  # 3**8 = 6561 > cap
        table = codec.discrete_actions
        assert table.shape == (17, 8)  # zero row + 2 per axis
        assert not table[0].any()
        assert (np.abs(table).sum(axis=1)[1:] == 1.0).all()

    def test_table_size_cap_is_configurable(self):
        codec = GymActionCodec(spaces.Box(-1.0, 1.0, shape=(3,)), max_table_rows=10)
        assert codec.discrete_actions.shape == (7, 3)

    def test_infinite_bounds_rejected(self):
        with pytest.raises(ValueError, match="finite"):
            GymActionCodec(spaces.Box(-np.inf, np.inf, shape=(1,)))

    def test_bad_n_levels_rejected(self):
        with pytest.raises(ValueError, match="n_levels"):
            GymActionCodec(spaces.Box(-1.0, 1.0, shape=(1,)), n_levels=1)

    def test_decode_index_only_for_discrete(self):
        with pytest.raises(TypeError):
            GymActionCodec(spaces.Box(-1.0, 1.0, shape=(1,))).decode_index([0.0])
        assert GymActionCodec(spaces.Discrete(3)).decode_index([1.0]) == 2


def test_unsupported_action_spaces_rejected():
    with pytest.raises(TypeError):
        GymActionCodec(spaces.MultiDiscrete([2, 3]))
    with pytest.raises(TypeError):
        GymActionCodec(spaces.Box(-1.0, 1.0, shape=(2, 2)))


# ---------------------------------------------------------------------------
# Reward
# ---------------------------------------------------------------------------


class TestReward:
    def test_defaults_pass_native_reward_through(self):
        calc = GymRewardCalculator(GymRewardConfig())
        assert calc.compute(None, None, False, 0.0, {"native_reward": 1.5}) == 1.5

    def test_all_knobs_and_components_sum_to_total(self):
        cfg = GymRewardConfig(native_reward_scale=2.0, step_penalty=-0.1, finish_bonus=10.0, crash_penalty=-5.0)
        calc = GymRewardCalculator(cfg)
        total, comps = calc.compute_with_components(
            None, None, True, 1.0, {"native_reward": 1.0, "termination_reason": "finish"}
        )
        assert comps == {"native": 2.0, "step_penalty": -0.1, "finish_bonus": 10.0, "crash_penalty": 0.0}
        assert total == pytest.approx(sum(comps.values()))
        total, comps = calc.compute_with_components(
            None, None, False, 1.0, {"native_reward": 1.0, "termination_reason": "crash"}
        )
        assert comps["crash_penalty"] == -5.0 and comps["finish_bonus"] == 0.0

    def test_step_penalty_scales_with_n_ticks(self):
        calc = GymRewardCalculator(GymRewardConfig(step_penalty=-1.0))
        assert calc.compute(None, None, False, 0.0, {}, n_ticks=3) == -3.0

    def test_from_yaml_round_trip_and_unknown_key(self, tmp_path):
        good = tmp_path / "r.yaml"
        good.write_text("native_reward_scale: 0.5\nfinish_bonus: 7.0\n")
        cfg = GymRewardConfig.from_yaml(str(good))
        assert cfg.native_reward_scale == 0.5 and cfg.finish_bonus == 7.0 and cfg.crash_penalty == 0.0
        bad = tmp_path / "bad.yaml"
        bad.write_text("native_reward_scale: 1.0\nfinsh_bonus: 7.0\n")
        with pytest.raises(ValueError, match="finsh_bonus"):
            GymRewardConfig.from_yaml(str(bad))
        empty = tmp_path / "empty.yaml"
        empty.write_text("")
        assert GymRewardConfig.from_yaml(str(empty)) == GymRewardConfig()


# ---------------------------------------------------------------------------
# GymnasiumEnv (fake inner env)
# ---------------------------------------------------------------------------


class _FakeInner:
    """Scripted stand-in for ``gymnasium.make`` output."""

    def __init__(self, obs_len=3, terminate_at=3):
        self.obs_len = obs_len
        self.terminate_at = terminate_at
        self.t = 0
        self.actions: list = []
        self.closed = False
        self._max_episode_steps = 10  # TimeLimit-style attribute
        self.env = None

    def reset(self, *, seed=None, options=None):
        self.t = 0
        return np.arange(self.obs_len, dtype=np.float64), {"seed": seed}

    def step(self, action):
        self.t += 1
        self.actions.append(action)
        terminated = self.t >= self.terminate_at
        return np.full(self.obs_len, self.t, dtype=np.float64), 1.0, terminated, False, {}

    def close(self):
        self.closed = True


def _make_env(inner=None, codec=None, **kwargs):
    inner = inner or _FakeInner()
    codec = codec or GymActionCodec(spaces.Discrete(2))
    with patch.object(gs.gym, "make", return_value=inner) as make:
        env = GymnasiumEnv(
            "Fake-v0",
            obs_dim=inner.obs_len,
            codec=codec,
            reward_calc=GymRewardCalculator(GymRewardConfig()),
            max_episode_steps=10,
            **kwargs,
        )
    return env, inner, make


class TestGymnasiumEnv:
    def test_make_receives_id_step_cap_and_kwargs(self):
        _, _, make = _make_env(make_kwargs={"foo": 1}, render_mode="rgb_array")
        make.assert_called_once_with("Fake-v0", max_episode_steps=10, foo=1, render_mode="rgb_array")

    def test_spaces(self):
        env, _, _ = _make_env()
        assert env.observation_space.shape == (3,)
        assert env.action_space.shape == (1,)
        assert float(env.action_space.low[0]) == -1.0

    def test_reset_returns_float32_obs(self):
        env, _, _ = _make_env()
        obs, info = env.reset(seed=4)
        assert obs.dtype == np.float32 and obs.shape == (3,)
        assert info["seed"] == 4

    def test_step_decodes_action_and_fills_info(self):
        env, inner, _ = _make_env()
        env.reset()
        obs, reward, terminated, truncated, info = env.step(np.array([1.0], dtype=np.float32))
        assert inner.actions == [1]
        assert obs.dtype == np.float32
        assert reward == 1.0 and not terminated and not truncated
        assert info["native_reward"] == 1.0 and info["action_index"] == 1
        assert info["termination_reason"] is None
        assert "episode_action_counts" not in info

    def test_terminal_step_reports_reason_and_action_counts(self):
        env, _, _ = _make_env()
        env.reset()
        info = {}
        for a in ([-1.0], [1.0], [1.0]):
            _, _, terminated, _, info = env.step(np.array(a, dtype=np.float32))
        assert terminated
        assert info["termination_reason"] == "finish"
        assert info["episode_action_counts"] == {0: 1, 1: 2}
        assert info["episode_action_name_map"] == {0: "action_0", 1: "action_1"}

    def test_action_counts_cleared_on_reset(self):
        env, _, _ = _make_env(inner=_FakeInner(terminate_at=1))
        env.reset()
        env.step(np.array([1.0], dtype=np.float32))
        env.reset()
        _, _, _, _, info = env.step(np.array([-1.0], dtype=np.float32))
        assert info["episode_action_counts"] == {0: 1}

    def test_box_actions_are_passed_as_arrays(self):
        codec = GymActionCodec(spaces.Box(-2.0, 2.0, shape=(1,)))
        env, inner, _ = _make_env(codec=codec)
        env.reset()
        _, _, _, _, info = env.step(np.array([0.5], dtype=np.float32))
        np.testing.assert_allclose(inner.actions[0], [1.0])
        assert "action_index" not in info and "episode_action_counts" not in info

    def test_custom_classifier_and_finish_bonus(self):
        env, _, _ = _make_env(classify_termination=lambda te, tr, r, i: "crash" if te else None)
        env._reward_calc = GymRewardCalculator(GymRewardConfig(crash_penalty=-9.0))
        env.reset()
        for _ in range(3):
            _, reward, _, _, info = env.step(np.array([0.0], dtype=np.float32))
        assert info["termination_reason"] == "crash"
        assert reward == pytest.approx(1.0 - 9.0)

    def test_obs_dim_mismatch_raises_instead_of_padding(self):
        inner = _FakeInner(obs_len=3)
        env, _, _ = _make_env(inner=inner)
        env._obs_dim = 4
        with pytest.raises(ValueError, match="3-dim observation"):
            env.reset()

    def test_close_closes_inner(self):
        env, inner, _ = _make_env()
        env.close()
        assert inner.closed

    def test_episode_time_limit_is_off_by_default(self):
        # Returning a number would opt in to the framework's 25%->100% episode-length schedule.
        env, _, _ = _make_env()
        assert env.get_episode_time_limit() is None

    def test_episode_time_limit_opt_in_and_setter_updates_wrapper(self):
        env, inner, _ = _make_env(steps_per_second=10.0, scale_episode_length=True)
        assert env.get_episode_time_limit() == pytest.approx(1.0)
        env.set_episode_time_limit(2.5)
        assert env.get_episode_time_limit() == pytest.approx(2.5)
        assert inner._max_episode_steps == 25

    def test_setter_works_even_when_scaling_is_off(self):
        env, inner, _ = _make_env(steps_per_second=10.0)
        env.set_episode_time_limit(3.0)
        assert inner._max_episode_steps == 30


def test_default_termination_classifier():
    assert default_termination_classifier(True, False, 0.0, {}) == "finish"
    assert default_termination_classifier(False, True, 0.0, {}) == "timeout"
    assert default_termination_classifier(False, False, 0.0, {}) is None
