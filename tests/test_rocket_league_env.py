"""Tests for the Rocket League environment wrapper.

Validates env spaces, episode logic, and reward routing without requiring
Rocket League or rlgym to be installed (the rlgym import is mocked).
"""

import unittest
from unittest.mock import MagicMock

import numpy as np

# ---------------------------------------------------------------------------
# Mock rlgym before importing env so the module-level ImportError is bypassed.
# ---------------------------------------------------------------------------

_mock_rlgym = MagicMock()
_mock_rlgym_env = MagicMock()
_mock_rlgym.make.return_value = _mock_rlgym_env

_MODULE_PATCHES = {
    "rlgym": _mock_rlgym,
}


def _make_env(**kwargs):
    """Instantiate RocketLeagueEnv with rlgym mocked out."""
    from games.rocket_league.env import RocketLeagueEnv
    from games.rocket_league.reward import RocketLeagueRewardConfig

    reward_config = kwargs.pop("reward_config", None) or RocketLeagueRewardConfig()
    return RocketLeagueEnv(reward_config=reward_config, **kwargs)


class TestRocketLeagueEnvSpaces(unittest.TestCase):
    """Validate observation and action space definitions."""

    @classmethod
    def setUpClass(cls):
        import sys

        cls._old_modules = {k: sys.modules.get(k) for k in _MODULE_PATCHES}
        for mod, mock in _MODULE_PATCHES.items():
            sys.modules[mod] = mock

    @classmethod
    def tearDownClass(cls):
        import sys

        for mod, old in cls._old_modules.items():
            if old is None:
                sys.modules.pop(mod, None)
            else:
                sys.modules[mod] = old

    def setUp(self):
        from games.rocket_league.obs_spec import BASE_OBS_DIM

        self._base_obs_dim = BASE_OBS_DIM
        self.env = _make_env()

    def test_observation_space_shape(self):
        self.assertEqual(self.env.observation_space.shape, (self._base_obs_dim,))

    def test_action_space_shape(self):
        self.assertEqual(self.env.action_space.shape, (8,))

    def test_action_space_low(self):
        np.testing.assert_array_almost_equal(
            self.env.action_space.low,
            [-1.0, -1.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0],
        )

    def test_action_space_high(self):
        np.testing.assert_array_almost_equal(
            self.env.action_space.high,
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        )


class TestRocketLeagueEnvEpisodeTime(unittest.TestCase):
    """Test the episode time limit API."""

    @classmethod
    def setUpClass(cls):
        import sys

        cls._old_modules = {k: sys.modules.get(k) for k in _MODULE_PATCHES}
        for mod, mock in _MODULE_PATCHES.items():
            sys.modules[mod] = mock

    @classmethod
    def tearDownClass(cls):
        import sys

        for mod, old in cls._old_modules.items():
            if old is None:
                sys.modules.pop(mod, None)
            else:
                sys.modules[mod] = old

    def test_get_episode_time_limit(self):
        env = _make_env(max_episode_time_s=60.0)
        self.assertEqual(env.get_episode_time_limit(), 60.0)

    def test_set_episode_time_limit(self):
        env = _make_env(max_episode_time_s=60.0)
        env.set_episode_time_limit(120.0)
        self.assertEqual(env.get_episode_time_limit(), 120.0)


class TestRocketLeagueEnvStepLogic(unittest.TestCase):
    """Test step/reset with mocked rlgym client."""

    @classmethod
    def setUpClass(cls):
        import sys

        cls._old_modules = {k: sys.modules.get(k) for k in _MODULE_PATCHES}
        for mod, mock in _MODULE_PATCHES.items():
            sys.modules[mod] = mock

    @classmethod
    def tearDownClass(cls):
        import sys

        for mod, old in cls._old_modules.items():
            if old is None:
                sys.modules.pop(mod, None)
            else:
                sys.modules[mod] = old

    def setUp(self):
        from games.rocket_league.obs_spec import BASE_OBS_DIM

        self._dim = BASE_OBS_DIM

        self._raw_obs = np.zeros(BASE_OBS_DIM, dtype=np.float32)
        _mock_rlgym_env.reset.return_value = self._raw_obs
        _mock_rlgym_env.step.return_value = (
            self._raw_obs,
            0.0,
            False,
            {},
        )
        self.env = _make_env()

    def test_reset_returns_obs_and_info(self):
        obs, info = self.env.reset()
        self.assertEqual(obs.shape, (self._dim,))
        self.assertIsInstance(info, dict)

    def test_step_returns_five_tuple(self):
        self.env.reset()
        action = np.zeros(8, dtype=np.float32)
        result = self.env.step(action)
        self.assertEqual(len(result), 5)
        obs, reward, terminated, truncated, info = result
        self.assertEqual(obs.shape, (self._dim,))
        self.assertIsInstance(reward, float)
        self.assertIsInstance(terminated, bool)
        self.assertIsInstance(truncated, bool)
        self.assertIsInstance(info, dict)

    def test_info_contains_expected_keys(self):
        self.env.reset()
        _, _, _, _, info = self.env.step(np.zeros(8, dtype=np.float32))
        for key in (
            "vel_towards_ball",
            "boosting",
            "ball_touched",
            "goal_scored",
            "goal_conceded",
            "elapsed_s",
            "termination_reason",
        ):
            self.assertIn(key, info)

    def test_boost_flag_detected_from_action(self):
        """action[6] > 0.5 should set info['boosting'] = True."""
        self.env.reset()
        action = np.zeros(8, dtype=np.float32)
        action[6] = 1.0  # boost on
        _, _, _, _, info = self.env.step(action)
        self.assertTrue(info["boosting"])

    def test_no_boost_flag(self):
        self.env.reset()
        action = np.zeros(8, dtype=np.float32)
        _, _, _, _, info = self.env.step(action)
        self.assertFalse(info["boosting"])

    def test_goal_scored_sets_termination_reason(self):
        _mock_rlgym_env.step.return_value = (
            self._raw_obs,
            0.0,
            True,
            {"goal_scored": True},
        )
        self.env.reset()
        _, _, terminated, truncated, info = self.env.step(np.zeros(8))
        self.assertTrue(terminated or info.get("goal_scored"))

    def test_timeout_sets_truncated(self):
        """Elapsed time > max_episode_time_s should truncate the episode."""
        env = _make_env(max_episode_time_s=0.0)
        _mock_rlgym_env.reset.return_value = self._raw_obs
        _mock_rlgym_env.step.return_value = (self._raw_obs, 0.0, False, {})
        env.reset()
        _, _, terminated, truncated, info = env.step(np.zeros(8))
        self.assertTrue(truncated)
        self.assertEqual(info["termination_reason"], "timeout")

    def test_close_calls_underlying_env(self):
        self.env.close()
        _mock_rlgym_env.close.assert_called()

    def test_tick_skip_forwarded_to_rlgym_make(self):
        _make_env(tick_skip=12)
        _mock_rlgym.make.assert_called_with(tick_skip=12, team_size=3, self_play=False)

    def test_make_env_factory_forwards_tick_skip(self):
        from games.rocket_league.env import make_env

        make_env(experiment_dir=".", tick_skip=10)
        _mock_rlgym.make.assert_called_with(tick_skip=10, team_size=3, self_play=False)

    def test_reset_returns_multi_agent_obs_when_rlgym_returns_team_obs(self):
        per_agent_obs = [
            np.full(self._dim, 1.0, dtype=np.float32),
            np.full(self._dim, 2.0, dtype=np.float32),
            np.full(self._dim, 3.0, dtype=np.float32),
        ]
        _mock_rlgym_env.reset.return_value = per_agent_obs
        env = _make_env()
        obs, _ = env.reset()
        self.assertEqual(obs.shape, (3, self._dim))
        self.assertEqual(float(obs[0, 0]), 1.0)
        self.assertEqual(float(obs[1, 0]), 2.0)
        self.assertEqual(float(obs[2, 0]), 3.0)

    def test_step_broadcasts_single_action_to_team_obs(self):
        per_agent_obs = [self._raw_obs.copy(), self._raw_obs.copy(), self._raw_obs.copy()]
        _mock_rlgym_env.reset.return_value = per_agent_obs
        _mock_rlgym_env.step.return_value = (per_agent_obs, 0.0, False, [{}, {}, {}])
        env = _make_env()
        env.reset()
        env.step(np.zeros(8, dtype=np.float32))
        sent_action = _mock_rlgym_env.step.call_args[0][0]
        self.assertEqual(sent_action.shape, (3, 8))

    def test_step_info_contains_per_agent_metrics(self):
        per_agent_obs = [self._raw_obs.copy(), self._raw_obs.copy(), self._raw_obs.copy()]
        _mock_rlgym_env.reset.return_value = per_agent_obs
        _mock_rlgym_env.step.return_value = (per_agent_obs, 0.0, False, [{}, {}, {}])
        env = _make_env()
        env.reset()
        _, _, _, _, info = env.step(np.zeros((3, 8), dtype=np.float32))
        self.assertEqual(len(info["vel_towards_ball_agents"]), 3)
        self.assertEqual(len(info["boosting_agents"]), 3)
        self.assertEqual(info["team_agent_count"], 3)


class TestRocketLeagueActions(unittest.TestCase):
    """Test Rocket League action definitions."""

    def test_discrete_actions_shape(self):
        from games.rocket_league.actions import DISCRETE_ACTIONS

        self.assertEqual(DISCRETE_ACTIONS.shape[1], 8)
        self.assertGreaterEqual(DISCRETE_ACTIONS.shape[0], 9)

    def test_probe_actions_count(self):
        from games.rocket_league.actions import PROBE_ACTIONS

        self.assertEqual(len(PROBE_ACTIONS), 6)
        for probe in PROBE_ACTIONS:
            self.assertEqual(probe.action.shape, (8,))
            self.assertIsInstance(probe.name, str)

    def test_warmup_action_shape(self):
        from games.rocket_league.actions import WARMUP_ACTION

        self.assertEqual(WARMUP_ACTION.shape, (8,))

    def test_action_bounds_respected(self):
        from games.rocket_league.actions import ACTION_HIGH, ACTION_LOW, DISCRETE_ACTIONS

        self.assertTrue(np.all(DISCRETE_ACTIONS >= ACTION_LOW))
        self.assertTrue(np.all(DISCRETE_ACTIONS <= ACTION_HIGH))


class TestRocketLeagueObsParsing(unittest.TestCase):
    """Cover the previously-untested raw-obs parsing and derived features.

    rlgym hands back a raw observation per agent; ``_parse_obs`` /
    ``_parse_obs_row`` coerce it into our fixed ``BASE_OBS_DIM`` vector
    (truncating, padding, or stacking multi-agent rows), and
    ``_compute_vel_towards_ball`` derives the signed approach speed.
    """

    @classmethod
    def setUpClass(cls):
        import sys

        cls._old_modules = {k: sys.modules.get(k) for k in _MODULE_PATCHES}
        for mod, mock in _MODULE_PATCHES.items():
            sys.modules[mod] = mock

    @classmethod
    def tearDownClass(cls):
        import sys

        for mod, old in cls._old_modules.items():
            if old is None:
                sys.modules.pop(mod, None)
            else:
                sys.modules[mod] = old

    def setUp(self):
        from games.rocket_league.obs_spec import BASE_OBS_DIM

        self._dim = BASE_OBS_DIM
        self.env = _make_env()

    def test_parse_row_truncates_oversized_raw(self):
        raw = np.arange(self._dim + 20, dtype=np.float32)
        row = self.env._parse_obs_row(raw)
        self.assertEqual(row.shape, (self._dim,))
        np.testing.assert_array_equal(row, np.arange(self._dim, dtype=np.float32))

    def test_parse_row_zero_pads_undersized_raw(self):
        raw = np.full(10, 3.0, dtype=np.float32)
        row = self.env._parse_obs_row(raw)
        self.assertEqual(row.shape, (self._dim,))
        np.testing.assert_array_equal(row[:10], np.full(10, 3.0, dtype=np.float32))
        np.testing.assert_array_equal(row[10:], np.zeros(self._dim - 10, dtype=np.float32))

    def test_parse_row_none_returns_zeros(self):
        row = self.env._parse_obs_row(None)
        self.assertEqual(row.shape, (self._dim,))
        self.assertFalse(np.any(row))

    def test_parse_obs_single_agent_returns_1d(self):
        out = self.env._parse_obs([np.ones(self._dim, dtype=np.float32)])
        self.assertEqual(out.shape, (self._dim,))

    def test_parse_obs_multi_agent_returns_stacked(self):
        rows = [np.full(self._dim, float(i), dtype=np.float32) for i in range(3)]
        out = self.env._parse_obs(rows)
        self.assertEqual(out.shape, (3, self._dim))
        self.assertEqual(float(out[2, 0]), 2.0)

    def test_parse_obs_empty_list_returns_zeros(self):
        out = self.env._parse_obs([])
        self.assertEqual(out.shape, (self._dim,))
        self.assertFalse(np.any(out))

    def test_vel_towards_ball_positive_when_approaching(self):
        obs = np.zeros(self._dim, dtype=np.float32)
        obs[3:6] = [10.0, 0.0, 0.0]  # car velocity
        obs[117:120] = [100.0, 0.0, 0.0]  # relative ball position (ahead on +x)
        self.assertAlmostEqual(self.env._compute_vel_towards_ball(obs), 10.0, places=4)

    def test_vel_towards_ball_negative_when_receding(self):
        obs = np.zeros(self._dim, dtype=np.float32)
        obs[3:6] = [-10.0, 0.0, 0.0]
        obs[117:120] = [100.0, 0.0, 0.0]
        self.assertAlmostEqual(self.env._compute_vel_towards_ball(obs), -10.0, places=4)

    def test_vel_towards_ball_zero_when_coincident(self):
        obs = np.zeros(self._dim, dtype=np.float32)
        obs[3:6] = [10.0, 5.0, 1.0]
        # rel ball position all-zero → degenerate direction → 0.0, no div-by-zero
        self.assertEqual(self.env._compute_vel_towards_ball(obs), 0.0)


class TestRocketLeagueEpisodeObsAverages(unittest.TestCase):
    """episode_obs_averages telemetry for analytics (issue #466)."""

    @classmethod
    def setUpClass(cls):
        import sys

        cls._old_modules = {k: sys.modules.get(k) for k in _MODULE_PATCHES}
        for mod, mock in _MODULE_PATCHES.items():
            sys.modules[mod] = mock

    @classmethod
    def tearDownClass(cls):
        import sys

        for mod, old in cls._old_modules.items():
            if old is None:
                sys.modules.pop(mod, None)
            else:
                sys.modules[mod] = old

    def setUp(self):
        from games.rocket_league.env import _BOOST_IDX, _DIST_TO_BALL_IDX
        from games.rocket_league.obs_spec import BASE_OBS_DIM

        self._raw_obs = np.zeros(BASE_OBS_DIM, dtype=np.float32)
        self._raw_obs[_BOOST_IDX] = 0.6
        self._raw_obs[_DIST_TO_BALL_IDX] = 1500.0
        _mock_rlgym_env.reset.return_value = self._raw_obs
        _mock_rlgym_env.step.return_value = (self._raw_obs, 0.0, False, {"ball_touched": True})
        self.env = _make_env()

    def test_not_present_on_non_terminal_steps(self):
        self.env.reset()
        _, _, terminated, truncated, info = self.env.step(np.zeros(8, dtype=np.float32))
        self.assertFalse(terminated or truncated)
        self.assertNotIn("episode_obs_averages", info)

    def test_terminal_info_carries_means_and_touch_count(self):
        self.env.reset()
        action = np.zeros(8, dtype=np.float32)
        self.env.step(action)
        self.env.step(action)
        _mock_rlgym_env.step.return_value = (
            self._raw_obs,
            0.0,
            True,
            {"ball_touched": False, "goal_scored": True},
        )
        _, _, terminated, _, info = self.env.step(action)
        self.assertTrue(terminated)
        avgs = info["episode_obs_averages"]
        self.assertAlmostEqual(avgs["boost_amount"], 0.6, places=5)
        self.assertAlmostEqual(avgs["dist_to_ball"], 1500.0, places=3)
        self.assertIn("vel_towards_ball", avgs)
        # Two of the three steps touched the ball.
        self.assertEqual(avgs["ball_touches"], 2.0)

    def test_accumulators_reset_between_episodes(self):
        self.env.reset()
        action = np.zeros(8, dtype=np.float32)
        self.env.step(action)
        self.env.reset()
        self.assertEqual(self.env._ep_obs_steps, 0)
        self.assertEqual(self.env._ep_obs_sums, {})
        self.assertEqual(self.env._ep_ball_touches, 0)

    def test_terminal_info_carries_bounded_position_heatmap(self):
        self.env.reset()
        action = np.zeros(8, dtype=np.float32)
        self.env.step(action)
        _mock_rlgym_env.step.return_value = (self._raw_obs, 0.0, True, {"goal_scored": True})
        _, _, _, _, info = self.env.step(action)
        hist = np.array(info["episode_xy_hist"])
        self.assertEqual(hist.shape, (10, 8))
        # Car at the field centre (x=0, y=0): row 5, col 4; two steps recorded.
        self.assertEqual(hist[5, 4], 2)
        self.assertEqual(int(hist.sum()), 2)
        self.env.reset()
        self.assertEqual(int(self.env._ep_xy_hist.sum()), 0)

    def _heatmap_cell(self, x: float, y: float) -> tuple[int, int]:
        """Run one terminal step with the car at (x, y) UU; return its (row, col)."""
        from games.rocket_league.env import _CAR_X_IDX, _CAR_Y_IDX

        raw = self._raw_obs.copy()
        raw[_CAR_X_IDX] = x
        raw[_CAR_Y_IDX] = y
        _mock_rlgym_env.reset.return_value = raw
        _mock_rlgym_env.step.return_value = (raw, 0.0, True, {"goal_scored": True})
        self.env.reset()
        _, _, _, _, info = self.env.step(np.zeros(8, dtype=np.float32))
        hist = np.array(info["episode_xy_hist"])
        self.assertEqual(int(hist.sum()), 1)
        row, col = np.argwhere(hist == 1)[0]
        return int(row), int(col)

    def test_heatmap_off_centre_cell(self):
        # col = int((x/4096 + 1) / 2 * 8), row = int((y/5120 + 1) / 2 * 10)
        # x=+3000 -> 6.93 -> col 6; y=-4000 -> 1.09 -> row 1.
        self.assertEqual(self._heatmap_cell(3000.0, -4000.0), (1, 6))

    def test_heatmap_clamps_out_of_range_positions(self):
        # A car inside a goal mouth has |y| > 5120 UU; positions beyond the
        # walls must land in the edge cells instead of raising / wrapping.
        # y=+6000 -> row 10 unclamped (IndexError) -> clamped to 9.
        self.assertEqual(self._heatmap_cell(0.0, 6000.0), (9, 4))
        # x=-9000 -> int(-4.79) = -4 unclamped (wraps to col 4) -> clamped to 0.
        self.assertEqual(self._heatmap_cell(-9000.0, 0.0), (5, 0))
        self.assertEqual(self._heatmap_cell(9000.0, -9000.0), (0, 7))


if __name__ == "__main__":
    unittest.main()
