"""TMNFEnv times episodes on the game's race clock, not wall-clock time (issue #567)."""

import dataclasses
import queue
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

# Imported first: it stubs the Windows-only TMNF dependencies.
from test_env_termination import _do_step, _make_env, _make_step_state

from framework.training import _run_probes
from games.tmnf.clients.rl_client import RLClient, StepState
from games.tmnf.env import TMNFEnv, make_env
from games.tmnf.reward import RewardCalculator, RewardConfig


class _Clock:
    """Stands in for time.monotonic() so wall time is under the test's control."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class _RaceTimeCase(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = _Clock()
        patcher = patch("games.tmnf.env.time.monotonic", self.clock)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _env(self, **kwargs) -> TMNFEnv:
        env = _make_env(**kwargs)
        env._clock_moved_s = self.clock.now
        return env

    def _step(self, env: TMNFEnv, race_time_ms: int, wall_s: float, **kwargs):
        self.clock.now += wall_s
        return _do_step(env, _make_step_state(race_time_ms=race_time_ms, **kwargs))


class TestFinishReward(_RaceTimeCase):
    def _finish_time_reward(self, speed: float) -> float:
        env = self._env()
        env._reward_calc = RewardCalculator(
            RewardConfig(finish_time_weight=-5.0, par_time_s=60.0, progress_weight=0.0, speed_weight=0.0)
        )
        env._reward_calc.compute_with_components = MagicMock(wraps=env._reward_calc.compute_with_components)
        env._prev_state = _make_step_state().state_data
        self._step(env, 30_000, wall_s=30.0 / speed, finished=True, track_progress=1.0)
        self.assertEqual(env._reward_calc.compute_with_components.call_args.kwargs["elapsed_s"], 30.0)
        return env._ep_reward_components["finish_time"]

    def test_same_lap_same_reward_at_any_speed(self):
        self.assertEqual(self._finish_time_reward(1.0), 150.0)
        self.assertEqual(self._finish_time_reward(10.0), 150.0)


class TestTimeLimit(_RaceTimeCase):
    def test_slow_machine_is_not_cut_short(self):
        # speed 10 requested, 2 achieved: 29 race seconds take 14.5 wall seconds.
        env = self._env(max_episode_time_s=30.0)
        for second in range(1, 30):
            _, _, _, truncated, info = self._step(env, second * 1000, wall_s=0.5)
            self.assertFalse(truncated)
        self.assertEqual(info["elapsed_s"], 29.0)
        _, _, _, truncated, info = self._step(env, 30_010, wall_s=0.5)
        self.assertTrue(truncated)
        self.assertEqual(info["termination_reason"], "timeout")

    def test_countdown_does_not_count(self):
        env = self._env(max_episode_time_s=30.0)
        info = self._step(env, -2000, wall_s=0.1)[4]
        self.assertEqual(info["elapsed_s"], 0.0)

    def test_laps_add_up_and_reward_sees_the_lap(self):
        env = self._env(max_episode_time_s=50.0, auto_respawn_on_finish=True)
        env._client.wait_episode_ready.return_value = _make_step_state(track_progress=0.0, race_time_ms=-2000)
        _, _, _, truncated, info = self._step(env, 31_000, wall_s=3.1, finished=True, track_progress=1.0)
        self.assertFalse(truncated)
        self.assertEqual(info["elapsed_s"], 31.0)

        info = self._step(env, -1000, wall_s=0.1)[4]
        self.assertEqual(info["elapsed_s"], 31.0)

        _, _, _, truncated, info = self._step(env, 18_000, wall_s=1.8)
        self.assertFalse(truncated)
        self.assertEqual(info["elapsed_s"], 49.0)

        _, _, _, truncated, info = self._step(env, 20_000, wall_s=0.2)
        self.assertTrue(truncated)
        self.assertEqual(info["termination_reason"], "timeout")
        self.assertEqual(info["elapsed_s"], 51.0)
        calls = env._reward_calc.compute_with_components.call_args_list
        self.assertEqual([c.kwargs["elapsed_s"] for c in calls], [31.0, 0.0, 18.0, 20.0])

    def test_reset_clears_the_previous_episode(self):
        env = self._env()
        env._reward_calc = MagicMock()
        env._reward_calc.compute_with_components.return_value = (0.0, {})
        self._step(env, 40_000, wall_s=4.0)
        env._client.wait_episode_ready.return_value = _make_step_state(race_time_ms=40_000)
        with patch.object(env, "_build_obs", return_value=np.zeros(21, dtype=np.float32)):
            env.reset()
        self.assertEqual(self._step(env, 500, wall_s=0.1)[4]["elapsed_s"], 0.5)


class TestStaleClockAfterReset(_RaceTimeCase):
    """give_up() can lag, so the first states may still show the old race's time."""

    def _reset_on_stale_clock(self, **kwargs) -> TMNFEnv:
        env = self._env(**kwargs)
        env._reward_calc = MagicMock()
        env._reward_calc.compute_with_components.return_value = (0.0, {})
        env._client.wait_episode_ready.return_value = _make_step_state(race_time_ms=30_030)
        with patch.object(env, "_build_obs", return_value=np.zeros(21, dtype=np.float32)):
            env.reset()
        return env

    def test_stale_first_step_neither_times_out_nor_counts(self):
        env = self._reset_on_stale_clock(max_episode_time_s=30.0)
        _, _, _, truncated, info = self._step(env, 30_040, wall_s=0.1)
        self.assertFalse(truncated)
        self.assertAlmostEqual(info["elapsed_s"], 0.01)

        # The respawn takes effect: the old time is dropped, not banked as a lap.
        self.assertEqual(self._step(env, -2000, wall_s=0.1)[4]["elapsed_s"], 0.0)
        self.assertEqual(self._step(env, 12_000, wall_s=1.0)[4]["elapsed_s"], 12.0)

    def test_stale_clock_after_a_lap_respawn(self):
        env = self._env(max_episode_time_s=100.0, auto_respawn_on_finish=True)
        env._client.wait_episode_ready.return_value = _make_step_state(track_progress=0.0, race_time_ms=31_020)
        self._step(env, 31_000, wall_s=3.1, finished=True, track_progress=1.0)
        self._step(env, -2000, wall_s=0.1)
        self.assertEqual(self._step(env, 5000, wall_s=0.5)[4]["elapsed_s"], 36.0)


class TestWatchdog(_RaceTimeCase):
    def test_stalled_race_clock_ends_the_episode(self):
        env = self._env()
        self._step(env, 5000, wall_s=1.0)
        _, _, _, truncated, info = self._step(env, 5000, wall_s=59.0)
        self.assertFalse(truncated)
        _, _, terminated, truncated, info = self._step(env, 5000, wall_s=2.0)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["termination_reason"], "watchdog")

    def test_long_pause_between_steps_is_not_a_hang(self):
        env = self._env()
        self._step(env, 5000, wall_s=1.0)
        self.assertFalse(self._step(env, 9000, wall_s=600.0)[3])

    def test_no_state_from_the_game_ends_the_episode(self):
        env = self._env()
        env._last_step = StepState(state_data=_make_step_state().state_data, yaw_error=0.0, done=False)
        env._client.get_step_state.return_value = None
        with patch.object(env, "_build_obs", return_value=np.zeros(21, dtype=np.float32)):
            _, _, terminated, truncated, info = env.step(np.zeros(3, dtype=np.float32))
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["termination_reason"], "watchdog")


class TestClientTimeout(unittest.TestCase):
    def test_client_get_step_state_times_out(self):
        with patch("games.tmnf.clients.rl_client.Centerline", return_value=MagicMock()):
            client = RLClient(centerline_file="fake.npy")
        self.assertIsNone(client.get_step_state(timeout=0.01))
        state = StepState(state_data=MagicMock(), yaw_error=0.0, done=False)
        client._state_queue = queue.Queue(maxsize=1)
        client._state_queue.put(state)
        self.assertEqual(
            dataclasses.astuple(client.get_step_state(timeout=0.01))[1:], (0.0, False, False, 1, 0, 0, None, None)
        )


class TestLimitsAreRaceSeconds(unittest.TestCase):
    def test_make_env_does_not_divide_by_speed(self):
        with (
            patch("games.tmnf.env.RewardConfig.from_yaml", return_value=RewardConfig()),
            patch("games.tmnf.env.TMNFEnv") as env_cls,
        ):
            make_env("unused", speed=10.0, in_game_episode_s=30.0)
        self.assertEqual(env_cls.call_args.kwargs["max_episode_time_s"], 30.0)

    def test_probe_limit_follows_the_env_clock(self):
        for in_game, expected in ((True, 15.0), (False, 1.5)):
            env = MagicMock()
            env.time_limit_in_game_seconds = in_game
            env.get_episode_time_limit.return_value = expected
            env.reset.side_effect = RuntimeError("stop after the limit is set")
            with self.assertRaises(RuntimeError):
                _run_probes(env, [MagicMock()], 15.0, 10.0)
            self.assertEqual(env.set_episode_time_limit.call_args_list[0].args[0], expected)


if __name__ == "__main__":
    unittest.main()
