"""A slow RL thread must not lose an auto-respawned lap's finish (issue #577).

Real ``RLClient`` and ``TMNFEnv`` against the fake game of the recording tests;
"lag" is the number of game ticks that fire after the finish tick before the
env reads the state.
"""

import tempfile
import unittest

import numpy as np

# Imported first: it stubs the Windows-only TMNF dependencies.
from test_tmnf_recording import _FakeGame, _make_env

from games.tmnf.recording import iter_episodes
from games.tmnf.reward import RewardCalculator, RewardConfig

_DRIVE = np.array([0.0, 1.0, 0.0], dtype=np.float32)


def _env(tmp: str, **kwargs):
    env, game = _make_env(tmp, every_n_episodes=1, **kwargs)
    env._reward_calc = RewardCalculator(
        RewardConfig(
            finish_bonus=1000.0,
            finish_time_weight=-1.0,
            par_time_s=10.0,
            progress_weight=0.0,
            speed_weight=0.0,
            step_penalty=0.0,
            centerline_weight=0.0,
        )
    )
    return env, game


def _drive_to_finish(env, game: _FakeGame) -> None:
    """Finish a lap at race time 1000 ms without the env reading the state yet."""
    env.reset()
    env._client.set_action(_DRIVE)
    for _ in range(5):
        game.tick()
    env.step(_DRIVE)
    game.time_ms, game.progress = 1000, 1.0
    game.tick()


def _delay_give_up(game: _FakeGame, lag: int) -> None:
    """Make give_up() take effect only *lag* ticks after the call."""
    restart, real_tick = game.iface.give_up.side_effect, game.tick
    pending: list[int] = []
    game.iface.give_up.side_effect = lambda: pending.append(lag)

    def _tick():
        if pending and pending[0] == 0:
            pending.clear()
            restart()
        elif pending:
            pending[0] -= 1
        real_tick()

    game.tick = _tick


class TestLaggedFinish(unittest.TestCase):
    def test_finish_is_accounted_once_at_any_lag(self):
        for window in (1, 3):
            for lag in (0, 1, 2, 3, 20, 500):
                with self.subTest(window=window, lag=lag), tempfile.TemporaryDirectory() as tmp:
                    env, game = _env(tmp, window=window)
                    _drive_to_finish(env, game)
                    for _ in range(lag):
                        game.tick()

                    _, reward, terminated, truncated, info = env.step(_DRIVE)

                    self.assertFalse(terminated or truncated)
                    self.assertTrue(info["finished"])
                    self.assertEqual(info["laps_completed"], 1)
                    self.assertEqual(info["finish_time_s"], 1.0)
                    self.assertEqual(info["elapsed_s"], 1.0)
                    self.assertEqual(reward, 1000.0 + 9.0)  # bonus + 9 s under par
                    self.assertEqual(len(game.races), 2)  # reset() and the lap

                    # The next steps drive the new race and see no second finish.
                    for _ in range(3):
                        game.tick()
                    while env._client._state_queue.empty():
                        game.tick()
                    _, reward, _, _, info = env.step(_DRIVE)
                    self.assertFalse(info["finished"])
                    self.assertEqual((info["laps_completed"], reward), (1, 0.0))

                    env._max_episode_time_s = -1.0
                    game.tick()
                    while env._client._state_queue.empty():
                        game.tick()
                    env.step(_DRIVE)
                    (episode,) = list(iter_episodes(tmp))
                    self.assertEqual([r.finish_time_ms for r in episode.races], [1000, None])
                    self.assertEqual(episode.finish_time_ms, 1000)

    def test_keeping_up_respawns_on_the_next_tick(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, game = _env(tmp)
            _drive_to_finish(env, game)
            env._client.get_step_state(timeout=0.0)
            game.tick()
            self.assertEqual(len(game.races), 2)

    def test_finish_read_by_wait_episode_ready_releases_the_hold(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, game = _env(tmp)
            client = env._client
            client.request_respawn()
            while not client._episode_ready.is_set():
                game.tick()
            game.time_ms, game.progress = 1000, 1.0
            game.tick()  # the finish replaces the unread first state
            self.assertTrue(client.wait_episode_ready().finished)
            restarts = len(game.races)
            for _ in range(1000):
                game.tick()
            self.assertEqual(len(game.races), restarts + 1)

    def test_held_ticks_are_not_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, game = _env(tmp)
            _drive_to_finish(env, game)
            for _ in range(500):
                game.tick()
            env.step(_DRIVE)
            env._max_episode_time_s = -1.0
            game.tick()
            env.step(_DRIVE)
            (episode,) = list(iter_episodes(tmp))
            self.assertEqual(episode.races[0].end_time_ms, 1000)

    def test_reset_with_an_unread_finish_respawns(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, game = _env(tmp)
            _drive_to_finish(env, game)
            game.tick()
            env.reset()
            restarts = len(game.races)
            for _ in range(5):
                game.tick()
            _, _, _, _, info = env.step(_DRIVE)
            self.assertEqual((info["laps_completed"], len(game.races)), (0, restarts))


class TestStaleSecondFinish(unittest.TestCase):
    """Known bug, not fixed here (issue #587): the ``(2, True)`` case is wrong."""

    def test_late_give_up_on_a_car_stopped_past_the_line_counts_a_finish(self):
        for lag, counted in ((0, False), (1, False), (2, True)):
            with self.subTest(lag=lag), tempfile.TemporaryDirectory() as tmp:
                env, game = _env(tmp)
                _drive_to_finish(env, game)
                env._auto_respawn_on_finish = env._client._auto_respawn_on_finish = False
                env._client._finish_respawn_pending = False
                env.step(_DRIVE)  # episode over, car stopped past the finish line

                _delay_give_up(game, lag)
                env.reset()
                game.tick()
                self.assertEqual(env.step(_DRIVE)[4]["finished"], counted)


if __name__ == "__main__":
    unittest.main()
