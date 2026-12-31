"""Finishes and lap times come from the game's own finish report (issue #599).

Real ``RLClient`` and ``TMNFEnv`` against the fake game of the recording tests.
"""

import tempfile
import unittest

# Imported first (by test_tmnf_missed_finish): it stubs the Windows-only TMNF dependencies.
from test_tmnf_missed_finish import _DRIVE, _env

from games.tmnf.recording import iter_episodes


def _report_finish(game, cp_time_ms: int | None = None, current: int = 3) -> None:
    """The game's checkpoint callback, as it fires between two run steps."""
    state = game.iface.get_simulation_state.return_value
    state.cp_data.cp_times[-1].time = cp_time_ms
    game.client.on_checkpoint_count_changed(game.iface, current, 3)


def _drive(env, game, progress: float = 0.96) -> None:
    """Reset and drive until the last tick was at race time 990 ms."""
    env.reset()
    env._client.set_action(_DRIVE)
    game.tick()
    env.step(_DRIVE)
    game.time_ms, game.progress = 990, progress
    game.tick()


class TestGameFinish(unittest.TestCase):
    def test_lap_ends_on_the_report_with_the_game_time(self):
        for window in (1, 3):
            with self.subTest(window=window), tempfile.TemporaryDirectory() as tmp:
                env, game = _env(tmp, window=window)
                _drive(env, game)
                _report_finish(game, cp_time_ms=990)
                game.progress = 0.961
                game.tick()

                _, reward, terminated, truncated, info = env.step(_DRIVE)

                self.assertFalse(terminated or truncated)
                self.assertTrue(info["finished"])
                self.assertEqual(info["laps_completed"], 1)
                self.assertEqual(info["finish_time_s"], 0.99)
                self.assertAlmostEqual(reward, 1000.0 + 10.0 - 0.99)  # bonus + seconds under par
                self.assertEqual(len(game.races), 2)  # reset() and the lap

                env._max_episode_time_s = -1.0
                game.tick()
                while env._client._state_queue.empty():
                    game.tick()
                _, _, _, _, info = env.step(_DRIVE)
                self.assertFalse(info["finished"])  # the report does not carry over
                (episode,) = list(iter_episodes(tmp))
                self.assertEqual([r.finish_time_ms for r in episode.races], [990, None])

    def test_time_is_read_before_the_simulation_finish_is_prevented(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, game = _env(tmp)
            _drive(env, game)
            game.iface.reset_mock()
            _report_finish(game, cp_time_ms=1000)
            names = [c[0] for c in game.iface.mock_calls]
            self.assertLess(names.index("get_simulation_state"), names.index("prevent_simulation_finish"))

    def test_unusable_checkpoint_time_falls_back_to_the_tick_that_crossed(self):
        for cp_time in (-1, 0, 5000, None):
            with self.subTest(cp_time=cp_time), tempfile.TemporaryDirectory() as tmp:
                env, game = _env(tmp)
                _drive(env, game)
                with self.assertLogs("games.tmnf.clients.rl_client", "WARNING"):
                    _report_finish(game, cp_time_ms=cp_time)
                game.tick()
                self.assertEqual(env.step(_DRIVE)[4]["finish_time_s"], 1.0)

    def test_finish_stays_until_a_lagging_reader_gets_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, game = _env(tmp)
            env._auto_respawn_on_finish = env._client._auto_respawn_on_finish = False
            _drive(env, game)
            _report_finish(game, cp_time_ms=990)
            for _ in range(20):
                game.tick()
            _, _, terminated, _, info = env.step(_DRIVE)
            self.assertTrue(terminated)
            self.assertEqual(info["finish_time_s"], 0.99)

    def test_earlier_checkpoints_are_not_a_finish(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, game = _env(tmp)
            _drive(env, game)
            _report_finish(game, cp_time_ms=990, current=2)
            game.tick()
            self.assertFalse(env.step(_DRIVE)[4]["finished"])

    def test_report_while_restarting_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, game = _env(tmp)
            _drive(env, game)
            env._client.request_respawn()
            game.tick()  # give_up(); the old race may still cross the line
            _report_finish(game, cp_time_ms=990)
            self.assertFalse(env._client.wait_episode_ready().finished)
            game.tick()
            self.assertFalse(env.step(_DRIVE)[4]["finished"])


class TestProgressFallback(unittest.TestCase):
    def test_threshold_still_finishes_without_a_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, game = _env(tmp)
            _drive(env, game)
            game.progress = 0.98
            game.tick()
            with self.assertNoLogs("games.tmnf.clients.rl_client", "WARNING"):
                info = env.step(_DRIVE)[4]
            self.assertTrue(info["finished"])
            self.assertEqual(info["finish_time_s"], 1.0)


if __name__ == "__main__":
    unittest.main()
