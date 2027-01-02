"""Finishes and lap times come from the game's own finish report (issue #599).

Real ``RLClient`` and ``TMNFEnv`` against the fake game of the recording tests.
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from helpers import make_game_state

# Imported first (by test_tmnf_missed_finish): it stubs the Windows-only TMNF dependencies.
from test_tmnf_missed_finish import _DRIVE, _env

from games.tmnf.best_lap import BestLapTracker, read_best_lap
from games.tmnf.recording import iter_episodes
from games.tmnf.reward import RewardConfig
from games.tmnf.track import Centerline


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
                game.report_finish(cp_time_ms=990)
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

    def test_best_lap_takes_the_game_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, game = _env(tmp)
            env._client._capture_laps = True
            env._best_lap = BestLapTracker(tmp)
            env.reset()
            env._client.set_action(_DRIVE)
            game.tick()
            env.step(_DRIVE)
            game.time_ms, game.progress = 990, 0.96
            game.tick()
            game.report_finish(cp_time_ms=990)
            game.tick()  # t = 1000, the tick that sees the report
            env.step(_DRIVE)
            self.assertEqual(read_best_lap(tmp)["lap_time_ms"], 990)

    def test_time_is_read_before_the_simulation_finish_is_prevented(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, game = _env(tmp)
            _drive(env, game)
            game.iface.reset_mock()
            game.report_finish(cp_time_ms=1000)
            names = [c[0] for c in game.iface.mock_calls]
            self.assertLess(names.index("get_simulation_state"), names.index("prevent_simulation_finish"))

    def test_unusable_checkpoint_time_falls_back_to_the_tick_that_crossed(self):
        for cp_time in (-1, 0, 5000, None):
            with self.subTest(cp_time=cp_time), tempfile.TemporaryDirectory() as tmp:
                env, game = _env(tmp)
                _drive(env, game)
                with self.assertLogs("games.tmnf.clients.rl_client", "WARNING"):
                    game.report_finish(cp_time_ms=cp_time)
                game.tick()
                self.assertEqual(env.step(_DRIVE)[4]["finish_time_s"], 1.0)

    def test_finish_stays_until_a_lagging_reader_gets_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, game = _env(tmp)
            env._auto_respawn_on_finish = env._client._auto_respawn_on_finish = False
            _drive(env, game)
            game.report_finish(cp_time_ms=990)
            for _ in range(20):
                game.tick()
            _, _, terminated, _, info = env.step(_DRIVE)
            self.assertTrue(terminated)
            self.assertEqual(info["finish_time_s"], 0.99)

    def test_earlier_checkpoints_are_not_a_finish(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, game = _env(tmp)
            _drive(env, game)
            game.report_finish(cp_time_ms=990, current=2)
            game.tick()
            self.assertFalse(env.step(_DRIVE)[4]["finished"])

    def test_report_while_restarting_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, game = _env(tmp)
            _drive(env, game)
            env._client.request_respawn()
            game.tick()  # give_up(); the old race may still cross the line
            game.iface.get_simulation_state.reset_mock()
            game.report_finish(cp_time_ms=990)
            game.iface.get_simulation_state.assert_not_called()
            self.assertFalse(env._client.wait_episode_ready().finished)
            game.tick()
            self.assertFalse(env.step(_DRIVE)[4]["finished"])


def _finish_lap(env, game, order: str, last_tick_ms: int) -> tuple[float, dict]:
    """Cross the line after the tick at *last_tick_ms*, with progress also past 0.98."""
    game.time_ms, game.progress = last_tick_ms, 0.96
    game.tick()
    if order == "threshold_first":
        game.progress = 0.98
        game.tick()
        game.report_finish(cp_time_ms=last_tick_ms + 10)
        game.tick()
    else:
        game.report_finish(cp_time_ms=last_tick_ms)
        game.progress = 0.98 if order == "same_tick" else 0.961
        game.tick()
        if order == "report_first":
            game.progress = 0.98
            game.tick()
    _, reward, _, _, info = env.step(_DRIVE)
    return reward, info


class TestOneFinishPerLap(unittest.TestCase):
    def test_both_signals_count_each_of_two_laps_once(self):
        for window in (1, 3, 5):
            for order in ("report_first", "same_tick", "threshold_first"):
                with self.subTest(window=window, order=order), tempfile.TemporaryDirectory() as tmp:
                    env, game = _env(tmp, window=window)
                    env.reset()
                    env._client.set_action(_DRIVE)
                    late_ms = 10 if order == "threshold_first" else 0
                    for lap, last_tick_ms in enumerate((990, 890), start=1):
                        finish_ms = last_tick_ms + late_ms
                        reward, info = _finish_lap(env, game, order, last_tick_ms)
                        self.assertTrue(info["finished"])
                        self.assertEqual(info["laps_completed"], lap)
                        self.assertEqual(info["finish_time_s"], finish_ms / 1000.0)
                        self.assertAlmostEqual(reward, 1010.0 - finish_ms / 1000.0)

                        game.tick()
                        while env._client._state_queue.empty():
                            game.tick()
                        _, reward, _, _, info = env.step(_DRIVE)
                        self.assertFalse(info["finished"])
                        self.assertEqual((info["laps_completed"], reward), (lap, 0.0))

                    env._max_episode_time_s = -1.0
                    game.tick()
                    while env._client._state_queue.empty():
                        game.tick()
                    env.step(_DRIVE)
                    (episode,) = list(iter_episodes(tmp))
                    self.assertEqual([r.finish_time_ms for r in episode.races], [990 + late_ms, 890 + late_ms, None])

    def test_second_report_keeps_the_first_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, game = _env(tmp)
            _drive(env, game)
            game.report_finish(cp_time_ms=990)
            game.report_finish(cp_time_ms=1000)
            game.tick()
            self.assertEqual(env.step(_DRIVE)[4]["finish_time_s"], 0.99)

    def test_report_after_the_finish_was_handed_over_is_not_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, game = _env(tmp)
            _drive(env, game)
            game.report_finish(cp_time_ms=990)
            game.tick()  # finished; the restart waits for the reader
            game.iface.get_simulation_state.reset_mock()
            game.report_finish(cp_time_ms=1000)
            game.iface.get_simulation_state.assert_not_called()


class TestProgressAloneDoesNotFinish(unittest.TestCase):
    """As on A02, where 0.98 of the centre line lies before the finish line."""

    def test_the_lap_runs_on_until_the_report(self):
        for window in (1, 3):
            with self.subTest(window=window), tempfile.TemporaryDirectory() as tmp:
                env, game = _env(tmp, window=window)
                _drive(env, game)
                game.progress = 0.98
                game.tick()
                for progress in (0.985, 0.99):
                    info = env.step(_DRIVE)[4]
                    self.assertEqual((info["finished"], len(game.races)), (False, 1))  # not restarted
                    game.progress = progress
                    game.tick()
                    while env._client._state_queue.empty():
                        game.tick()
                env.step(_DRIVE)
                game.report_finish(cp_time_ms=game.time_ms - 10)
                finish_ms = game.time_ms - 10
                game.tick()
                while env._client._state_queue.empty():
                    game.tick()
                info = env.step(_DRIVE)[4]
                self.assertTrue(info["finished"])
                self.assertEqual((info["laps_completed"], info["finish_time_s"]), (1, finish_ms / 1000.0))

    def test_a_lap_that_ends_before_the_line_is_no_finish(self):
        """Cut off by the episode limit past 0.98, also as the second lap."""
        for laps in (0, 1):
            with self.subTest(laps=laps), tempfile.TemporaryDirectory() as tmp:
                env, game = _env(tmp)
                env.reset()
                env._client.set_action(_DRIVE)
                if laps:
                    _finish_lap(env, game, "report_first", 990)
                    game.tick()
                    while env._client._state_queue.empty():
                        game.tick()
                    env.step(_DRIVE)
                game.time_ms, game.progress = 800, 0.99
                env._max_episode_time_s = 0.5
                game.tick()
                _, _, terminated, truncated, info = env.step(_DRIVE)
                self.assertEqual((terminated, truncated), (False, True))
                self.assertFalse(info["finished"])
                self.assertEqual(info["laps_completed"], laps)
                self.assertEqual(info["termination_reason"], "timeout")
                (episode,) = list(iter_episodes(tmp))
                self.assertEqual([r.finish_time_ms for r in episode.races], [990, None][1 - laps :])


class TestBesideTheGate(unittest.TestCase):
    """Past 0.98, and past the end of the centre line, with no report (issue #632)."""

    def test_no_finish_no_bonus_no_lap_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, game = _env(tmp)
            env._client._capture_laps = True
            env._best_lap = BestLapTracker(tmp)
            _drive(env, game)
            for progress in (0.98, 1.0):
                game.progress = progress
                game.tick()
                _, reward, terminated, truncated, info = env.step(_DRIVE)
                self.assertEqual((info["finished"], info["finish_time_s"], reward), (False, None, 0.0))
                self.assertFalse(terminated or truncated)
            game.time_ms = 20_000  # long after the end of the centre line
            game.tick()
            env._max_episode_time_s = 10.0
            _, reward, terminated, truncated, info = env.step(_DRIVE)
            self.assertEqual((terminated, truncated, reward), (False, True, 0.0))
            self.assertEqual((info["finished"], info["termination_reason"]), (False, "timeout"))
            self.assertEqual((info["laps_completed"], len(game.races)), (0, 1))  # never restarted
            (episode,) = list(iter_episodes(tmp))
            self.assertEqual([r.finish_time_ms for r in episode.races], [None])
            self.assertIsNone(episode.finish_time_ms)
            self.assertIsNone(read_best_lap(tmp))


class TestEndOfTheCentreline(unittest.TestCase):
    """A real centre line, 100 m along z: its end is an edge like its sides (issue #632)."""

    def _drive_past(self, tmp: str, z_m: float, report: bool) -> tuple:
        line = Path(tmp) / "line.npy"
        np.save(line, np.array([[0.0, 0.0, float(z)] for z in range(0, 101, 2)], dtype=np.float32))
        env, game = _env(tmp)
        env._client.centerline = Centerline(str(line))
        position = [0.0]

        def _state():
            state = make_game_state(position=(0.0, 0.0, position[0]), linear_speed=(0.0, 0.0, 0.0))
            state.cp_data = MagicMock(cp_times=[MagicMock(time=game.time_ms)])
            return state

        def _tick():
            game.client.on_run_step(game.iface, game.time_ms)
            game.time_ms += 10

        game.iface.get_simulation_state.side_effect = _state
        game.tick = _tick
        env.reset()
        env._client.set_action(_DRIVE)
        game.time_ms = 980  # a tick of the running race, at the start of the line
        game.tick()
        env.step(_DRIVE)
        game.time_ms, position[0] = 990, z_m
        if report:
            game.client.on_checkpoint_count_changed(game.iface, 3, 3)
        game.tick()
        return env.step(_DRIVE), env

    def test_past_the_end_without_a_report_is_a_crash(self):
        limit = RewardConfig().crash_threshold_m
        with tempfile.TemporaryDirectory() as tmp:
            (_, reward, terminated, _, info), env = self._drive_past(tmp, 100.0 + limit + 1.0, report=False)
            self.assertEqual((terminated, info["termination_reason"]), (True, "crash"))
            self.assertEqual((info["finished"], info["finish_time_s"], reward), (False, None, 0.0))
            self.assertNotIn("finish_time_source", info)

    def test_just_past_the_end_goes_on(self):
        with tempfile.TemporaryDirectory() as tmp:
            (_, _, terminated, truncated, info), _ = self._drive_past(tmp, 110.0, report=False)
            self.assertFalse(terminated or truncated or info["finished"])
            self.assertEqual(info["track_progress"], 1.0)

    def test_a_finish_just_before_the_end_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            (_, _, _, _, info), _ = self._drive_past(tmp, 99.0, report=True)
            self.assertEqual((info["finished"], info["laps_completed"]), (True, 1))
            self.assertEqual(info["finish_time_source"], "game")


if __name__ == "__main__":
    unittest.main()
