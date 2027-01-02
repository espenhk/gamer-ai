"""Finishes around a restart: none lost (issue #577), none made up (issue #587).

Real ``RLClient`` and ``TMNFEnv`` against the fake game of the recording tests.
In the first class "lag" is the number of game ticks that fire after the finish
tick before the env reads the state; in the others it is the number of ticks by
which give_up() takes effect late.
"""

import random
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from helpers import make_state_data

# Imported first: it stubs the Windows-only TMNF dependencies.
from test_tmnf_recording import _FakeGame, _make_env

from games.tmnf.clients.rl_client import _RESTART_WAIT_TICKS, RLClient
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
    game.cross_line()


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
            game.cross_line()  # the finish replaces the unread first state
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


def _freeze_clock(game: _FakeGame) -> None:
    """Hold the race clock until the race restarts; ticks keep coming."""
    real_tick, held, races = game.tick, game.time_ms, len(game.races)

    def _tick():
        real_tick()
        if len(game.races) == races:
            game.time_ms = held

    game.tick = _tick


# 500: the longest delay measured on the real game.  The last one outlasts the wait.
_LATE = (0, 1, 2, 3, 5, 50, 200, 500, _RESTART_WAIT_TICKS + 50)


class TestLateGiveUp(unittest.TestCase):
    """States from before the restart never count as the new episode (issue #587)."""

    def test_reset_of_a_car_stopped_past_the_line_counts_no_finish(self):
        for window in (1, 3):
            for lag in _LATE:
                with self.subTest(window=window, lag=lag), tempfile.TemporaryDirectory() as tmp:
                    env, game = _env(tmp, window=window)
                    _drive_to_finish(env, game)
                    env._auto_respawn_on_finish = env._client._auto_respawn_on_finish = False
                    env._client._finish_respawn_pending = False
                    env.step(_DRIVE)  # episode over, car stopped past the finish line

                    _delay_give_up(game, lag)
                    env.reset()
                    self.assertLessEqual(env._last_step.race_time_ms, 0)
                    self.assertEqual(env._last_step.state_data.track_progress, 0.0)
                    game.tick()
                    while env._client._state_queue.empty():
                        game.tick()
                    info = env.step(_DRIVE)[4]
                    self.assertFalse(info["finished"])
                    self.assertLess(info["elapsed_s"], 0.5)

    def test_unchanged_clock_is_not_a_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, game = _env(tmp)
            _drive_to_finish(env, game)
            env._auto_respawn_on_finish = env._client._auto_respawn_on_finish = False
            env._client._finish_respawn_pending = False
            env.step(_DRIVE)  # episode over, car stopped past the finish line

            _freeze_clock(game)  # at 1010 ms
            _delay_give_up(game, 3)
            env.reset()

            self.assertLessEqual(env._last_step.race_time_ms, 0)
            self.assertEqual(env._last_step.state_data.track_progress, 0.0)

    def test_lap_respawn_counts_the_lap_once(self):
        for lag in _LATE:
            with self.subTest(lag=lag), tempfile.TemporaryDirectory() as tmp:
                env, game = _env(tmp)
                _drive_to_finish(env, game)
                _delay_give_up(game, lag)

                _, reward, _, _, info = env.step(_DRIVE)
                self.assertEqual((info["laps_completed"], reward), (1, 1009.0))
                self.assertLessEqual(env._last_step.race_time_ms, 0)

                game.tick()
                _, reward, _, _, info = env.step(_DRIVE)
                self.assertFalse(info["finished"])
                self.assertEqual((info["laps_completed"], reward, len(game.races)), (1, 0.0, 2))


def _client_and_game() -> tuple[RLClient, _FakeGame]:
    with patch("games.tmnf.clients.rl_client.Centerline", return_value=MagicMock()):
        client = RLClient(centerline_file="fake.npy")
    return client, _FakeGame(client)


def _ticks_until_ready(client: RLClient, game: _FakeGame) -> int:
    """Request a restart and count the game ticks until the episode is ready."""
    client.request_respawn()
    for ticks in range(1, 3 * _RESTART_WAIT_TICKS):
        game.tick()
        if client._episode_ready.is_set():
            return ticks
    raise AssertionError("the episode never became ready")


class TestRestartWait(unittest.TestCase):
    def test_restart_at_any_race_time(self):
        # None: the first reset of a session, before the client has seen a tick.
        for race_time_ms in (None, -150, 0, 1000):
            for lag in _LATE:
                with self.subTest(race_time_ms=race_time_ms, lag=lag):
                    client, game = _client_and_game()
                    if race_time_ms is not None:
                        _ticks_until_ready(client, game)
                        game.time_ms = race_time_ms
                        game.tick()
                    _delay_give_up(game, lag)

                    ticks = _ticks_until_ready(client, game)

                    state = client.wait_episode_ready()
                    self.assertLessEqual(state.race_time_ms, -150)
                    self.assertEqual(ticks, lag + 2)  # the give_up() tick and the first new one

    def test_give_up_is_repeated_when_the_clock_never_goes_back(self):
        client, game = _client_and_game()
        game.time_ms = -210  # give_up() on the first tick of a race
        with self.assertLogs("games.tmnf.clients.rl_client", "WARNING"):
            ticks = _ticks_until_ready(client, game)
        self.assertEqual(ticks, _RESTART_WAIT_TICKS + 2)
        self.assertEqual(client.wait_episode_ready().race_time_ms, -200)
        self.assertEqual(game.iface.give_up.call_count, 2)

    def test_old_race_is_never_handed_over_when_give_up_does_nothing(self):
        client, game = _client_and_game()
        game.time_ms = 1000
        game.iface.give_up.side_effect = None
        client.request_respawn()
        with self.assertLogs("games.tmnf.clients.rl_client", "WARNING"):
            for _ in range(2 * _RESTART_WAIT_TICKS + 5):
                game.tick()
        self.assertTrue(client._state_queue.empty())
        self.assertEqual(game.iface.give_up.call_count, 3)
        with self.assertRaisesRegex(RuntimeError, r"did not restart the race \(called 3 times\)"):
            client.wait_episode_ready(timeout=0.0)

    def test_respawn_requested_while_a_tick_is_declaring_ready(self):
        client, game = _client_and_game()
        game.iface.set_input_state.side_effect = lambda **_: client.request_respawn()
        game.tick()
        self.assertFalse(client._episode_ready.is_set())
        self.assertTrue(client._state_queue.empty())


class TestInputWhileWaiting(unittest.TestCase):
    """No throttle or steering, and the brake only until the car stops (issue #600)."""

    def _tick(self, client, game, speed: float) -> tuple:
        data = make_state_data(speed=(speed, 0.0, 0.0))
        with (
            patch("games.tmnf.clients.rl_client.StateData", return_value=data),
            patch.object(client, "_compute_yaw_error", return_value=0.0),
        ):
            client.on_run_step(game.iface, game.time_ms)
        game.time_ms += 10
        return tuple(game.input)

    def test_neutral_until_the_restart_shows(self):
        braking, neutral = (False, True, 0), (False, False, 0)
        for recorder in (None, MagicMock()):
            # Speeds during the wait, and the input expected after each tick.
            for speeds, inputs in (
                # stops, then rolls: the brake is not applied again
                ((20.0, 10.0, 0.2, 3.0), (braking, braking, neutral, neutral)),
                # already reversing: braking would speed it up
                ((4.0, 5.0, 3.0), (braking, neutral, neutral)),
            ):
                with self.subTest(recorder=recorder is not None, speeds=speeds):
                    client, game = _client_and_game()
                    client.recorder = recorder
                    game.iface.give_up.side_effect = None  # still pending
                    game.time_ms, game.input = 1000, [True, False, 500]
                    client.request_respawn()

                    self.assertEqual(self._tick(client, game, speeds[0]), braking)  # the give_up() tick
                    self.assertEqual(tuple(self._tick(client, game, v) for v in speeds), inputs)


class _DrivingGame(_FakeGame):
    """Moves only under throttle, stops at once on the brake, restarts late."""

    def __init__(self, client, rng: random.Random) -> None:
        super().__init__(client)
        self.rng = rng
        self.countdown: int | None = None
        self.restarts_asked = 0
        self.iface.give_up.side_effect = self._ask_restart

    def _ask_restart(self) -> None:
        self.restarts_asked += 1
        self.countdown = self.rng.randrange(6)

    def tick(self) -> None:
        if self.countdown == 0:
            self.countdown = None
            self._restart()
        elif self.countdown is not None:
            self.countdown -= 1
        accel, brake, _ = self.input
        moving = accel and not brake and self.time_ms > 0
        data = make_state_data(track_progress=self.progress, speed=(20.0 if moving else 0.0, 0.0, 0.0))
        if self.progress >= 1.0 and self.client._running and self.client._game_finish_ms is None:
            self.report_finish(self.time_ms)  # the line is at the end of this track
        with (
            patch("games.tmnf.clients.rl_client.StateData", return_value=data),
            patch.object(self.client, "_compute_yaw_error", return_value=0.0),
        ):
            self.client.on_run_step(self.iface, self.time_ms)
        self.time_ms += 10
        if moving:
            self.progress = min(1.0, self.progress + 0.02)


class TestThreadedRestarts(unittest.TestCase):
    """A real game thread (about 1 ms a tick), a reader with random delays."""

    def test_every_lap_counts_once_and_no_episode_starts_stale(self):
        rng = random.Random(0)
        with tempfile.TemporaryDirectory() as tmp:
            env, _ = _make_env(tmp, every_n_episodes=1)
            client = env._client
            del client.wait_episode_ready  # the real one: the thread does the ticking
            game = _DrivingGame(client, random.Random(1))
            stop = threading.Event()
            errors: list[BaseException] = []

            def _run() -> None:
                try:
                    while not stop.is_set():
                        game.tick()
                        time.sleep(0.001)
                except BaseException as exc:  # surfaced by the test thread
                    errors.append(exc)

            thread = threading.Thread(target=_run, daemon=True)
            thread.start()
            resets = laps = 0
            try:
                for episode in range(30):
                    respawn = episode % 2 == 0
                    env._auto_respawn_on_finish = client._auto_respawn_on_finish = respawn
                    client.set_action(np.zeros(3, dtype=np.float32))  # hold still until read
                    time.sleep(rng.random() * 0.005)
                    env.reset()
                    resets += 1
                    self.assertEqual(env._last_step.state_data.track_progress, 0.0, episode)
                    wanted, done, info = (2 if respawn else 1), 0, {}
                    for _ in range(2000):
                        time.sleep(rng.random() * 0.005)
                        _, _, terminated, truncated, info = env.step(_DRIVE)
                        self.assertFalse(truncated, episode)
                        if info["finished"]:
                            done += 1
                            # 50 driving ticks: a finish at the start would be far shorter.
                            self.assertGreaterEqual(info["finish_time_s"], 0.45, episode)
                        if done == wanted or terminated:
                            break
                    self.assertEqual(done, wanted, episode)
                    self.assertEqual(info["laps_completed"], wanted if respawn else 0, episode)
                    laps += wanted if respawn else 0
            finally:
                stop.set()
                thread.join(timeout=5.0)
            self.assertEqual(errors, [])
            self.assertEqual(game.restarts_asked, resets + laps)


if __name__ == "__main__":
    unittest.main()
