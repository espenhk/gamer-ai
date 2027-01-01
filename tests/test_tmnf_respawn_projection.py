"""Track projection after a restart, on the shipped centrelines (issue #586).

Real ``RLClient``, ``StateData`` and ``Centerline``; only the game is faked.
"""

import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

# Imported first: it stubs the Windows-only TMNF dependencies.
import test_env_termination  # noqa: F401
from helpers import make_game_state

from games.tmnf.clients.rl_client import RLClient

_TRACKS = Path(__file__).resolve().parents[1] / "games" / "tmnf" / "tracks"


class _TrackGame:
    """A car on a real centreline; give_up() puts it back at the start."""

    def __init__(self, track: str, give_up_lag: int) -> None:
        self.client = RLClient(str(_TRACKS / f"{track}.npy"), auto_respawn_on_finish=True)
        self.points = np.load(_TRACKS / f"{track}.npy")
        self.index, self.time_ms, self.speed = 0, -100, 0.0
        self._lag, self._countdown = give_up_lag, None
        self.iface = MagicMock()
        self.iface.give_up.side_effect = self._give_up
        self.iface.get_simulation_state.side_effect = self._state

    def _give_up(self) -> None:
        self._countdown = self._lag

    def _state(self):
        position = tuple(float(v) for v in self.points[self.index])
        state = make_game_state(position=position, linear_speed=(self.speed, 0.0, 0.0))
        state.cp_data = MagicMock(cp_times=[MagicMock(time=self.time_ms)])
        return state

    def tick(self) -> None:
        if self._countdown == 0:
            self.index, self.time_ms, self.speed, self._countdown = 0, -100, 0.0, None
        elif self._countdown is not None:
            self._countdown -= 1
        self.client.on_run_step(self.iface, self.time_ms)
        self.time_ms += 10

    def read(self):
        return self.client.get_step_state(timeout=0.0)

    def drive_to_finish(self):
        """Start a race and drive the centreline until the finish state."""
        while not self.client._episode_ready.is_set():
            self.tick()
        self.client.wait_episode_ready()
        self.speed = 30.0
        for _ in range(len(self.points)):
            self.index = min(self.index + 3, len(self.points) - 1)
            if self.index == len(self.points) - 1:  # the line is at the end: the game reports it
                self.client.on_checkpoint_count_changed(self.iface, 1, 1)
            self.tick()
            state = self.read()
            if state.finished:
                return state
        raise AssertionError("no finish")


class TestRestartProjection(unittest.TestCase):
    def _assert_starts_at_the_start(self, game: _TrackGame) -> None:
        for _ in range(20):
            game.tick()
        while not game.client._episode_ready.is_set():
            game.tick()
        states = [game.client.wait_episode_ready()]
        for _ in range(3):
            game.tick()
            states.append(game.read())
        for state in states:
            self.assertLess(state.state_data.track_progress, 0.02)
            self.assertLess(abs(state.state_data.lateral_offset), 1.0)
            self.assertFalse(state.finished or state.done)

    def test_every_track(self):
        tracks = sorted(path.stem for path in _TRACKS.glob("*.npy"))
        self.assertEqual(len(tracks), 5)
        for track in tracks:
            for restart in ("lap", "reset"):
                for lag in (0, 3):
                    with self.subTest(track=track, restart=restart, give_up_lag=lag):
                        game = _TrackGame(track, lag)
                        game.drive_to_finish()  # the lap respawn is now pending
                        if restart == "reset":
                            game.client.request_respawn()
                        self._assert_starts_at_the_start(game)


if __name__ == "__main__":
    unittest.main()
