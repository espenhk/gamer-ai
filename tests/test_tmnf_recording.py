"""Tests for TMNF episode input recording (issue #561). No game needed."""

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

# Stub the Windows-only TMNF deps only where missing (see test_env_termination.py).
for _name in ("tminterface", "tminterface.client", "tminterface.interface", "tminterface.structs"):
    try:
        __import__(_name)
    except ImportError:
        sys.modules[_name] = types.ModuleType(_name)
if not hasattr(sys.modules["tminterface.client"], "Client"):
    sys.modules["tminterface.client"].Client = type("Client", (), {})
if not hasattr(sys.modules["tminterface.interface"], "TMInterface"):
    sys.modules["tminterface.interface"].TMInterface = MagicMock
for _name in ("cv2", "win32", "win32.win32gui", "mss"):
    try:
        __import__(_name)
    except ImportError:
        sys.modules[_name] = MagicMock()

from helpers import make_state_data

from games.tmnf import recording
from games.tmnf.env import TMNFEnv
from games.tmnf.recording import (
    RECORDING_DIRNAME,
    EpisodeRecord,
    EpisodeWriter,
    RaceRecord,
    RaceRecorder,
    RecordingConfig,
    export_scripts,
    iter_episodes,
    states_to_script,
)
from games.tmnf.reward import RewardConfig


def _apply_script(script: str, time_ms: int) -> tuple[bool, bool, int]:
    """Input state a replay of *script* has in effect at *time_ms*."""
    accel, brake, steer = False, False, 0
    for line in script.splitlines():
        parts = line.split()
        if int(parts[0]) > time_ms:
            break
        if parts[1] == "steer":
            steer = int(parts[2])
        elif parts[2] == "up":
            accel = parts[1] == "press"
        else:
            brake = parts[1] == "press"
    return accel, brake, steer


class _FakeGame:
    """Ticks an RLClient and remembers what the game is driven with each tick."""

    def __init__(self, client) -> None:
        self.client = client
        self.time_ms = -200
        self.progress = 0.0
        self.input = [False, False, 0]
        self.applied: dict[int, tuple] = {}  # current race: time -> input in effect
        self.races: list[dict[int, tuple]] = []
        self.iface = MagicMock()
        self.iface.set_input_state.side_effect = self._set
        self.iface.give_up.side_effect = self._restart

    def _set(self, accelerate=None, brake=None, steer=None):
        for i, value in enumerate((accelerate, brake, steer)):
            if value is not None:
                self.input[i] = value

    def _restart(self):
        self.races.append(self.applied)
        self.applied, self.time_ms, self.progress = {}, -210, 0.0

    def report_finish(self, cp_time_ms: int | None, current: int = 3) -> None:
        """The game's checkpoint callback, as it fires between two run steps."""
        self.iface.get_simulation_state.return_value.cp_data.cp_times[-1].time = cp_time_ms
        self.client.on_checkpoint_count_changed(self.iface, current, 3)

    def cross_line(self) -> None:
        """The tick at time_ms, before which the game reported the finish at that time."""
        self.client._last_race_time_ms = self.time_ms - 10
        self.report_finish(self.time_ms)
        self.tick()

    def tick(self):
        self.applied[self.time_ms] = tuple(self.input)
        data = make_state_data(track_progress=self.progress, speed=(0.0, 0.0, 0.0))
        with (
            patch("games.tmnf.clients.rl_client.StateData", return_value=data),
            patch.object(self.client, "_compute_yaw_error", return_value=0.0),
        ):
            self.client.on_run_step(self.iface, self.time_ms)
        self.time_ms += 10
        if self.time_ms > 0:
            self.progress = min(1.0, self.progress + 0.001)


def _make_env(experiment_dir: str, window: int = 1, **config) -> tuple[TMNFEnv, _FakeGame]:
    writer = EpisodeWriter(experiment_dir, RecordingConfig(**config))
    with (
        patch("games.tmnf.clients.rl_client.Centerline", return_value=MagicMock()),
        patch("games.tmnf.env.TMInterface", return_value=MagicMock(running=False)),
        patch("games.tmnf.clients.rl_client.RLClient.wait_registered", return_value=True),
    ):
        env = TMNFEnv(
            reward_config=RewardConfig(track_name="test_track"),
            max_episode_time_s=60.0,
            action_window_ticks=window,
            episode_writer=writer,
        )
    client = env._client
    game = _FakeGame(client)
    real_wait = client.wait_episode_ready

    def _wait():
        while not client._episode_ready.is_set():
            game.tick()
        return real_wait()

    client.wait_episode_ready = _wait
    env._reward_calc = MagicMock()
    env._reward_calc.compute_with_components.return_value = (1.5, {})
    return env, game


class TestEpisodeRoundTrip(unittest.TestCase):
    def test_recorded_script_reproduces_applied_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, game = _make_env(tmp, window=3, every_n_episodes=1, trace_every_ticks=5)
            env.reset()
            rng = np.random.default_rng(0)
            for _ in range(120):
                action = np.array([rng.uniform(-1, 1), rng.integers(2), rng.integers(2)], dtype=np.float32)
                env._client.set_action(action)
                game.tick()
                while env._client._state_queue.empty():
                    game.tick()  # transit ticks of the action window emit no state
                env.step(action)
            game.progress = 1.0
            game.cross_line()  # a finish forces a commit and a state in any window phase
            env._auto_respawn_on_finish = False  # end the episode on this finish
            env._client._finish_respawn_pending = False
            _, _, terminated, _, _ = env.step(np.zeros(3, dtype=np.float32))
            self.assertTrue(terminated)

            (episode,) = list(iter_episodes(tmp))
            (race,) = episode.races
            self.assertEqual(episode.termination_reason, "finish")
            self.assertEqual(episode.track, "test_track")
            self.assertEqual(episode.episode_steps, 121)
            self.assertEqual(episode.env_step, 121)
            self.assertAlmostEqual(episode.reward, 121 * 1.5)
            self.assertTrue(episode.code_version)
            self.assertEqual(episode.finish_time_ms, race.end_time_ms)
            self.assertTrue(race.finished)
            self.assertTrue(race.script)
            for time_ms, applied in game.applied.items():
                if 0 <= time_ms <= race.end_time_ms:
                    self.assertEqual(_apply_script(race.script, time_ms), applied, f"t={time_ms}")
            self.assertEqual([row[0] for row in race.trace[:3]], [0, 50, 100])
            self.assertEqual(len(race.trace[0]), len(recording.TRACE_COLUMNS))

    def test_auto_respawn_lap_is_a_separate_race(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, game = _make_env(tmp, every_n_episodes=1)
            env.reset()
            drive = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            env._client.set_action(drive)
            for _ in range(5):
                game.tick()
            env.step(drive)
            game.progress = 1.0
            game.cross_line()
            env.step(drive)  # lap: the env waits through the respawn
            env._max_episode_time_s = -1.0  # time out now; this fake lap ends at race time <= 0
            game.tick()
            env.step(drive)

            (episode,) = list(iter_episodes(tmp))
            self.assertEqual(len(episode.races), 2)
            self.assertEqual([r.finished for r in episode.races], [True, False])
            # The second race starts from neutral inputs at time 0 again.
            self.assertEqual(_apply_script(episode.races[1].script, 100), (True, False, 0))

    def test_nothing_captured_after_snapshot_until_next_episode(self):
        recorder = RaceRecorder()
        recorder.new_episode()
        recorder.record_input(10, True, False, 0)
        recorder.snapshot(recorder.race_id, 100)
        recorder.record_input(120, False, True, 0)
        recorder.record_tick(130, make_state_data())
        self.assertEqual(recorder.snapshot(recorder.race_id, 200), ([], 0))


class TestRaceRecorder(unittest.TestCase):
    def test_script_format(self):
        script = states_to_script([(0, True, False, 0), (50, True, False, -65536), (90, False, True, -65536)])
        self.assertEqual(script, "0 press up\n50 steer -65536\n90 rel up\n90 press down\n")

    def test_countdown_inputs_collapse_to_time_zero(self):
        recorder = RaceRecorder()
        recorder.new_episode()
        recorder.record_input(-100, False, True, 0)
        recorder.record_input(-20, True, False, 100)
        (race,), _ = recorder.snapshot(recorder.race_id, 50)
        self.assertEqual(race.script, "0 press up\n0 steer 100\n")

    def test_clock_going_backwards_restarts_the_race(self):
        recorder = RaceRecorder()
        recorder.new_episode()
        recorder.record_tick(9000, make_state_data())
        recorder.record_input(9010, True, False, 0)
        recorder.record_tick(-100, make_state_data(track_progress=0.1))
        recorder.record_input(20, False, True, 0)
        (race,), _ = recorder.snapshot(recorder.race_id, 100)
        self.assertEqual(race.script, "20 press down\n")
        self.assertEqual(race.max_progress, 0.1)

    def test_buffers_are_bounded(self):
        recorder = RaceRecorder(trace_every_ticks=1)
        recorder.new_episode()
        with (
            patch.object(recording, "MAX_INPUT_STATES", 3),
            patch.object(recording, "MAX_TRACE_SAMPLES", 2),
            patch.object(recording, "MAX_RACES_PER_EPISODE", 2),
        ):
            for _ in range(4):
                recorder.new_race()
            for i in range(10):
                recorder.record_tick(i * 10, make_state_data())
                recorder.record_input(i * 10, i % 2 == 0, False, 0)
            races, dropped = recorder.snapshot(recorder.race_id, 1000)
        self.assertEqual((len(races), dropped), (3, 2))
        self.assertTrue(races[-1].truncated)
        self.assertEqual(len(races[-1].trace), 2)
        self.assertEqual(len(races[-1].script.splitlines()), 3)


def _record(progress: float = 0.0, finish_ms: int | None = None, script: str = "0 press up\n") -> EpisodeRecord:
    race = RaceRecord(
        script=script,
        end_time_ms=1000,
        finished=finish_ms is not None,
        finish_time_ms=finish_ms,
        max_progress=progress,
    )
    return EpisodeRecord(0, 0, 0, 0.0, progress, finish_ms, "crash", "t", "v", 10.0, 1, races=[race])


class TestEpisodeWriter(unittest.TestCase):
    def test_sampling_keeps_every_nth_and_improvements(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer = EpisodeWriter(tmp, RecordingConfig(every_n_episodes=10, chunk_episodes=2))
            progress = [0.2, 0.1, 0.1, 0.5] + [0.1] * 7 + [1.0, 0.1]
            finish = [None] * 11 + [30_000, None]
            for p, f in zip(progress, finish):
                writer.add(_record(p, f), episode_steps=5)
            kept = {e.episode: e.kept_because for e in iter_episodes(tmp)}
        self.assertEqual(list(kept), [0, 3, 10, 11])
        self.assertEqual(kept[0], ["progress", "sample"])
        self.assertEqual(kept[3], ["progress"])
        self.assertEqual(kept[10], ["sample"])
        self.assertEqual(kept[11], ["progress", "finish_time"])

    def test_resume_continues_indices_and_bests(self):
        with tempfile.TemporaryDirectory() as tmp:
            EpisodeWriter(tmp, RecordingConfig(every_n_episodes=1)).add(_record(0.5), 7)
            writer = EpisodeWriter(tmp, RecordingConfig(every_n_episodes=1))
            writer.add(_record(0.4), 3)
            episodes = list(iter_episodes(tmp))
        self.assertEqual([(e.episode, e.env_step) for e in episodes], [(0, 7), (1, 10)])
        self.assertEqual(episodes[1].kept_because, ["sample"])

    def test_resume_when_state_lags_the_chunks(self):
        """Killed between writing the episode and saving state.json."""
        with tempfile.TemporaryDirectory() as tmp:
            config = RecordingConfig(every_n_episodes=1)
            writer = EpisodeWriter(tmp, config)
            writer.add(_record(0.5), 7)
            with patch.object(writer, "_save_state"):
                writer.add(_record(0.4), 3)
            EpisodeWriter(tmp, config).add(_record(0.3), 2)
            episodes = [(e.episode, e.env_step) for e in iter_episodes(tmp)]
        self.assertEqual(episodes, [(0, 7), (1, 10), (2, 12)])

    def test_resume_with_lost_or_unreadable_state(self):
        for damage in (Path.unlink, lambda p: p.write_text("{not json")):
            with tempfile.TemporaryDirectory() as tmp:
                config = RecordingConfig(every_n_episodes=1, chunk_episodes=2)
                writer = EpisodeWriter(tmp, config)
                for progress in (0.1, 0.5, 0.2, 0.3):  # both series
                    writer.add(_record(progress), 1)
                damage(Path(tmp) / RECORDING_DIRNAME / "state.json")
                EpisodeWriter(tmp, config).add(_record(0.1), 1)
                episodes = [(e.episode, e.env_step) for e in iter_episodes(tmp)]
            self.assertEqual(episodes, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)])

    def test_failed_write_does_not_hide_later_episodes(self):
        real_open = open

        def _disk_full(path, mode):
            f = real_open(path, mode)
            write = f.write

            def _partial(blob):
                write(blob[: len(blob) // 2])
                raise OSError("No space left on device")

            f.write = _partial
            return f

        with tempfile.TemporaryDirectory() as tmp:
            writer = EpisodeWriter(tmp, RecordingConfig(every_n_episodes=1))
            writer.add(_record(0.0), 1)
            with (
                patch("games.tmnf.recording.open", _disk_full, create=True),
                self.assertLogs("games.tmnf.recording", "WARNING"),
            ):
                self.assertFalse(writer.add(_record(0.0), 1))
            writer.add(_record(0.0), 1)
            writer.add(_record(0.0), 1)
            with self.assertLogs("games.tmnf.recording", "WARNING"):
                episodes = [e.episode for e in iter_episodes(tmp)]
        self.assertEqual(episodes, [0, 2, 3])

    def test_size_cap_thins_samples_and_keeps_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = RecordingConfig(every_n_episodes=1, chunk_episodes=1, max_mb=4000 / 1024 / 1024)
            writer = EpisodeWriter(tmp, config)
            for _ in range(60):
                writer.add(_record(0.0), 1)
            files = list((Path(tmp) / RECORDING_DIRNAME).glob("*.gz"))
            episodes = [e.episode for e in iter_episodes(tmp)]
            self.assertLessEqual(sum(f.stat().st_size for f in files), 4000)
        self.assertLess(len(episodes), 60)
        self.assertEqual(episodes[0], 0)
        self.assertEqual(episodes[-1], 59)
        self.assertTrue(any(10 < e < 50 for e in episodes))

    def test_stops_when_nothing_can_be_evicted(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer = EpisodeWriter(tmp, RecordingConfig(max_mb=1e-6))
            self.assertFalse(writer.add(_record(0.5), 1))
            self.assertEqual(list(iter_episodes(tmp)), [])

    def test_truncated_chunk_is_tolerated(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer = EpisodeWriter(tmp, RecordingConfig(every_n_episodes=1))
            writer.add(_record(0.5), 1)
            writer.add(_record(0.5), 1)
            (path,) = (Path(tmp) / RECORDING_DIRNAME).glob("sample_*.gz")
            data = path.read_bytes()
            path.write_bytes(data[: len(data) * 3 // 4])  # cut into the second member
            with self.assertLogs("games.tmnf.recording", "WARNING"):
                episodes = [e.episode for e in iter_episodes(tmp)]
        self.assertEqual(episodes, [0])


class TestExportScripts(unittest.TestCase):
    def test_one_script_per_episode_plus_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer = EpisodeWriter(tmp, RecordingConfig(every_n_episodes=1))
            multi = _record(0.3, script="0 press down\n")
            multi.races.insert(0, RaceRecord("0 press up\n", 900, True, 800, 1.0))
            writer.add(multi, 1)
            writer.add(_record(0.2), 1)
            manifest = export_scripts(tmp, Path(tmp) / "out")
            entries = json.loads(manifest.read_text())["episodes"]
            first = (manifest.parent / entries[0]["script"]).read_text()
        self.assertEqual(first, "0 press up\n")  # the finished race, not the longer-listed one
        self.assertEqual([e["episode"] for e in entries], [0, 1])
        self.assertEqual([e["improved"] for e in entries], [True, False])
        self.assertEqual((entries[0]["finished"], entries[0]["end_time_ms"]), (True, 900))


class TestRecordingConfig(unittest.TestCase):
    def test_off_by_default(self):
        self.assertIsNone(RecordingConfig.from_training_params({}))

    def test_reads_keys_and_validates(self):
        config = RecordingConfig.from_training_params({"record_episodes": True, "record_every_n_episodes": 3})
        self.assertEqual(config.every_n_episodes, 3)
        with self.assertRaises(ValueError):
            RecordingConfig.from_training_params({"record_episodes": True, "record_max_mb": 0})


if __name__ == "__main__":
    unittest.main()
