"""The tracked best lap: ``best_lap_trace.json.gz`` (issue #723). No game needed."""

import gzip
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

# Imported first: it stubs the Windows-only TMNF dependencies.
from test_tmnf_recording import _FakeGame, _make_env

from framework import discard, snapshot
from games.tmnf import best_lap, lap_trace
from games.tmnf.adapter import TMNFAdapter
from games.tmnf.best_lap import COLUMNS, FILE_NAME, STATE_NAME, BestLapTracker, LapCapture, read_best_lap

_DRIVE = np.array([-0.5, 1.0, 0.0], dtype=np.float32)
_BRAKE = np.array([0.0, 0.0, 1.0], dtype=np.float32)


def _lap(finish_ms: int | None, ticks: int = 5) -> LapCapture:
    lap = LapCapture()
    for i in range(ticks):
        lap.add(10 * i, 1.0 * i, 0.0, 2.0, 20.0, (True, False, -32768), 65536)
    lap.finish_time_ms = finish_ms
    return lap


def test_only_a_faster_lap_replaces_the_file_also_after_a_resume(tmp_path):
    tracker = BestLapTracker(tmp_path, meta={"track": "a03_centerline"})
    assert tracker.offer(_lap(20_000))
    written = (tmp_path / FILE_NAME).read_bytes()
    assert not tracker.offer(_lap(21_000))
    assert not tracker.offer(_lap(20_000))
    assert not tracker.offer(_lap(None))
    assert (tmp_path / FILE_NAME).read_bytes() == written
    tracker.step()
    tracker.step()
    tracker.end_episode()

    resumed = BestLapTracker(tmp_path)
    assert not resumed.offer(_lap(20_500))
    resumed.step()
    assert resumed.offer(_lap(19_000))
    saved = read_best_lap(tmp_path)
    assert (saved["lap_time_ms"], saved["episode"], saved["total_steps"]) == (19_000, 1, 3)


def test_file_schema(tmp_path):
    BestLapTracker(tmp_path, meta={"track": "a03_centerline"}).offer(_lap(40))
    with gzip.open(tmp_path / FILE_NAME, "rt") as f:
        saved = json.load(f)
    assert saved["schema"] == 1 and saved["track"] == "a03_centerline" and saved["lap_time_ms"] == 40
    assert "the game's own finish time" in saved["note"]
    assert saved["columns"] == list(COLUMNS)
    assert saved["samples"][1] == [10, 1.0, 0.0, 2.0, 20.0, -0.5, 1, 0]


def test_a_failed_write_leaves_the_old_file(tmp_path):
    tracker = BestLapTracker(tmp_path)
    tracker.offer(_lap(20_000))
    written = (tmp_path / FILE_NAME).read_bytes()

    def _open(path, mode, error):
        with open(path, mode) as f:
            f.write(b"half")
        raise error

    for error in (KeyboardInterrupt(), OSError("disk full")):
        with patch.object(best_lap, "open", lambda p, m, error=error: _open(p, m, error), create=True):
            if isinstance(error, OSError):
                assert not tracker.offer(_lap(10_000))
            else:
                with pytest.raises(KeyboardInterrupt):
                    tracker.offer(_lap(10_000))
        assert (tmp_path / FILE_NAME).read_bytes() == written
        assert [p.name for p in tmp_path.iterdir()] == [FILE_NAME]

    assert tracker.offer(_lap(10_000))  # the failed time was not taken as saved


def test_a_lap_over_the_cap_is_dropped_with_one_log_line(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(best_lap, "MAX_LAP_SAMPLES", 5)
    with caplog.at_level("INFO", logger=best_lap.logger.name):
        lap = _lap(1000, ticks=50)
    assert lap.too_long and not lap.samples
    assert len(caplog.records) == 1
    assert not BestLapTracker(tmp_path).offer(lap)
    assert not (tmp_path / FILE_NAME).exists()


def test_a_restarted_race_starts_the_lap_again():
    lap = _lap(None)
    lap.add(0, 9.0, 0.0, 0.0, 0.0, (False, False, 0), 65536)
    assert [row[1] for row in lap.samples] == [9.0]
    lap.add(-100, 1.0, 0.0, 0.0, 0.0, (False, False, 0), 65536)  # countdown: not kept
    assert len(lap.samples) == 1


def test_a_20_second_lap_is_small(tmp_path):
    rng = np.random.default_rng(0)
    lap = LapCapture()
    for i in range(2001):
        x, y, z = rng.uniform(0, 1000, 3)
        lap.add(10 * i, x, y, z, rng.uniform(0, 80), (True, False, int(rng.integers(-65536, 65536))), 65536)
    lap.finish_time_ms = 20_000
    BestLapTracker(tmp_path).offer(lap)
    assert (tmp_path / FILE_NAME).stat().st_size < 60_000  # random values: the worst case


# ---------------------------------------------------------------------------
# Through the env and the client, with record_episodes off
# ---------------------------------------------------------------------------


def _env(tmp: str, window: int = 1):
    env, game = _make_env(tmp, window=window)
    env._episode_writer = None
    env._client.recorder = None
    env._client._capture_laps = True
    env._best_lap = BestLapTracker(tmp)
    return env, game


def _finish_lap(env, game: _FakeGame, action: np.ndarray, at_ms: int) -> dict:
    """Drive until *at_ms* of race time with *action*, then cross the line."""
    env._client.set_action(action)
    while game.time_ms < at_ms:
        game.tick()
    env.step(action)
    game.time_ms, game.progress = at_ms, 1.0
    game.cross_line()
    return env.step(action)[4]


@pytest.mark.parametrize("window", [1, 3])
def test_every_lap_of_an_episode_is_considered(window):
    with tempfile.TemporaryDirectory() as tmp:
        env, game = _env(tmp, window=window)
        env.reset()
        assert _finish_lap(env, game, _DRIVE, 900)["finished"]
        first = read_best_lap(tmp)
        assert first["lap_time_ms"] == 900

        assert _finish_lap(env, game, _BRAKE, 1200)["finished"]  # slower
        assert read_best_lap(tmp)["lap_time_ms"] == 900

        _finish_lap(env, game, _BRAKE, 600)  # the third lap of the same episode
        saved = read_best_lap(tmp)
        assert saved["lap_time_ms"] == 600

        rows = [dict(zip(saved["columns"], row)) for row in saved["samples"]]
        times = [r["time_ms"] for r in rows]
        # One sample per tick, from the start of this lap to its finish.
        assert times == list(range(times[0], 601, 10))
        assert times[0] <= 10
        assert (rows[-1]["throttle"], rows[-1]["brake"], rows[-1]["steer"]) == (0, 1, 0.0)
        assert sum(r["brake"] for r in rows) > len(rows) / 2  # not the first lap's inputs
        first_rows = [dict(zip(first["columns"], row)) for row in first["samples"]]
        assert (first_rows[-1]["throttle"], first_rows[-1]["steer"]) == (1, -0.5)
        assert not (Path(tmp) / "recordings" / "state.json").exists()


def test_samples_hold_the_input_in_effect_at_their_time():
    with tempfile.TemporaryDirectory() as tmp:
        env, game = _env(tmp)
        env.reset()
        for i in range(12):
            env._client.set_action(_DRIVE if i % 4 < 2 else _BRAKE)
            game.tick()
        applied = dict(game.applied)  # input in effect during each tick
        for row in env._client._lap.samples:
            time_ms, _, _, _, _, steer, throttle, brake = row
            assert (bool(throttle), bool(brake), steer) == (
                applied[time_ms][0],
                applied[time_ms][1],
                pytest.approx(applied[time_ms][2] / 65536, abs=1e-3),
            )


def test_episode_counters_survive_a_resume(tmp_path):
    env, game = _env(str(tmp_path))
    env._max_episode_time_s = -1.0
    env.reset()
    game.tick()
    env.step(_DRIVE)
    assert json.loads((tmp_path / STATE_NAME).read_text()) == {"episodes": 1, "total_steps": 1}


def test_discard_and_snapshot_treat_it_as_part_of_the_policy(tmp_path):
    BestLapTracker(tmp_path).offer(_lap(20_000))
    BestLapTracker(tmp_path).end_episode()
    assert snapshot.is_essential(FILE_NAME) and snapshot.is_essential(STATE_NAME)

    set_dir = discard.discard_saved_policy(str(tmp_path / "policy_weights.yaml"))
    assert sorted(p.name for p in Path(set_dir).iterdir()) == sorted([FILE_NAME, STATE_NAME])
    assert read_best_lap(tmp_path) is None
    assert BestLapTracker(tmp_path).offer(_lap(30_000))  # a slower lap of the new policy counts


def test_the_race_trace_reads_it(tmp_path):
    line = lap_trace.load_centerline("a03_centerline")
    lap = LapCapture()
    for i in range(0, len(line), 3):
        lap.add(40 * i, line[i, 0], 0.0, line[i, 1], 50.0, (True, False, 16384), 65536)
    lap.finish_time_ms = 40 * i
    BestLapTracker(tmp_path).offer(lap)
    shown = lap_trace.tracked_lap(str(tmp_path), line)
    assert shown.lap_time_s == 40 * i / 1000
    assert shown.controls[0].tolist() == [0.25, 1.0, 0.0]
    assert np.abs(shown.offset).max() < 0.01


@pytest.mark.parametrize("track", [True, False])
def test_the_adapter_passes_track_best_lap_to_the_env(tmp_path, track):
    params = {"speed": 1.0, "in_game_episode_s": 1.0, "track_best_lap": track}
    spec = TMNFAdapter().build_game_spec("run", str(tmp_path), "w.yaml", "r.yaml", params, None)
    with patch("games.tmnf.env.make_env") as make_env:
        spec.make_env_fn()
    assert make_env.call_args.kwargs["track_best_lap"] is track
