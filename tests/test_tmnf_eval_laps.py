"""``main.py --eval`` for TMNF: laps recorded with a saved model (issue #723). No game needed.

The real ``TMNFEnv`` and ``RLClient`` drive the fake game of the recording
tests, moved along the A03 centre line, and the real CLI trains and evaluates.
The SAC case needs stable-baselines3 and is skipped without it.
"""

import dataclasses
import importlib
import json
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import yaml
from helpers import make_state_data

# Imported first: it stubs the Windows-only TMNF dependencies.
from test_tmnf_recording import _FakeGame

import main
from games.tmnf import lap_trace
from games.tmnf.best_lap import FILE_NAME, STATE_NAME, BestLapTracker, LapCapture, read_best_lap
from games.tmnf.clients.rl_client import RLClient
from games.tmnf.recording import iter_episodes

_CONFIG = Path("games/tmnf/config")
_LINE = np.load("games/tmnf/tracks/a03.npy")


class _Lapping(_FakeGame):
    """Drives the A03 centre line, one lap in about a second of race time."""

    def tick(self):
        self.applied[self.time_ms] = tuple(self.input)
        position = _LINE[int(self.progress * (len(_LINE) - 1))]
        data = make_state_data(
            position=tuple(float(v) for v in position),
            track_progress=self.progress,
            speed=(20.0 if self.time_ms > 0 else 0.0, 0.0, 0.0),
        )
        if self.progress >= 1.0 and self.client._running and self.client._game_finish_ms is None:
            self.report_finish(self.time_ms)  # the line is at the end of this centre line
        with (
            patch("games.tmnf.clients.rl_client.StateData", return_value=data),
            patch.object(self.client, "_compute_yaw_error", return_value=0.0),
        ):
            self.client.on_run_step(self.iface, self.time_ms)
        self.time_ms += 10
        if self.time_ms > 0:
            self.progress = min(1.0, self.progress + 0.01)


@contextmanager
def _fake_tmnf():
    """The Windows-only pieces replaced by a game that ticks while the env waits."""
    games: dict[RLClient, _Lapping] = {}
    wait_ready, get_state = RLClient.wait_episode_ready, RLClient.get_step_state

    def _game(client):
        return games.setdefault(client, _Lapping(client))

    def _wait(client, timeout=None):
        while not client._episode_ready.is_set():
            _game(client).tick()
        return wait_ready(client, timeout)

    def _state(client, timeout=None):
        while client._state_queue.empty():
            _game(client).tick()
        return get_state(client, 0.0)

    with (
        patch("games.tmnf.clients.rl_client.Centerline", return_value=MagicMock(length_m=1500.0)),
        patch("games.tmnf.env.TMInterface", return_value=MagicMock(running=False)),
        patch.object(RLClient, "wait_registered", return_value=True),
        patch.object(RLClient, "wait_episode_ready", _wait),
        patch.object(RLClient, "get_step_state", _state),
    ):
        yield


def _experiment(root: Path, policy_type: str, **policy_params) -> Path:
    directory = root / "run"
    directory.mkdir()
    params = yaml.safe_load((_CONFIG / "training_params.yaml").read_text())
    params.update(policy_type=policy_type, policy_params=policy_params, in_game_episode_s=2.5, n_sims=1, n_lidar_rays=0)
    (directory / "training_params.yaml").write_text(yaml.safe_dump(params))
    reward = yaml.safe_load((_CONFIG / "reward_config.yaml").read_text())
    reward.update(track_name="a03_centerline", centerline_path="games/tmnf/tracks/a03_centerline.npy")
    (directory / "reward_config.yaml").write_text(yaml.safe_dump(reward))
    return directory


def _main(directory: Path, *args: str) -> None:
    with patch.object(sys, "argv", ["main.py", str(directory), "--game", "tmnf", *args]), _fake_tmnf():
        main.main()


def _tree(directory: Path) -> dict[str, bytes]:
    return {str(p.relative_to(directory)): p.read_bytes() for p in sorted(directory.rglob("*")) if p.is_file()}


def _check_eval(directory: Path, before: dict, model: str) -> dict:
    after = _tree(directory)
    assert {name: after.get(name) for name in before} == before  # nothing changed or removed
    added = set(after) - set(before)
    assert added and all(name.startswith("eval_laps/") for name in added)
    (run_dir,) = (directory / "eval_laps").iterdir()
    result = json.loads((run_dir / f"eval_{model}.json").read_text())
    episodes = list(iter_episodes(run_dir))
    assert len(episodes) == result["summary"]["episodes"] == 2
    laps = [r for e in episodes for r in e.races if r.finish_time_ms is not None]
    assert result["summary"]["laps_finished"] == len(laps) >= 2
    assert result["summary"]["best_lap_s"] == min(r.finish_time_ms for r in laps) / 1000
    assert laps[0].trace and laps[0].script
    assert (run_dir / lap_trace.PLOT_NAME).stat().st_size > 0
    tracked = read_best_lap(run_dir)
    assert tracked["lap_time_ms"] == min(r.finish_time_ms for r in laps)
    return result


def test_sac_training_records_controls_and_eval_records_laps(tmp_path):
    pytest.importorskip("stable_baselines3")
    directory = _experiment(
        tmp_path,
        "sac",
        seed=0,
        total_timesteps=800,
        buffer_size=1000,
        learning_starts=50,
        batch_size=16,
        hidden_sizes=[8],
        checkpoint_freq=100,
    )
    saved: list = []
    # The module the adapter will import: test_analytics_no_matplotlib replaces it.
    analytics = importlib.import_module("games.tmnf.analytics")
    real_save = analytics.save_experiment_results

    def _save(data, results_dir):
        saved.append(dataclasses.asdict(data))
        real_save(data, results_dir)

    with patch.object(analytics, "save_experiment_results", _save):
        _main(directory, "--no-interrupt")
    assert (directory / "results" / lap_trace.PLOT_NAME).stat().st_size > 0

    tracked = read_best_lap(directory)
    assert tracked["track"] == "a03_centerline" and tracked["samples"]
    sims = saved[0]["greedy_sims"]
    assert sims and all(sum(s["throttle_counts"]) == s["total_steps"] for s in sims)
    traced = [s["trace"] for s in sims if s["trace"]]
    assert traced
    for trace in traced:
        assert len(trace["time_ms"]) == len(trace["pos_x"]) == len(trace["throttle_state"])
        assert trace["throttle_every"] == 2
        assert all(a in (0, 1) and b in (0, 1) and -1 <= steer <= 1 for a, b, steer in trace["throttle_state"])

    before = _tree(directory)
    assert not any(name.startswith(("recordings/", "eval_laps/")) for name in before)
    assert any(name.endswith("_sb3_replay_buffer.pkl") for name in before)

    _main(directory, "--eval", "--num-episodes", "2")
    result = _check_eval(directory, before, "final")
    assert result["action_selection"]


def test_numpy_champion_eval_leaves_the_experiment_alone(tmp_path):
    directory = _experiment(tmp_path, "hill_climbing")
    shutil.copy(_CONFIG / "policy_weights.yaml", directory / "policy_weights.yaml")
    before = _tree(directory)
    _main(directory, "--eval", "--num-episodes", "2")
    _check_eval(directory, before, "champion")


# ---------------------------------------------------------------------------
# --re-initialize and --bc leave the saved policy's best lap alone
# ---------------------------------------------------------------------------


def _saved_lap(directory: Path, lap_time_ms: int) -> bytes:
    """A saved policy's best lap, 777 episodes in."""
    (directory / STATE_NAME).write_text(json.dumps({"episodes": 777, "total_steps": 99_999}))
    lap = LapCapture()
    lap.add(0, 0.0, 0.0, 0.0, 0.0, (False, False, 0), 65536)
    lap.finish_time_ms = lap_time_ms
    assert BestLapTracker(directory).offer(lap)
    return (directory / FILE_NAME).read_bytes()


# The fake game's laps take about 980 ms: slower than 900, faster than 5000.
@pytest.mark.parametrize("old_ms", [900, 5000])
def test_re_initialize_moves_the_old_best_lap_untouched_and_starts_afresh(tmp_path, old_ms):
    directory = _experiment(tmp_path, "hill_climbing")
    params = yaml.safe_load((directory / "training_params.yaml").read_text())
    params.update(probe_s=2.5, cold_restarts=1, cold_sims=1)
    (directory / "training_params.yaml").write_text(yaml.safe_dump(params))
    shutil.copy(_CONFIG / "policy_weights.yaml", directory / "policy_weights.yaml")
    old = _saved_lap(directory, old_ms)

    _main(directory, "--no-interrupt", "--re-initialize")

    (moved,) = (directory / "discarded").iterdir()
    assert (moved / FILE_NAME).read_bytes() == old
    assert json.loads((moved / STATE_NAME).read_text())["episodes"] == 777
    new = read_best_lap(directory)
    assert 900 < new["lap_time_ms"] < 5000
    assert new["episode"] < 777
    assert json.loads((directory / STATE_NAME).read_text())["episodes"] < 777


@pytest.mark.parametrize("succeeds", [False, True])
def test_bc_does_not_record_the_demonstrators_laps(tmp_path, succeeds):
    directory = _experiment(tmp_path, "hill_climbing")
    params = yaml.safe_load((directory / "training_params.yaml").read_text())
    # The failing run stops after a finished lap (about 100 steps) but short of the three it wants.
    params.update(bc_n_demo_laps=1 if succeeds else 3, bc_max_demo_steps=100_000 if succeeds else 150)
    (directory / "training_params.yaml").write_text(yaml.safe_dump(params))
    shutil.copy(_CONFIG / "policy_weights.yaml", directory / "policy_weights.yaml")
    old = _saved_lap(directory, 5000)

    if succeeds:
        _main(directory, "--bc")
        (moved,) = (directory / "discarded").iterdir()
        assert (moved / FILE_NAME).read_bytes() == old
        assert not (directory / FILE_NAME).exists()
    else:
        with pytest.raises((SystemExit, ValueError), match="bc_max_demo_steps"):
            _main(directory, "--bc")
        assert (directory / FILE_NAME).read_bytes() == old
        assert json.loads((directory / STATE_NAME).read_text())["episodes"] == 777
