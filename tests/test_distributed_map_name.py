"""Distributed grid search resolves each combo's track/map as a local grid search does (issue #728).

Real coordinator, worker and grid_search code; the worker runs in a thread, not a
subprocess, so that the StarCraft II client can be faked.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest

import distributed.worker as worker
import grid_search
from distributed.coordinator import Coordinator
from distributed.protocol import ComboSpec, combo_to_dict
from framework.game_adapter import GAME_ADAPTERS
from games.sc2.obs_spec import get_spec

#: The worker here is a thread, which the coordinator cannot see exit, so no grid is waited for without a limit.
_TIMEOUT_S = 60.0  # the end-to-end grids, which train
_SHORT_TIMEOUT_S = 8.0  # the per-game cases, under a second each; all must fit in the CI job
_WORKER_THREAD = "grid-worker"
_REPO_GAMES = Path(__file__).resolve().parents[1] / "games"


def _enter(monkeypatch, directory: Path) -> None:
    """Work in *directory*, where experiments/ is written; master configs are read relative to it."""
    directory.mkdir(exist_ok=True)
    (directory / "games").symlink_to(_REPO_GAMES)
    monkeypatch.chdir(directory)


def _run_with_thread_worker(
    monkeypatch, tmp_path, game: str, combos: list, names: list, track_override=None, timeout=_TIMEOUT_S
):
    """``grid_search._run_distributed`` with its one local worker run in a thread."""
    threads: list[threading.Thread] = []
    errors: list[BaseException] = []
    coordinators: list[Coordinator] = []

    class _Recorded(Coordinator):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            coordinators.append(self)

    def launch(*, coordinator_port, token, **_kwargs):
        thread = threading.Thread(
            target=worker.run_worker,
            args=(f"http://127.0.0.1:{coordinator_port}", token, "w"),
            kwargs=dict(
                heartbeat_interval=60.0,
                no_interrupt=True,
                re_initialize=False,
                pending_dir=str(tmp_path / "pending"),
            ),
            name=_WORKER_THREAD,
            daemon=True,
        )
        threads.append(thread)
        thread.start()
        return []

    def join_workers(_procs):
        # Called while the coordinator still answers: a worker that finds it gone fails only after minutes.
        for thread in threads:
            thread.join(10.0)

    def run():
        try:
            results.extend(
                grid_search._run_distributed(
                    GAME_ADAPTERS[game](),
                    combos,
                    names,
                    track_override,
                    token="t",
                    port=0,
                    heartbeat_timeout=60.0,
                    bind_host="127.0.0.1",
                    allow_non_lan=False,
                    game_name=game,
                    monitor_username="u",
                    monitor_password="p",
                    max_attempts=1,
                )
            )
        except BaseException as exc:
            errors.append(exc)

    monkeypatch.setattr(grid_search, "Coordinator", _Recorded)
    monkeypatch.setattr(grid_search, "_launch_local_workers", launch)
    monkeypatch.setattr(grid_search, "_stop_local_workers", join_workers)
    results: list = []
    runner = threading.Thread(target=run, daemon=True)
    runner.start()
    runner.join(timeout)
    hung = runner.is_alive()
    if hung:
        for coord in coordinators:
            coord._done_event.set()  # releases wait_for_all; _run_distributed stops the coordinator
        runner.join(15.0)
    assert not hung, "the distributed grid did not finish"
    assert not any(thread.is_alive() for thread in threads), "the worker did not exit"
    if errors:
        raise errors[0]
    [coord] = coordinators
    return results, coord


def _experiment_folders() -> set[str]:
    """Folders under experiments/ that hold weights or results."""
    return {
        str(path.parent)
        for pattern in ("policy_weights.yaml", "experiment_data.json")
        for path in Path("experiments").rglob(pattern)
    }


class _FakeSC2Client:
    """Stands in for ``SC2Client``: one-step episodes, observations of the preset's size."""

    map_names: list[str] = []

    def __init__(self, *, map_name, obs_spec_preset, **_kwargs):
        type(self).map_names.append(map_name)
        self._obs = np.zeros(get_spec(map_name, preset=obs_spec_preset).dim, dtype=np.float32)
        self.last_fn_idx = 0
        self.last_was_deferred = False
        self.last_was_extreme_random = False

    def reset(self):
        return self._obs, {"score": 0.0}

    def step(self, _action):
        return self._obs, 0.0, True, {"score": 1.0}

    def save_replay(self, *_args, **_kwargs):
        return None

    def close(self):
        pass


_SC2_PARAMS = {
    "map_name": "MoveToBeacon",
    "policy_type": "sc2_genetic",
    "n_sims": 1,
    "in_game_episode_s": 5.0,
    "policy_params": {"population_size": 2, "elite_k": 1, "eval_episodes": 1},
}

_GYM_PARAMS = {"map_name": "CartPole-v1", "policy_type": "genetic", "n_sims": 1, "in_game_episode_s": 1.0}


def _local_and_distributed(monkeypatch, tmp_path, game, params):
    combos = [{"training_params": dict(params), "reward_params": {}}]
    names = ["g__mx0p1"]
    monkeypatch.setattr(grid_search, "sleep", lambda _s: None)

    _enter(monkeypatch, tmp_path / "local")
    grid_search._run_local(GAME_ADAPTERS[game](), combos, names, None, no_interrupt=True, re_initialize=False)
    local = _experiment_folders()
    _FakeSC2Client.map_names = []

    _enter(monkeypatch, tmp_path / "distributed")
    results, coord = _run_with_thread_worker(monkeypatch, tmp_path, game, combos, names)
    assert coord.failed_runs() == {}
    return local, _experiment_folders(), results, coord


def test_sc2_worker_gets_the_map_name_the_local_grid_uses(monkeypatch, tmp_path):
    monkeypatch.setattr("games.sc2.env.SC2Client", _FakeSC2Client)
    built = []
    adapter = type(GAME_ADAPTERS["sc2"]())
    build_game_spec = adapter.build_game_spec

    def record(self, *args):
        spec = build_game_spec(self, *args)
        built.append(spec)
        return spec

    monkeypatch.setattr(adapter, "build_game_spec", record)

    local, distributed, results, coord = _local_and_distributed(monkeypatch, tmp_path, "sc2", _SC2_PARAMS)

    assert set(_FakeSC2Client.map_names) == {"MoveToBeacon"}
    assert {spec.obs_spec.dim for spec in built} == {get_spec("MoveToBeacon").dim}
    assert local == {
        "experiments/sc2/sc2_genetic/MoveToBeacon/g/mx0p1",
        "experiments/sc2/sc2_genetic/MoveToBeacon/g/mx0p1/results",
    }
    assert distributed == local
    [(_, data)] = results
    assert data.track == "sc2_MoveToBeacon"
    # The monitor still names the track.
    assert [run["track"] for run in coord._build_monitor_status_payload()["runs"]] == ["sc2_MoveToBeacon"]


def test_gym_classic_distributed_run_uses_the_local_folders(monkeypatch, tmp_path):
    local, distributed, _, _ = _local_and_distributed(monkeypatch, tmp_path, "gym_classic", _GYM_PARAMS)

    assert "experiments/gym_classic/genetic/CartPole-v1/g/mx0p1" in local
    assert distributed == local


#: A track/map setting other than the default for every game that reads one from training_params.
_MAP_SETTINGS = {
    "tmnf": {"track": "b05_centerline"},
    "iracing": {"track": "spa"},
    "assetto": {"track": "monza"},
    "sc2": {"map_name": "DefeatRoaches"},
    "atari": {"map_name": "ALE/Pong-v5"},
    "minerl": {"map_name": "MineRLTreechop-v0"},
    "vizdoom": {"map_name": "defend_the_center"},
    "gym_classic": {"map_name": "Acrobot-v1"},
    "gym_mujoco": {"map_name": "Walker2d-v5"},
}


@pytest.mark.parametrize("track_override", [None, "Simple64"])
@pytest.mark.parametrize("game", sorted(GAME_ADAPTERS))
def test_worker_passes_adapters_the_local_track_override(monkeypatch, tmp_path, game, track_override):
    """The worker must call its adapter with what ``_run_local`` would: no label in place of the override."""
    _enter(monkeypatch, tmp_path)
    params = {"policy_type": "genetic", **_MAP_SETTINGS.get(game, {})}
    seen = []
    setup = grid_search._setup_experiment_dir

    def record_then_stop(adapter, name, t, r, override, **kwargs):
        paths = setup(adapter, name, t, r, override, **kwargs)
        seen.append((override, paths[0]))
        if threading.current_thread().name == _WORKER_THREAD:
            raise RuntimeError("far enough: the game itself is not needed")
        return paths

    monkeypatch.setattr(grid_search, "_setup_experiment_dir", record_then_stop)
    combos = [{"training_params": params, "reward_params": {}}]
    # The one combo fails, so the grid has no results to summarise.
    with pytest.raises(RuntimeError, match="far enough"):
        _run_with_thread_worker(monkeypatch, tmp_path, game, combos, ["g"], track_override, timeout=_SHORT_TIMEOUT_S)

    local_dir = GAME_ADAPTERS[game]().experiment_dir("g", params, track_override)
    assert seen == [(track_override, local_dir)] * 2  # coordinator, then worker


def test_the_monitor_label_is_not_sent_to_workers():
    """A worker that is not updated builds ``ComboSpec(**received)``, which fails on an unknown field."""
    spec = ComboSpec(name="n", track="", training_params={}, reward_params={}, label="sc2_MoveToBeacon")

    assert set(combo_to_dict(spec)) == {
        "name",
        "track",
        "training_params",
        "reward_params",
        "game",
        "attempt",
        "run_id",
    }
