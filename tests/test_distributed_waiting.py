"""When a distributed grid search stops waiting (issues #737 and #747).

Real coordinator and worker code on free loopback ports. Every wait here is
bounded: the defects covered were waits that never ended.
"""

from __future__ import annotations

import io
import json
import socket
import subprocess
import sys
import threading
import time
import types
import urllib.request
from pathlib import Path

import pytest
import yaml

import distributed.coordinator as coordinator_module
import distributed.worker as worker
import grid_search
from distributed.coordinator import Coordinator
from distributed.protocol import ComboSpec, ResultPayload, experiment_to_json, result_to_dict
from framework.analytics import ExperimentData
from framework.game_adapter import GAME_ADAPTERS

_TOKEN = "t"
_BOUND_S = 20.0  # a wait that should end takes a few seconds at most
_GRACE_S = 1.0
_GYM_PARAMS = {"map_name": "CartPole-v1", "policy_type": "genetic", "n_sims": 1, "in_game_episode_s": 1.0}


class _Background:
    """A call on a daemon thread, with what it returned or raised."""

    def __init__(self, fn, *args, **kwargs):
        self.result = self.error = None

        def run():
            try:
                self.result = fn(*args, **kwargs)
            except BaseException as exc:
                self.error = exc

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def ended_within(self, seconds: float) -> bool:
        self.thread.join(seconds)
        return not self.thread.is_alive()


@pytest.fixture
def grace(monkeypatch):
    # raising=False: without the fix the test must fail by running out of time, not here.
    monkeypatch.setattr(coordinator_module, "LOCAL_EXIT_GRACE_S", _GRACE_S, raising=False)


@pytest.fixture
def coordinators(monkeypatch):
    """Every coordinator a test starts; stopping one also releases its wait_for_all."""
    started: list[Coordinator] = []
    start = Coordinator.start

    def record(self):
        start(self)
        started.append(self)

    monkeypatch.setattr(Coordinator, "start", record)
    yield started
    for coord in started:
        coord.stop()


def _coordinator(n_combos: int = 1, bc_files: dict[str, str] | None = None, **kwargs) -> Coordinator:
    combos = [
        ComboSpec(name=f"c{i}", track="", training_params={}, reward_params={}, bc_files=bc_files)
        for i in range(n_combos)
    ]
    coord = Coordinator(combos, token=_TOKEN, port=0, bind_host="127.0.0.1", **kwargs)
    coord.start()
    return coord


def _request(coord: Coordinator, path: str, body: dict | None = None, worker_id: str | None = "remote") -> bytes:
    headers = {"Authorization": f"Bearer {_TOKEN}"}
    if worker_id is not None:
        headers["X-Worker-Id"] = worker_id
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{coord.port}{path}", data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.read()


def _result(name: str) -> dict:
    data = ExperimentData(
        experiment_name=name,
        probe_results=[],
        cold_start_restarts=[],
        greedy_sims=[],
        probe_floor=None,
        weights_file="",
        reward_config_file="",
        training_params=dict(_GYM_PARAMS),
        timings={"start": "2000-01-01 00:00:00", "end": "2000-01-01 00:00:01", "total_s": 1.0, "greedy_s": 1.0},
        track="gym_classic_CartPole-v1",
    )
    return result_to_dict(ResultPayload(name=name, data_json=experiment_to_json(data)))


def _enter(monkeypatch, tmp_path):
    (tmp_path / "games").symlink_to(Path(grid_search.__file__).with_name("games"))
    monkeypatch.chdir(tmp_path)


def _run_grid(names: list[str]):
    combos = [{"training_params": dict(_GYM_PARAMS), "reward_params": {}} for _ in names]
    return _Background(
        grid_search._run_distributed,
        GAME_ADAPTERS["gym_classic"](),
        combos,
        names,
        None,
        token=_TOKEN,
        port=0,
        heartbeat_timeout=60.0,
        bind_host="127.0.0.1",
        allow_non_lan=False,
        game_name="gym_classic",
        monitor_username="u",
        monitor_password="p",
    )


# ---------------------------------------------------------------------------
# #737: the coordinator
# ---------------------------------------------------------------------------


def test_grid_stops_when_every_local_worker_exits_before_taking_work(monkeypatch, tmp_path, grace, coordinators, capfd):
    _enter(monkeypatch, tmp_path)
    # A worker that cannot start: this package shadows distributed/ in the subprocess only.
    (tmp_path / "distributed").mkdir()
    (tmp_path / "distributed" / "__init__.py").write_text("")
    (tmp_path / "distributed" / "worker.py").write_text(
        "import sys\nprint('cannot import the game: marker-737', file=sys.stderr)\nsys.exit(3)\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))

    run = _run_grid(["g__a"])

    assert run.ended_within(_BOUND_S), "the grid is still waiting for a worker that has exited"
    assert isinstance(run.error, RuntimeError)
    message = str(run.error)
    assert "every local worker has exited" in message and "0/1 combinations done" in message
    assert "local-1: exit code 3" in message and "marker-737" in message
    assert "marker-737" in capfd.readouterr().err  # still shown as it happens


def test_what_finished_is_saved_when_the_workers_are_gone(monkeypatch, tmp_path, grace, coordinators):
    _enter(monkeypatch, tmp_path)

    def launch(**_kwargs):
        [coord] = coordinators
        name = json.loads(_request(coord, "/work", worker_id="local-1"))["name"]
        _request(coord, "/result", _result(name), worker_id="local-1")
        done = subprocess.Popen([sys.executable, "-c", "raise SystemExit(0)"])
        done.wait(timeout=_BOUND_S)
        return [done]

    monkeypatch.setattr(grid_search, "_launch_local_workers", launch)

    run = _run_grid(["g__a", "g__b"])

    assert run.ended_within(_BOUND_S)
    assert "1/2 combinations done" in str(run.error)
    assert len(list(tmp_path.glob("experiments/**/experiment_data.json"))) == 1


def test_without_local_workers_it_waits_for_one_to_join(grace, coordinators):
    coord = _coordinator(local_workers_running=lambda: None)
    wait = _Background(coord.wait_for_all)

    assert not wait.ended_within(3 * _GRACE_S)
    name = json.loads(_request(coord, "/work"))["name"]
    _request(coord, "/result", _result(name))
    _request(coord, "/status")  # sees the grid complete, so there is no one to linger for
    assert wait.ended_within(_BOUND_S)
    assert [n for n, _ in wait.result] == ["c0"]


def test_worker_idle_timeout_ends_the_wait_for_a_worker(coordinators):
    coord = _coordinator(worker_idle_timeout=1.0)
    wait = _Background(coord.wait_for_all)

    # A request without X-Worker-Id (a curl of /status) is not a worker.
    deadline = time.monotonic() + _BOUND_S
    while wait.thread.is_alive() and time.monotonic() < deadline:
        _request(coord, "/status", worker_id=None)
        time.sleep(0.2)

    assert wait.ended_within(0)
    assert isinstance(wait.error, coordinator_module.NoWorkersError)
    assert "no worker has been connected for 1 s" in str(wait.error)


def test_a_connected_remote_worker_keeps_it_waiting(grace, coordinators):
    coord = _coordinator(local_workers_running=lambda: False)
    wait = _Background(coord.wait_for_all)

    for _ in range(int(3 * _GRACE_S / 0.2)):
        _request(coord, "/status")
        time.sleep(0.2)
    assert wait.thread.is_alive()
    assert wait.ended_within(_BOUND_S)  # it stopped polling
    assert isinstance(wait.error, coordinator_module.NoWorkersError)


def test_the_wait_for_another_worker_starts_when_the_local_ones_exit(grace, coordinators):
    local_running = threading.Event()
    local_running.set()
    coord = _coordinator(local_workers_running=local_running.is_set)
    wait = _Background(coord.wait_for_all)
    assert not wait.ended_within(2 * _GRACE_S)  # starting up for longer than the grace period

    local_running.clear()

    assert not wait.ended_within(0.6 * _GRACE_S)
    assert wait.ended_within(_BOUND_S)
    assert isinstance(wait.error, coordinator_module.NoWorkersError)


def test_a_refusal_does_not_give_up_while_another_worker_runs(coordinators):
    coord = _coordinator(2, bc_files={"policy_weights.yaml": "x"}, refusal_timeout=1.0)
    name = json.loads(_request(coord, "/work", worker_id="bad"))["name"]
    _request(coord, "/fail", {"name": name, "error": "no weights", "refused": True}, worker_id="bad")
    _request(coord, "/work", worker_id="good")  # then silent: no heartbeat yet
    wait = _Background(coord.wait_for_all)

    assert not wait.ended_within(3.0)
    assert coord.failed_runs() == {}


def test_a_combination_in_progress_keeps_it_waiting(grace, coordinators):
    coord = _coordinator(local_workers_running=lambda: False)
    _request(coord, "/work")  # then silent, well within the heartbeat timeout
    wait = _Background(coord.wait_for_all)

    assert not wait.ended_within(3 * _GRACE_S)


def test_a_combination_of_a_dead_worker_is_requeued_and_then_given_up_on(grace, coordinators):
    coord = _coordinator(local_workers_running=lambda: False, heartbeat_timeout=0.5)
    _request(coord, "/work", worker_id="local-1")
    wait = _Background(coord.wait_for_all)

    assert wait.ended_within(_BOUND_S)
    assert isinstance(wait.error, coordinator_module.NoWorkersError)


def test_a_running_local_worker_keeps_it_waiting(grace, coordinators):
    coord = _coordinator(local_workers_running=lambda: True, worker_idle_timeout=0.5)
    wait = _Background(coord.wait_for_all)

    assert not wait.ended_within(3 * _GRACE_S)


def test_a_worker_polling_when_the_grid_completes_exits_normally(tmp_path, coordinators):
    assert coordinator_module.COMPLETE_LINGER_S > worker._POLL_RETRY_S
    coord = _coordinator(local_worker_ids=frozenset({"local-1"}))
    name = json.loads(_request(coord, "/work", worker_id="local-1"))["name"]
    run = _Background(
        worker.run_worker,
        f"http://127.0.0.1:{coord.port}",
        _TOKEN,
        "remote",
        heartbeat_interval=60.0,
        no_interrupt=True,
        re_initialize=False,
        pending_dir=str(tmp_path / "pending"),
    )
    assert not run.ended_within(1.0)  # waiting for a re-queue

    def finish_and_stop():  # as grid_search does: the server is gone once wait_for_all returns
        coord.wait_for_all()
        coord.stop()

    wait = _Background(finish_and_stop)
    _request(coord, "/result", _result(name), worker_id="local-1")

    assert wait.ended_within(coordinator_module.COMPLETE_LINGER_S + 1.0)
    assert run.ended_within(_BOUND_S) and run.error is None


def test_no_linger_when_only_local_workers_connected(coordinators):
    coord = _coordinator(local_worker_ids=frozenset({"local-1"}))
    name = json.loads(_request(coord, "/work", worker_id="local-1"))["name"]
    _request(coord, "/result", _result(name), worker_id="local-1")

    assert _Background(coord.wait_for_all).ended_within(1.0)


def test_the_linger_for_a_vanished_worker_is_bounded(monkeypatch, coordinators):
    monkeypatch.setattr(coordinator_module, "COMPLETE_LINGER_S", 1.5)
    coord = _coordinator()
    name = json.loads(_request(coord, "/work"))["name"]
    _request(coord, "/result", _result(name))  # and is never heard from again
    wait = _Background(coord.wait_for_all)

    assert not wait.ended_within(1.0)
    assert wait.ended_within(_BOUND_S)


def test_the_kept_stderr_of_a_worker_is_bounded(capfd):
    tail = grid_search._StderrTail(io.BufferedReader(io.BytesIO(b"x\n" * 5000 + b"y" * 100_000 + b"\nlast")))
    tail.run()
    capfd.readouterr()

    lines = tail.text().splitlines()
    assert len(lines) <= grid_search._WORKER_TAIL_LINES + 1
    assert max(map(len, lines)) <= grid_search._WORKER_TAIL_LINE_CHARS + 4
    assert lines[-1].strip() == "last"


# ---------------------------------------------------------------------------
# #737: the worker
# ---------------------------------------------------------------------------


def _closed_port_url() -> str:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{sock.getsockname()[1]}"


@pytest.fixture
def polls(monkeypatch):
    """Count the worker's polls and shorten its pauses; a worker still polling at the end is stopped."""
    state = types.SimpleNamespace(count=0, stop=threading.Event(), runs=[])

    def sleep(_seconds):
        if state.stop.is_set():
            raise SystemExit
        time.sleep(0.001)

    get = worker._http_get

    def counting_get(url, headers=None):
        state.count += url.endswith("/work")
        return get(url, headers)

    monkeypatch.setattr(worker, "time", types.SimpleNamespace(sleep=sleep))
    monkeypatch.setattr(worker, "_http_get", counting_get)
    yield state
    # Before monkeypatch restores the real pause, or the thread would poll on into later tests.
    state.stop.set()
    assert all(run.ended_within(_BOUND_S) for run in state.runs), "a worker thread was left running"


def _start_worker(polls, url: str, tmp_path, **kwargs):
    run = _Background(
        worker.run_worker,
        url,
        _TOKEN,
        "w",
        heartbeat_interval=60.0,
        no_interrupt=True,
        re_initialize=False,
        pending_dir=str(tmp_path / "pending"),
        **kwargs,
    )
    polls.runs.append(run)
    return run


def test_a_worker_whose_coordinator_is_gone_gives_up(polls, tmp_path):
    run = _start_worker(polls, _closed_port_url(), tmp_path)

    assert run.ended_within(_BOUND_S), "the worker is still polling a coordinator that is not there"
    assert isinstance(run.error, worker.CoordinatorGoneError)
    assert polls.count == worker.DEFAULT_MAX_FAILED_POLLS


def test_max_failed_polls_zero_never_gives_up(polls, tmp_path):
    run = _start_worker(polls, _closed_port_url(), tmp_path, max_failed_polls=0)

    assert not run.ended_within(1.0)
    assert polls.count > worker.DEFAULT_MAX_FAILED_POLLS


def test_an_answered_poll_restarts_the_count_and_an_error_status_counts(monkeypatch, polls, tmp_path):
    answers = iter([500, None, 204, 500, None, 500])

    def get(url, headers=None):
        if url.endswith("/status"):
            return 200, b'{"done": 0, "total": 1}'
        polls.count += 1
        status = next(answers)
        if status is None:
            raise OSError("refused")
        return status, b""

    monkeypatch.setattr(worker, "_http_get", get)

    run = _start_worker(polls, "http://unused", tmp_path, max_failed_polls=3)

    assert run.ended_within(_BOUND_S)
    assert isinstance(run.error, worker.CoordinatorGoneError)
    assert polls.count == 6


def test_cli_exits_non_zero_after_max_failed_polls(monkeypatch, polls, tmp_path, caplog):
    monkeypatch.chdir(tmp_path)
    url = _closed_port_url()
    argv = ["worker", "--coordinator", url, "--token", _TOKEN, "--max-failed-polls", "3"]
    monkeypatch.setattr("sys.argv", argv)

    run = _Background(worker.main)
    polls.runs.append(run)

    assert run.ended_within(_BOUND_S)
    assert isinstance(run.error, SystemExit) and run.error.code == 1
    assert polls.count == 3
    assert f"Giving up after 3 failed polls of {url}" in caplog.text


# ---------------------------------------------------------------------------
# The coordinator's flags
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "distribute", "expected"),
    [
        ([], {}, (600.0, None)),
        ([], {"refusal_timeout": 30, "worker_idle_timeout": 90}, (30.0, 90.0)),
        (["--refusal-timeout", "5", "--worker-idle-timeout", "0"], {"worker_idle_timeout": 90}, (5.0, None)),
    ],
)
def test_the_timeouts_come_from_the_flags_or_the_grid_config(monkeypatch, tmp_path, argv, distribute, expected):
    _enter(monkeypatch, tmp_path)
    config = {"base_name": "g", "game": "gym_classic", "training_params": _GYM_PARAMS, "reward_params": {}}
    (tmp_path / "grid.yaml").write_text(yaml.dump({**config, "distribute": distribute}))
    seen = {}

    def run_distributed(*_args, **kwargs):
        seen.update(kwargs)
        raise SystemExit(0)

    monkeypatch.setattr(grid_search, "_run_distributed", run_distributed)
    monkeypatch.setattr("sys.argv", ["grid_search.py", "grid.yaml", "--distribute", "--no-interrupt", *argv])

    with pytest.raises(SystemExit):
        grid_search.main()

    assert (seen["refusal_timeout"], seen["worker_idle_timeout"]) == expected
