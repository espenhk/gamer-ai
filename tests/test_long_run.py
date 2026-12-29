"""Tests for scripts/long_run.py (issue #558).  Fake training script, local bare remote."""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
import subprocess
import time
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "long_run", Path(__file__).resolve().parent.parent / "scripts" / "long_run.py"
)
lr = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(lr)

# Stands in for main.py: advances the progress file up to a target of 5.
_FAKE_MAIN = """
import json, os
from pathlib import Path
path = Path(os.environ["GAMER_AI_PROGRESS_FILE"])
done = json.loads(path.read_text())["iterations_done"] if path.exists() else 0
done = min(5, int(os.environ["GAMER_AI_STOP_AT"]))
path.write_text(json.dumps({"iterations_done": done, "target": 5, "best_reward": done, "complete": done >= 5}))
(path.parent / "policy_weights.yaml").write_text(f"done: {done}\\n")
"""


@pytest.mark.parametrize(
    ("remote", "local", "exists", "expected"),
    [
        (None, None, False, "fresh"),
        (None, None, True, "keep"),
        ("a", "a", True, "keep"),
        ("a", None, False, "restore"),
        ("b", "a", True, "restore"),
        ("a", "a", False, "restore"),
    ],
)
def test_decide_restore(remote, local, exists, expected):
    assert lr.decide_restore(remote, local, exists) == expected


def test_other_runner_active_needs_a_fresh_running_status():
    assert lr.other_runner_active({"state": "running", "updated_at": 90}, 60, 100)
    assert not lr.other_runner_active({"state": "running", "updated_at": 0}, 60, 100)
    assert not lr.other_runner_active({"state": "paused", "updated_at": 99}, 60, 100)
    assert not lr.other_runner_active({}, 60, 100)


def test_archive_chunk_moves_data_and_thins_the_middle(tmp_path):
    (tmp_path / "results").mkdir()
    source = tmp_path / "results" / lr.run_budget.CHUNK_DATA_NAME
    source.write_text('{"n": 1}')
    lr.archive_chunk(tmp_path, 10**9)
    assert not source.exists()
    assert gzip.decompress((tmp_path / "chunks" / "chunk_00001.json.gz").read_bytes()) == b'{"n": 1}'

    for n in range(2, 8):
        (tmp_path / "chunks" / f"chunk_{n:05d}.json.gz").write_bytes(b"x" * 100)
    lr.archive_chunk(tmp_path, 450)
    names = sorted(p.name for p in (tmp_path / "chunks").iterdir())
    assert names[0] == "chunk_00001.json.gz" and names[-1] == "chunk_00007.json.gz"
    assert len(names) < 7


@pytest.fixture
def harness(tmp_path, monkeypatch):
    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "main.py").write_text(_FAKE_MAIN)
    exp = repo / "experiments" / "e"
    monkeypatch.setattr(lr, "REPO_ROOT", repo)
    monkeypatch.setattr(lr.rs, "REPO_ROOT", repo)
    monkeypatch.setattr(lr.rs, "resolve_experiment_dir", lambda **kw: exp)

    def run(*extra):
        args = ["e", "--game", "gym_classic", "--remote", str(remote), "--max-iterations", "3", *extra]
        return lr.main(args)

    def status():
        out = subprocess.run(
            ["git", "-C", str(remote), "show", "runs/gym_classic-e:status.json"], check=True, capture_output=True
        )
        return json.loads(out.stdout)

    return run, status, exp


def test_resumes_after_the_experiment_directory_is_lost(harness):
    import shutil

    run, status, exp = harness
    assert run() == 0
    assert (status()["state"], status()["iterations_done"]) == ("paused", 3)

    shutil.rmtree(exp)  # the container was reclaimed
    assert run() == 0
    assert (status()["state"], status()["iterations_done"]) == ("complete", 5)
    assert [c["iterations_done"] for c in status()["history"]] == [3, 5]
    assert (exp / lr.rs.MARKER_NAME).exists()
    assert run() == 0  # nothing left to do
    assert (exp / "policy_weights.yaml").read_text() == "done: 5\n"


def test_refuses_to_run_beside_a_live_runner(harness, monkeypatch):
    run, status, exp = harness
    assert run() == 0
    monkeypatch.setattr(lr, "other_runner_active", lambda *a: True)
    assert run() == 3
    assert run("--takeover") == 0


def test_failed_training_is_reported_and_snapshotted(harness):
    run, status, exp = harness
    (lr.REPO_ROOT / "main.py").write_text("raise SystemExit(7)")
    assert run("--max-restarts", "1", "--restart-delay", "0") == 1
    assert status()["state"] == "failed"
    assert "code 7" in status()["note"]


def test_unreachable_remote_does_not_start_training(harness, tmp_path):
    run, _, exp = harness
    assert run("--remote", str(tmp_path / "gone.git")) == 2
    assert not exp.exists()


def test_chunk_runner_stops_an_overrunning_child(tmp_path):
    import sys

    runner = lr.ChunkRunner(env=dict(os.environ), hard_deadline=time.time() + 0.5, interval_s=999, snapshot=None)
    result = runner([sys.executable, "-c", "import time; time.sleep(60)"])
    assert runner.overran and result.returncode == 0


def test_unconfirmed_push_keeps_the_newer_local_directory():
    assert lr.decide_restore("b", "a", True, pending="b") == "keep"
    assert lr.decide_restore("c", "a", True, pending="b") == "restore"


def test_push_that_lands_but_errors_does_not_stop_or_rewind_the_run(harness, monkeypatch):
    run, status, exp = harness
    real = lr.GitSnapshotStore._git
    pushes = []

    def flaky(self, *args, **kw):
        out = real(self, *args, **kw)
        if args[0] == "push":
            pushes.append(args)
            if len(pushes) == 1:
                raise lr.SnapshotError("the remote end hung up unexpectedly")
        return out

    monkeypatch.setattr(lr.GitSnapshotStore, "_git", flaky)
    assert run("--retry-delay", "0") == 0
    assert (status()["state"], status()["iterations_done"]) == ("paused", 3)
    assert not list(exp.parent.glob("*.pre-restore-*"))


def test_unreadable_local_weights_are_restored_from_the_snapshot(harness):
    run, status, exp = harness
    assert run() == 0
    (exp / "policy_weights.yaml").write_text("")
    (lr.REPO_ROOT / "main.py").write_text("")  # trains nothing, so the restored file remains
    assert run() == 0
    assert (exp / "policy_weights.yaml").read_text() == "done: 3\n"


@pytest.mark.skipif(os.name != "posix", reason="process groups")
def test_lock_refuses_a_live_harness_and_stops_an_orphaned_trainer(tmp_path):
    import sys

    lock = lr.RunLock(tmp_path / "exp")
    trainer = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    harness = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        record = {
            "harness": [harness.pid, lr.process_token(harness.pid)],
            "trainer": [trainer.pid, lr.process_token(trainer.pid)],
        }
        lock.path.write_text(json.dumps(record))
        assert not lock.acquire(wait_s=5)
        assert trainer.poll() is None

        harness.kill()
        harness.wait()
        assert lock.acquire(wait_s=5)
        assert trainer.wait(5) != 0
    finally:
        for proc in (trainer, harness):
            proc.kill()
    lock.release()
    assert not lock.path.exists()


@pytest.mark.skipif(os.name != "posix", reason="process groups")
def test_stop_process_kills_the_whole_group(tmp_path):
    import sys

    pid_file = tmp_path / "pid"
    code = (
        "import signal, subprocess, sys, time\n"
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(pid_file)!r}, 'w').write(str(child.pid))\n"
        "time.sleep(60)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
    while not (pid_file.exists() and pid_file.read_text()):
        time.sleep(0.05)
    lr.stop_process(proc, wait_s=0.5)
    time.sleep(0.5)
    assert lr.process_token(int(pid_file.read_text())) is None


class _FakeKernel32:
    """``kernel32`` as ``_windows_token`` uses it: one process with a creation time."""

    def __init__(self, created: int | None) -> None:
        def fn(impl):
            def call(*args):
                return impl(*args)

            return call

        def times(handle, creation, *rest):
            creation._obj.dwLowDateTime = created
            return 1

        self.OpenProcess = fn(lambda *a: None if created is None else 7)
        self.GetExitCodeProcess = fn(lambda handle, code: 0)
        self.GetProcessTimes = fn(times)
        self.CloseHandle = fn(lambda handle: 1)


@pytest.mark.parametrize(
    ("role", "recorded", "created", "acquired", "killed"),
    [
        ("trainer", "111", 111, True, True),  # our orphan
        ("trainer", "111", 222, True, False),  # pid reused by another program
        ("harness", "111", 222, True, False),
        ("harness", "111", 111, False, False),
        ("trainer", "111", None, False, False),  # access denied: identity unknown
        ("trainer", None, 111, True, False),
    ],
)
def test_windows_lock_only_kills_an_identified_orphan(tmp_path, monkeypatch, role, recorded, created, acquired, killed):
    import ctypes

    kills = []
    monkeypatch.setattr(lr, "_IS_WINDOWS", True)
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **kw: _FakeKernel32(created), raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5, raising=False)
    monkeypatch.setattr(lr.subprocess, "run", lambda cmd, **kw: kills.append(cmd))
    lock = lr.RunLock(tmp_path / "exp")
    lock.path.write_text(json.dumps({role: [4242, recorded]}))
    assert lock.acquire() is acquired
    assert bool(kills) is killed


def test_stale_temp_dirs_of_dead_harnesses_are_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(lr.tempfile, "gettempdir", lambda: str(tmp_path))
    dead = subprocess.Popen(["git", "--version"], stdout=subprocess.DEVNULL)
    dead.wait()
    stale = tmp_path / f"{lr.TEMP_PREFIX}{dead.pid}-abc"
    live = tmp_path / f"{lr.TEMP_PREFIX}{os.getpid()}-abc"
    stale.mkdir()
    live.mkdir()
    lr.remove_stale_temp_dirs()
    assert not stale.exists() and live.exists()
