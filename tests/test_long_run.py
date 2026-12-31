"""Tests for scripts/long_run.py (issue #558).  Fake training script, local bare remote."""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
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


# Rejects every push whose commit subject matches the pattern in `reject`.
_REJECT_HOOK = """#!/bin/sh
read old new ref
[ -f reject ] && git log -1 --format=%s "$new" | grep -q -- "$(cat reject)" && exit 1
exit 0
"""


def _reject_pushes(remote: Path, pattern: str) -> None:
    hook = remote / "hooks" / "pre-receive"
    hook.write_text(_REJECT_HOOK)
    hook.chmod(0o755)
    (remote / "reject").write_text(pattern)


def test_completed_run_is_pushed_again_after_its_final_push_failed(harness, tmp_path, monkeypatch):
    run, status, exp = harness
    remote = tmp_path / "remote.git"
    alerts = []
    monkeypatch.setattr(lr.rs, "send_alert", lambda message, **kw: alerts.append(message))
    _reject_pushes(remote, ": complete at")

    def again():
        return run("--max-iterations", "5", "--retry-delay", "0")

    assert again() == 4
    assert (exp / lr.rs.MARKER_NAME).exists() and status()["state"] == "running" and not alerts
    assert again() == 4  # still rejected, and still not mistaken for another runner
    (remote / "reject").unlink()
    assert again() == 0
    assert (status()["state"], status()["iterations_done"]) == ("complete", 5)
    assert len(alerts) == 1 and "COMPLETE" in alerts[0]

    tip = lr.GitSnapshotStore(lr.REPO_ROOT, str(remote), "runs/gym_classic-e").remote_tip()
    assert again() == 0  # nothing more to push
    assert lr.GitSnapshotStore(lr.REPO_ROOT, str(remote), "runs/gym_classic-e").remote_tip() == tip
    assert len(alerts) == 1

    subprocess.run(["git", "-C", str(remote), "update-ref", "-d", "refs/heads/runs/gym_classic-e"], check=True)
    assert again() == 0  # a deleted branch stays deleted
    assert lr.GitSnapshotStore(lr.REPO_ROOT, str(remote), "runs/gym_classic-e").remote_tip() is None


def test_failed_final_push_does_not_lock_out_the_same_machine(harness, tmp_path):
    run, status, exp = harness
    remote = tmp_path / "remote.git"
    _reject_pushes(remote, ": paused at")
    assert run("--retry-delay", "0") == 4
    assert status()["state"] == "running"

    (remote / "reject").unlink()
    state = lr.read_state(exp)
    lr.write_state(exp, "0" * 40, push_failed=True)  # as if someone else had pushed since
    assert run() == 3
    lr.write_state(exp, state["snapshot_sha"], state["pending_sha"], push_failed=state["push_failed"])
    assert run() == 0
    assert (status()["state"], status()["iterations_done"]) == ("complete", 5)


# What still fails after the lost reply: the whole remote, or only pushes (``ls-remote`` answers).
_OUTAGES = pytest.mark.parametrize("outage", [("ls-remote", "push"), ("push",)], ids=["unreachable", "push-fails"])


def _lose_the_reply(monkeypatch, subject: str, outage: tuple[str, ...]) -> None:
    """The first push of a *subject* commit lands but errors; the *outage* git commands fail afterwards."""
    real = lr.GitSnapshotStore._git
    lost = []

    def flaky(self, *args, **kw):
        if lost and args[0] in outage:
            raise lr.SnapshotError("could not reach the remote")
        out = real(self, *args, **kw)
        if args[0] == "push":
            sha = args[-1].split(":")[0]
            if subject in real(self, "log", "-1", "--format=%s", sha).decode():
                lost.append(sha)
                raise lr.SnapshotError("the remote end hung up unexpectedly")
        return out

    monkeypatch.setattr(lr.GitSnapshotStore, "_git", flaky)


@_OUTAGES
def test_claim_that_lands_without_a_reply_does_not_lock_out_the_same_machine(harness, tmp_path, monkeypatch, outage):
    run, status, exp = harness
    with monkeypatch.context() as broken:
        _lose_the_reply(broken, ": running at", outage)
        assert run("--retry-delay", "0") == 4
    assert status()["state"] == "running"

    _reject_pushes(tmp_path / "remote.git", ": running at")
    assert run("--retry-delay", "0") == 4  # this claim never lands; the branch is still ours
    (tmp_path / "remote.git" / "reject").unlink()
    assert run() == 0
    assert (status()["state"], status()["iterations_done"]) == ("paused", 3)


@_OUTAGES
def test_completion_alert_is_sent_once_when_the_final_push_reply_was_lost(harness, monkeypatch, outage):
    run, status, exp = harness
    alerts = []
    monkeypatch.setattr(lr.rs, "send_alert", lambda message, **kw: alerts.append(message))

    def again():
        return run("--max-iterations", "5", "--retry-delay", "0")

    with monkeypatch.context() as broken:
        _lose_the_reply(broken, ": complete at", outage)
        assert again() == 4
    assert status()["state"] == "complete" and not alerts
    assert again() == 0
    assert len(alerts) == 1 and "COMPLETE" in alerts[0]
    assert again() == 0
    assert len(alerts) == 1


def test_repushed_final_snapshot_has_the_last_chunk_in_its_history(harness, tmp_path):
    run, status, exp = harness
    assert run() == 0
    _reject_pushes(tmp_path / "remote.git", ": complete at")
    assert run("--retry-delay", "0") == 4
    assert run("--retry-delay", "0") == 4  # a second failure must not add a second row
    (tmp_path / "remote.git" / "reject").unlink()
    assert run() == 0
    assert [c["iterations_done"] for c in status()["history"]] == [3, 5]
    assert status()["history"][-1]["best_reward"] == 5
    assert lr.status_markdown(status()).rstrip().splitlines()[-2].endswith("| 5 | 5 | unknown |")


def test_failed_takeover_does_not_let_the_next_call_past_a_live_runner(harness, tmp_path):
    run, status, exp = harness
    remote = tmp_path / "remote.git"
    _reject_pushes(remote, ": paused at")
    assert run("--retry-delay", "0") == 4  # the branch now reports a live runner

    shutil.rmtree(exp)  # as seen from another machine
    _reject_pushes(remote, ": running at")
    assert run("--takeover", "--retry-delay", "0") == 4
    (remote / "reject").unlink()
    assert run() == 3


@pytest.mark.skipif(os.name != "posix", reason="process groups")
def test_lock_refuses_a_live_harness_and_stops_an_orphaned_trainer(tmp_path):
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


# --- --runner: a trainer launched through another command (issue #574) ---------

# Stands in for scripts/tmnf_headless/run.sh: notes what it was given, then runs
# the trainer.  It "freezes" (exit 1) while a file named `freeze` holds a count.
_FAKE_RUNNER = """
import json, os, subprocess, sys
from pathlib import Path
env = {k: v for k, v in os.environ.items() if k.startswith("GAMER_AI")}
with open("calls.jsonl", "a") as fh:
    fh.write(json.dumps({"argv": sys.argv[1:], "env": env, "cwd": os.getcwd()}) + "\\n")
freeze = Path("freeze")
left = int(freeze.read_text()) if freeze.exists() else 0
if left:
    freeze.write_text(str(left - 1))
    sys.exit(1)
sys.exit(subprocess.run([sys.executable, *sys.argv[1:]]).returncode)
"""


def _runner(*extra):
    path = lr.REPO_ROOT / "runner.py"
    path.write_text(_FAKE_RUNNER)
    return ("--runner", shlex.join([sys.executable, "runner.py"]), "--restart-delay", "0", *extra)


def _calls():
    return [json.loads(line) for line in (lr.REPO_ROOT / "calls.jsonl").read_text().splitlines()]


def test_runner_gets_repository_relative_paths_and_resumes(harness):
    run, status, exp = harness
    assert run(*_runner()) == 0
    shutil.rmtree(exp)
    assert run(*_runner()) == 0
    assert (status()["state"], status()["iterations_done"]) == ("complete", 5)
    call = _calls()[0]
    assert call["argv"] == ["main.py", "e", "--game", "gym_classic", "--no-interrupt"]
    assert call["env"][lr.run_budget.PROGRESS_ENV] == f"experiments/e/{lr.PROGRESS_FILE}"
    assert call["env"][lr.run_budget.STOP_AT_ENV] == "3"
    assert Path(call["cwd"]) == lr.REPO_ROOT.resolve()


def test_runner_is_relaunched_after_a_frozen_game_but_not_for_ever(harness):
    run, status, exp = harness
    (lr.REPO_ROOT / "freeze").write_text("1")
    assert run(*_runner()) == 0
    assert (status()["state"], status()["iterations_done"]) == ("paused", 3)
    assert len(_calls()) == 2

    (lr.REPO_ROOT / "freeze").write_text("99")
    assert run(*_runner("--max-restarts", "1")) == 1
    assert status()["state"] == "failed"
    assert len(_calls()) == 4
    assert status()["history"][-1]["relaunches"] == 1


def test_grid_config_outside_the_repository_is_refused_with_a_runner(harness, tmp_path, capsys):
    with pytest.raises(SystemExit):
        lr.main(
            ["--grid-config", str(tmp_path / "grid.yaml"), "--game", "gym_classic", "--max-iterations", "1"]
            + ["--remote", str(tmp_path / "remote.git"), "--runner", "x"]
        )
    assert "must be inside the repository" in capsys.readouterr().err


@pytest.mark.parametrize(("progresses", "state", "code"), [(True, "paused", 0), (False, "failed", 1)])
def test_no_relaunch_once_the_wall_clock_budget_is_spent(harness, progresses, state, code):
    run, status, exp = harness
    body = _FAKE_MAIN if progresses else ""
    (lr.REPO_ROOT / "main.py").write_text(f"import time\n{body}\ntime.sleep(2)\nraise SystemExit(5)\n")
    assert run(*_runner("--max-minutes", "0.02", "--grace-minutes", "5")) == code
    assert status()["state"] == state
    assert "code 5" in status()["note"]
    assert len(_calls()) == 1


@pytest.mark.skipif(os.name != "posix", reason="signals")
def test_overrunning_runner_is_asked_to_stop_with_sigterm(tmp_path):
    ready, stopped = tmp_path / "ready", tmp_path / "stopped"
    code = (
        "import signal, sys, time\n"
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        f"signal.signal(signal.SIGTERM, lambda *a: (open({str(stopped)!r}, 'w').close(), sys.exit(0)))\n"
        f"open({str(ready)!r}, 'w').close()\n"
        "time.sleep(60)\n"
    )
    runner = lr.ChunkRunner(
        env=dict(os.environ),
        hard_deadline=time.time() + 3,
        interval_s=999,
        snapshot=None,
        stop_signal=signal.SIGTERM,
    )
    runner([sys.executable, "-c", code])
    assert ready.exists() and stopped.exists() and runner.overran


@pytest.mark.skipif(os.name != "posix", reason="signals")
def test_orphaned_runner_is_stopped_through_its_leader_only(tmp_path):
    pid_file, log = tmp_path / "pid", tmp_path / "log"
    child = (
        "import signal, sys, time\n"
        f"signal.signal(signal.SIGINT, lambda *a: open({str(log)!r}, 'a').write('child signalled;'))\n"
        "print(flush=True)\n"
        "time.sleep(60)\n"
    )
    code = (
        "import signal, subprocess, sys, time\n"
        f"child = subprocess.Popen([sys.executable, '-c', {child!r}], stdout=subprocess.PIPE)\n"
        "child.stdout.readline()\n"
        f"signal.signal(signal.SIGTERM, lambda *a: (open({str(log)!r}, 'a').write('leader;'), sys.exit(0)))\n"
        f"open({str(pid_file)!r}, 'w').write('ok')\n"
        "time.sleep(60)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
    try:
        while not pid_file.exists():
            time.sleep(0.05)
        lock = lr.RunLock(tmp_path / "exp")
        lock.path.write_text(json.dumps({"runner": True, "trainer": [proc.pid, lr.process_token(proc.pid)]}))
        threading.Thread(target=proc.wait, daemon=True).start()
        assert lock.acquire(wait_s=10)
        assert log.read_text() == "leader;"
    finally:
        lr.kill_group(proc.pid, signal.SIGKILL)


def test_no_relaunch_when_the_restart_delay_crosses_the_deadline(harness):
    run, status, exp = harness
    (lr.REPO_ROOT / "main.py").write_text("raise SystemExit(7)")
    assert run(*_runner("--max-minutes", "0.05", "--restart-delay", "5")) == 1
    assert len(_calls()) == 1
    assert status()["state"] == "failed" and "code 7" in status()["note"]


def test_relaunches_are_counted_in_the_status(harness):
    run, status, exp = harness
    (lr.REPO_ROOT / "freeze").write_text("2")
    assert run(*_runner()) == 0
    assert status()["history"][-1]["relaunches"] == 2
    assert lr.status_markdown(status()).rstrip().endswith("| 3 | 3 | 2 |")


def test_overrun_without_a_finished_iteration_fails_the_chunk(harness):
    run, status, exp = harness
    (lr.REPO_ROOT / "main.py").write_text("import time\ntime.sleep(60)\n")
    assert run(*_runner("--max-minutes", "0.02", "--grace-minutes", "0")) == 1
    assert status()["state"] == "failed" and "No iteration finished" in status()["note"]


# Takes 2 s to "save" after SIGTERM; says when it is ready.
_SLOW_SAVER = """
import signal, sys, time
def stop(*a):
    open("stopping", "w").close()
    time.sleep(2)
    open("saved", "w").write(__import__("os").environ["GAMER_AI_STOP_WAIT_S"])
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
open("ready", "w").close()
time.sleep(60)
"""


@pytest.mark.skipif(os.name != "posix", reason="signals")
def test_a_second_stop_signal_does_not_abandon_a_saving_trainer(harness):
    run, status, exp = harness
    (lr.REPO_ROOT / "saver.py").write_text(_SLOW_SAVER)
    before = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)

    def impatient():
        for marker, sig in (("ready", signal.SIGTERM), ("stopping", signal.SIGINT), ("stopping", signal.SIGTERM)):
            while not (lr.REPO_ROOT / marker).exists():
                time.sleep(0.05)
            os.kill(os.getpid(), sig)
            time.sleep(0.3)

    sender = threading.Thread(target=impatient, daemon=True)
    sender.start()
    assert run("--runner", shlex.join([sys.executable, "saver.py"]), "--stop-wait", "30") == 0
    sender.join(10)
    assert (lr.REPO_ROOT / "saved").read_text() == "30"
    assert status()["state"] == "paused"
    assert (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)) == before


# --- scripts/tmnf_headless/common.sh -------------------------------------------

_COMMON = Path(__file__).resolve().parent.parent / "scripts" / "tmnf_headless" / "common.sh"


def _bash(script: str, tmp_path, **env):
    return subprocess.run(
        ["bash", "-euo", "pipefail", "-c", f'source "{_COMMON}"\n{script}'],
        env={**os.environ, "TMNF_ROOT": str(tmp_path), **env},
        capture_output=True,
        text=True,
    )


@pytest.mark.skipif(not shutil.which("flock"), reason="Linux shell tools")
def test_tmnf_root_is_claimed_once_and_freed_by_a_dead_or_zombie_owner(tmp_path):
    owner = subprocess.Popen(["sleep", "60"])
    try:
        (tmp_path / "run.pid").write_text(f"{owner.pid} {lr.process_token(owner.pid)}\n")
        refused = _bash("claim_root", tmp_path)
        assert refused.returncode != 0 and "in use" in refused.stderr
        owner.kill()
        while lr.process_token(owner.pid) is not None:  # not reaped yet: a zombie
            time.sleep(0.05)
        claimed = _bash("claim_root", tmp_path)
        assert claimed.returncode == 0, claimed.stderr
    finally:
        owner.kill()
        owner.wait()


@pytest.mark.skipif(not shutil.which("bash") or os.name != "posix", reason="bash")
def test_budget_variables_reach_the_windows_python_but_the_webhook_does_not(tmp_path):
    out = _bash(
        'in_chroot() { printf "%s\\n" "$@"; }\nwin_python main.py x',
        tmp_path,
        GAMER_AI_STOP_AT="7",
        GAMER_AI_ALERT_WEBHOOK="https://secret.invalid",
        GAMER_AI_FOO="canary",
    )
    assert out.returncode == 0, out.stderr
    assert "GAMER_AI_STOP_AT=7" in out.stdout.splitlines()
    assert "secret.invalid" not in out.stdout and "canary" not in out.stdout


@pytest.mark.skipif(os.name != "posix", reason="signals")
def test_trainer_takes_sigint_although_the_harness_ignores_it(tmp_path):
    """A background job ignores SIGINT; the trainer it starts must still be stoppable with it."""
    out = tmp_path / "handler"
    code = (
        "import signal\n"
        "from pathlib import Path\n"
        f"Path({str(out)!r}).write_text(str(signal.getsignal(signal.SIGINT) is signal.default_int_handler))\n"
    )
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        runner = lr.ChunkRunner(env=dict(os.environ), hard_deadline=None, interval_s=999, snapshot=None)
        assert runner([sys.executable, "-c", code]).returncode == 0
    finally:
        signal.signal(signal.SIGINT, previous)
    assert out.read_text() == "True"


@pytest.mark.parametrize(("last_step", "warns"), [(5000, True), (3, False), (None, False)])
def test_warns_when_the_saved_state_is_behind_the_last_logged_step(harness, caplog, last_step, warns):
    run, status, exp = harness
    record = {"iterations_done": 3, "target": 5, "best_reward": 1, "complete": False, "last_step": last_step}
    (lr.REPO_ROOT / "main.py").write_text(
        "import json, os\nfrom pathlib import Path\n"
        f"Path(os.environ['GAMER_AI_PROGRESS_FILE']).write_text(json.dumps(json.loads({json.dumps(record)!r})))\n"
    )
    assert run() == 0
    assert ("4997 steps behind the last logged step 5000" in status()["note"]) is warns
    assert ("steps behind" in caplog.text) is warns
