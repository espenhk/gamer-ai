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
