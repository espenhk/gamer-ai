"""Tests for framework/snapshot.py (issue #558).  Local bare repositories only."""

from __future__ import annotations

import json
import os
import subprocess
import zipfile

import pytest

from framework.snapshot import GitSnapshotStore, SnapshotConflict, SnapshotError, check_branch, unreadable_files

BRANCH = "runs/t"


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repos(tmp_path):
    remote, work = tmp_path / "remote.git", tmp_path / "work"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    subprocess.run(["git", "init", "-q", str(work)], check=True)
    exp = tmp_path / "exp"
    (exp / "results").mkdir(parents=True)
    (exp / "policy_weights.yaml").write_text("a: 1\n")
    (exp / "results" / "results.md").write_text("report\n")
    (exp / "policy_weights_sb3_replay_buffer.pkl").write_bytes(b"buffer")
    return GitSnapshotStore(work, str(remote), BRANCH), exp, remote


def push(store, exp, expected, **kw):
    return store.push(exp, {"run_name": "t", "state": "paused"}, "# status\n", expected=expected, **kw)


def test_round_trip_excludes_replay_buffer_and_leaves_checkout_alone(repos, tmp_path):
    store, exp, remote = repos
    assert store.remote_tip() is None
    sha, excluded = push(store, exp, None)
    assert store.remote_tip() == sha
    assert [e["path"] for e in excluded] == ["policy_weights_sb3_replay_buffer.pkl"]
    assert "replay buffer" in git(remote, "show", f"{BRANCH}:STATUS.md")
    assert git(store.repo_dir, "status", "--porcelain") == ""

    store.restore(sha, tmp_path / "restored")
    assert (tmp_path / "restored" / "policy_weights.yaml").read_text() == "a: 1\n"
    assert (tmp_path / "restored" / "results" / "results.md").read_text() == "report\n"
    assert not (tmp_path / "restored" / "policy_weights_sb3_replay_buffer.pkl").exists()


def test_replay_buffer_opt_in_and_large_files_gzipped_or_capped(repos, tmp_path):
    store, exp, _ = repos
    (exp / "big.log").write_text("x" * 3_000_000)
    (exp / "huge.bin").write_bytes(os.urandom(3_000_000))
    sha, excluded = push(store, exp, None, include_replay_buffer=True, max_file_mb=2)
    assert [e["path"] for e in excluded] == ["huge.bin"]
    store.restore(sha, tmp_path / "restored")
    assert (tmp_path / "restored" / "big.log").stat().st_size == 3_000_000
    assert (tmp_path / "restored" / "policy_weights_sb3_replay_buffer.pkl").read_bytes() == b"buffer"


def test_history_is_bounded(repos):
    store, exp, remote = repos
    sha = None
    for i in range(6):
        (exp / "policy_weights.yaml").write_text(f"a: {i}\n")
        sha, _ = push(store, exp, sha, keep=3)
    assert len(git(remote, "rev-list", BRANCH).split()) == 3
    assert git(remote, "show", f"{BRANCH}:experiment/policy_weights.yaml") == "a: 5\n"
    assert git(remote, "show", f"{BRANCH}~2:experiment/policy_weights.yaml") == "a: 3\n"


def test_half_written_file_keeps_previous_version(repos):
    store, exp, remote = repos
    sha, _ = push(store, exp, None)
    (exp / "policy_weights.yaml").write_text("a: [unterminated")
    push(store, exp, sha)
    assert git(remote, "show", f"{BRANCH}:experiment/policy_weights.yaml") == "a: 1\n"
    manifest = json.loads(git(remote, "show", f"{BRANCH}:manifest.json"))
    assert "policy_weights.yaml" in [f["path"] for f in manifest["files"]]


def test_stale_runner_cannot_overwrite(repos):
    store, exp, _ = repos
    first, _ = push(store, exp, None)
    second, _ = push(store, exp, first)
    assert second != first
    with pytest.raises(SnapshotConflict):
        push(store, exp, first)
    assert store.remote_tip() == second


def test_refuses_branches_that_are_not_run_snapshots(repos):
    store, exp, remote = repos
    for bad in ("main", "claude/x", "runs/main", "runs", "runs//x"):
        with pytest.raises(ValueError):
            check_branch(bad)
    assert check_branch("claude/runs/x") == "claude/runs/x"
    push(store, exp, None)
    blob = git(remote, "rev-parse", f"{BRANCH}:experiment/policy_weights.yaml").strip()
    tree = subprocess.run(
        ["git", "-C", str(remote), "mktree"],
        input=f"100644 blob {blob}\tother\n",
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    ident = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    foreign = git(remote, *ident, "commit-tree", tree, "-m", "x").strip()
    git(remote, "update-ref", f"refs/heads/{BRANCH}", foreign)
    with pytest.raises(SnapshotError, match="refusing to overwrite"):
        push(store, exp, foreign)


def test_unreachable_remote_is_an_error_not_an_empty_branch(repos, tmp_path):
    store, _, _ = repos
    broken = GitSnapshotStore(store.repo_dir, str(tmp_path / "nowhere.git"), BRANCH)
    with pytest.raises(SnapshotError):
        broken.remote_tip()


def test_push_that_lands_but_errors_is_recognised_as_ours(repos, monkeypatch):
    store, exp, _ = repos
    first, _ = push(store, exp, None)
    real = store._git
    attempts = []

    def flaky(*args, **kw):
        out = real(*args, **kw)
        if args[0] == "push":
            raise SnapshotError("the remote end hung up unexpectedly")
        return out

    monkeypatch.setattr(store, "_git", flaky)
    with pytest.raises(SnapshotError):
        push(store, exp, first, on_attempt=lambda parent, sha: attempts.append(sha))
    monkeypatch.setattr(store, "_git", real)
    assert store.remote_tip() == attempts[0] != first
    second, _ = push(store, exp, first, attempted=attempts[0])
    assert store.remote_tip() == second


@pytest.mark.parametrize(
    ("name", "content"),
    [("policy_weights.yaml", b""), ("policy_weights.yaml", b"ab"), ("trainer_state.npz", b"PK\x03\x04half")],
)
def test_empty_or_truncated_resume_files_are_detected(tmp_path, name, content):
    (tmp_path / "resume").mkdir()
    (tmp_path / name).write_bytes(content)
    (tmp_path / "resume" / name).write_bytes(content)
    assert unreadable_files(tmp_path) == [name, f"resume/{name}"]


def test_total_cap_drops_other_files_first_and_never_the_resume_state(repos):
    store, exp, remote = repos
    (exp / "replays").mkdir()
    for i in range(4):
        (exp / "replays" / f"{i}.bin").write_bytes(os.urandom(400_000))
    _, excluded = push(store, exp, None, max_total_mb=1)
    assert len([e for e in excluded if "total cap" in e["reason"]]) == 2
    assert "total cap" in git(remote, "show", f"{BRANCH}:STATUS.md")
    assert git(remote, "show", f"{BRANCH}:experiment/policy_weights.yaml") == "a: 1\n"

    (exp / "policy_weights_sb3_checkpoint.zip").write_bytes(b"")
    with zipfile.ZipFile(exp / "policy_weights_sb3_checkpoint.zip", "w") as zf:
        zf.writestr("x", os.urandom(1_500_000))
    tip = store.remote_tip()
    for cap in ({"max_total_mb": 1}, {"max_file_mb": 1}):
        with pytest.raises(SnapshotError, match="cap"):
            push(store, exp, tip, **cap)
    assert store.remote_tip() == tip


def test_snapshot_objects_stay_out_of_the_working_repository(repos):
    store, exp, _ = repos
    first, _ = push(store, exp, None)
    push(store, exp, first)
    assert git(store.repo_dir, "count-objects").startswith("0 objects")
    assert git(store.repo_dir, "for-each-ref") == ""


def test_remote_that_looks_like_an_option_is_rejected(repos):
    store, _, _ = repos
    with pytest.raises(ValueError):
        GitSnapshotStore(store.repo_dir, "--upload-pack=true", BRANCH)


def test_progress_record_is_staged_before_the_weights(repos, monkeypatch):
    from framework import snapshot

    store, exp, _ = repos
    (exp / "run_progress.json").write_text("{}")
    staged = []
    real = snapshot._stage
    monkeypatch.setattr(snapshot, "_stage", lambda src, dst, gz: (staged.append(src.name), real(src, dst, gz)))
    push(store, exp, None)
    assert staged[0] == "run_progress.json"


def test_replace_retries_a_briefly_locked_target(tmp_path, monkeypatch):
    from framework import fsio

    real, failures = os.replace, [PermissionError(), PermissionError()]

    def locked(src, dst):
        if failures:
            raise failures.pop()
        real(src, dst)

    monkeypatch.setattr(fsio.os, "replace", locked)
    monkeypatch.setattr(fsio.time, "sleep", lambda s: None)
    with fsio.atomic_path(tmp_path / "w.yaml") as tmp, open(tmp, "w") as fh:
        fh.write("a: 1")
    assert (tmp_path / "w.yaml").read_text() == "a: 1"


@pytest.mark.parametrize("name", ["SC2MultiHeadLinearPolicy", "SC2HierarchicalLinearPolicy", "SC2LSTMPolicy"])
def test_interrupted_sc2_save_keeps_the_old_weights(tmp_path, monkeypatch, name):
    from games.sc2 import sc2_policies

    def interrupted(data, fh, **kw):
        fh.write("half: ")
        raise KeyboardInterrupt

    weights = tmp_path / "policy_weights.yaml"
    weights.write_text("a: 1\n")
    policy = object.__new__(getattr(sc2_policies, name))
    monkeypatch.setattr(policy, "to_cfg", dict, raising=False)
    monkeypatch.setattr(sc2_policies.yaml, "dump", interrupted)
    with pytest.raises(KeyboardInterrupt):
        policy.save(str(weights))
    assert weights.read_text() == "a: 1\n"
    assert [p.name for p in tmp_path.iterdir()] == ["policy_weights.yaml"]
