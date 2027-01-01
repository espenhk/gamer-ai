"""Durable snapshots of an experiment directory on a dedicated git branch (issue #558).

Branch layout (an orphan branch, e.g. ``runs/my-run``, sharing no history with
the code)::

    STATUS.md, status.json   progress, readable on GitHub without the container
    manifest.json            what is stored, and what was left out and why
    experiment/...           the experiment directory (large files gzipped)

Everything goes through git plumbing with a private index and a private,
temporary object directory, so the working tree, the index, the refs and the
object store of the repository are not touched.  The branch keeps a bounded number of commits; older ones are dropped by rebuilding
the short chain and pushing with a lease.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath

import numpy as np
import yaml

logger = logging.getLogger(__name__)

MANIFEST = "manifest.json"
PAYLOAD = "experiment"
STATE_FILE = ".long_run_state.json"  # local bookkeeping, never stored
_GZIP_ABOVE = 1_000_000
_REPLAY_SUFFIX = "_sb3_replay_buffer.pkl"
# Resume needs these: they are never dropped to make room.
_ESSENTIAL_NAMES = (
    "run_progress.json",
    "es_theta.npy",
    "training_params.yaml",
    "reward_config.yaml",
    "RUN_COMPLETE",
    "best_lap_trace.json.gz",
    "best_lap_state.json",
)
_ESSENTIAL_PREFIXES = ("policy_weights", "trainer_state")
# Over the total cap, the other files are kept in this order of top-level directory.
_KEEP_ORDER = {"chunks": 0, "results": 1, "recordings": 3, "replays": 4}
#: Prefix of the temporary directory a store keeps; the owner's pid follows it.
TEMP_PREFIX = "gamer-ai-snapshot-"
# Drop the private object directory this often, so it cannot grow for ever.
_PUSHES_PER_OBJECT_DIR = 20


class SnapshotError(RuntimeError):
    """A git operation on the snapshot branch failed."""


class SnapshotConflict(SnapshotError):
    """The branch moved since we last saw it: another runner owns this run."""


def check_branch(branch: str) -> str:
    """Refuse anything but a ``runs/`` branch, because its history gets rewritten."""
    parts = branch.split("/")
    if "runs" not in parts[:-1] or not all(parts) or parts[-1] in ("main", "master"):
        raise ValueError(f"snapshot branch must be under a 'runs/' prefix, got {branch!r}")
    return branch


def is_essential(rel: str) -> bool:
    """True for the files a resume cannot do without (*rel* is relative to the experiment)."""
    path = PurePosixPath(rel)
    if path.name.endswith(_REPLAY_SUFFIX) or (len(path.parts) > 1 and path.parts[0] != "resume"):
        return False
    return path.name in _ESSENTIAL_NAMES or path.name.startswith(_ESSENTIAL_PREFIXES)


def _problem(path: Path) -> str | None:
    """Why *path* looks half-written, or None when it reads back fine."""
    try:
        if path.suffix in (".zip", ".npz"):
            with zipfile.ZipFile(path) as zf:
                if zf.testzip() is not None:
                    return "corrupt archive"
        elif path.suffix == ".npy":
            np.load(path, allow_pickle=False)
        elif path.suffix == ".json":
            with open(path, encoding="utf-8") as fh:
                json.load(fh)
        elif path.suffix in (".yaml", ".yml"):
            with open(path, encoding="utf-8") as fh:
                data = yaml.safe_load(fh)
            if data is None or (path.name.startswith("policy_weights") and not isinstance(data, dict)):
                return "empty or not a mapping"
    except Exception as exc:
        return type(exc).__name__
    return None


def unreadable_files(exp_dir: Path) -> list[str]:
    """Essential files under *exp_dir* that do not read back."""
    exp_dir = Path(exp_dir)
    found = []
    for path in sorted(exp_dir.glob("*")) + sorted(exp_dir.glob("resume/*")):
        rel = path.relative_to(exp_dir).as_posix()
        if path.is_file() and ".tmp" not in path.name and is_essential(rel) and _problem(path):
            found.append(rel)
    return found


def _stage(source: Path, staged: Path, compress: bool) -> None:
    staged.parent.mkdir(parents=True, exist_ok=True)
    with open(source, "rb") as src:
        if compress:
            with open(staged, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as dst:
                shutil.copyfileobj(src, dst)
        else:
            with open(staged, "wb") as dst:
                shutil.copyfileobj(src, dst)


class GitSnapshotStore:
    def __init__(self, repo_dir: Path, remote: str, branch: str) -> None:
        if remote.startswith("-"):
            raise ValueError(f"remote must not start with '-', got {remote!r}")
        self.repo_dir = Path(repo_dir)
        self.remote = remote
        self.branch = check_branch(branch)
        self.ref = f"refs/heads/{branch}"
        self._temp = tempfile.TemporaryDirectory(prefix=f"{TEMP_PREFIX}{os.getpid()}-")
        self._objects = Path(self._temp.name) / "objects"
        self._objects.mkdir()
        self._object_env: dict[str, str] = {}
        self._pushes = 0
        main_objects = self._git("rev-parse", "--git-path", "objects").decode().strip()
        self._object_env = {
            "GIT_OBJECT_DIRECTORY": str(self._objects),
            "GIT_ALTERNATE_OBJECT_DIRECTORIES": str((self.repo_dir / main_objects).resolve()),
        }
        # A URL, not the remote's name: by name, git would leave tracking refs in the
        # repository that point at objects it does not have.
        self.url = self._url(remote)
        self.push_url = self._url(remote, "--push")

    def _url(self, remote: str, *flags: str) -> str:
        try:
            return self._git("remote", "get-url", *flags, remote).decode().strip()
        except SnapshotError:
            return remote  # already a URL or path

    # ------------------------------------------------------------------ git

    def _git(self, *args: str, env: dict | None = None, data: bytes | None = None) -> bytes:
        proc = subprocess.run(
            ["git", "-C", str(self.repo_dir), "-c", "gc.auto=0", "-c", "maintenance.auto=false", *args],
            input=data,
            capture_output=True,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C", **self._object_env, **(env or {})},
            timeout=600,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode(errors="replace").strip()
            raise SnapshotError(f"git {args[0]} failed: {err}")
        return proc.stdout

    def remote_tip(self) -> str | None:
        """Commit on the remote branch; None if it does not exist.

        Raises on any failure to ask, so a network problem is never mistaken
        for "no snapshot yet" (which would restart the run from scratch).
        """
        out = self._git("ls-remote", self.url, self.ref).decode()
        return out.split()[0] if out.strip() else None

    def fetch(self, sha: str) -> None:
        try:
            self._git("cat-file", "-e", f"{sha}^{{commit}}")
            return
        except SnapshotError:
            pass
        self._git("fetch", "--no-tags", "--quiet", "--no-write-fetch-head", self.url, self.ref)
        self._git("cat-file", "-e", f"{sha}^{{commit}}")

    def read(self, sha: str, path: str) -> bytes | None:
        try:
            return self._git("cat-file", "blob", f"{sha}:{path}")
        except SnapshotError:
            return None

    def read_json(self, sha: str, path: str) -> dict:
        raw = self.read(sha, path)
        return json.loads(raw) if raw else {}

    # ------------------------------------------------------------------ restore

    def restore(self, sha: str, dest: Path) -> None:
        """Write the experiment directory stored in commit *sha* into *dest* (which must not exist)."""
        self.fetch(sha)
        manifest = self.read_json(sha, MANIFEST)
        if not manifest:
            raise SnapshotError(f"{self.branch} has no {MANIFEST}; it is not a run snapshot")
        dest = Path(dest)
        partial = dest.with_name(dest.name + ".restoring")
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        for entry in manifest["files"]:
            rel = PurePosixPath(entry["path"])
            if rel.is_absolute() or ".." in rel.parts:
                raise SnapshotError(f"unsafe path in manifest: {rel}")
            stored = f"{PAYLOAD}/{rel}" + (".gz" if entry["gzip"] else "")
            raw = self.read(sha, stored)
            if raw is None:
                raise SnapshotError(f"snapshot is missing {stored}")
            out = partial / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(gzip.decompress(raw) if entry["gzip"] else raw)
        partial.rename(dest)

    # ------------------------------------------------------------------ push

    def _collect(
        self,
        exp_dir: Path,
        staging: Path,
        previous: dict,
        max_file_bytes: int,
        max_total_bytes: int,
        include_replay_buffer: bool,
    ) -> tuple[dict[str, str], list[dict], list[dict]]:
        """Stage the experiment files.  Returns ``(reuse, files, excluded)``.

        ``reuse`` maps a stored path to a file that was unreadable this time and
        keeps its previous version (a git blob id).  Raises when a file that
        resume needs does not fit under a cap.
        """
        old = {e["path"]: e for e in previous.get("manifest", {}).get("files", [])}
        found: list[dict] = []  # entry, stored path, stored size, blob (reused), priority
        excluded: list[dict] = []
        sources = (p for p in exp_dir.rglob("*") if p.is_file() and not p.is_symlink())
        # The progress record is copied first: a new best landing mid-way then pairs
        # newer weights with an older score.  The reverse needs both to be read between
        # an SB3 run's score write and the rename of its model that follows at once; a
        # resume then only waits for a better episode than that score.
        for source in sorted(sources, key=lambda p: (p != exp_dir / "run_progress.json", p)):
            rel = source.relative_to(exp_dir).as_posix()
            if source.name == STATE_FILE or source.suffix in (".tmp", ".lock") or ".tmp" in source.suffixes[:-1]:
                continue
            replay_buffer = source.name.endswith(_REPLAY_SUFFIX)
            if replay_buffer and not include_replay_buffer:
                excluded.append({"path": rel, "reason": "replay buffer (--include-replay-buffer to store it)"})
                continue
            top = PurePosixPath(rel).parts[0]
            priority = (5 if replay_buffer else _KEEP_ORDER.get(top, 2), 0.0)
            blob = None
            try:
                stat = source.stat()
                compress = stat.st_size > _GZIP_ABOVE and source.suffix not in (".gz", ".zip", ".png")
                staged = staging / PAYLOAD / rel
                _stage(source, staged, False)
                problem = _problem(staged)
                if problem is None and compress:
                    packed = staged.with_name(staged.name + ".gz")
                    _stage(staged, packed, True)
                    staged.unlink()
                    staged = packed
            except OSError as exc:  # removed or replaced while we were looking
                logger.debug("skipping %s: %s", rel, exc)
                continue
            if problem is None:
                stored = staged.relative_to(staging).as_posix()
                entry = {"path": rel, "gzip": compress, "size": stat.st_size}
                size = staged.stat().st_size
            else:
                staged.unlink()
                previous_entry = old.get(rel)
                if previous_entry is None:
                    excluded.append({"path": rel, "reason": f"unreadable ({problem})"})
                    continue
                logger.warning("%s is unreadable (%s); keeping the previous version", rel, problem)
                entry = previous_entry
                stored = f"{PAYLOAD}/{rel}" + (".gz" if entry["gzip"] else "")
                blob = self._git("rev-parse", f"{previous['sha']}:{stored}").decode().strip()
                size = int(self._git("cat-file", "-s", blob))
            if size > max_file_bytes:
                if is_essential(rel):
                    raise SnapshotError(
                        f"{rel} is {size / 1e6:.1f} MB, over the per-file cap: resume needs it, "
                        "so raise --max-file-mb or make it smaller"
                    )
                excluded.append({"path": rel, "reason": f"larger than the {max_file_bytes / 1e6:g} MB cap"})
                (staging / stored).unlink(missing_ok=True)
                continue
            found.append(
                {
                    "entry": entry,
                    "stored": stored,
                    "size": size,
                    "blob": blob,
                    "essential": is_essential(rel),
                    "priority": (priority[0], -stat.st_mtime),
                }
            )

        total = sum(f["size"] for f in found if f["essential"])
        if total > max_total_bytes:
            raise SnapshotError(
                f"the files resume needs take {total / 1e6:.1f} MB, over the total cap: raise --max-total-mb"
            )
        reuse: dict[str, str] = {}
        files: list[dict] = []
        dropped: list[str] = []
        for item in sorted(found, key=lambda f: (not f["essential"], f["priority"])):
            if not item["essential"]:
                if total + item["size"] > max_total_bytes:
                    dropped.append(item["entry"]["path"])
                    (staging / item["stored"]).unlink(missing_ok=True)
                    continue
                total += item["size"]
            if item["blob"]:
                reuse[item["stored"]] = item["blob"]
            files.append(item["entry"])
        if dropped:
            logger.warning("%d file(s) not stored: over the total cap (--max-total-mb)", len(dropped))
            reason = f"over the {max_total_bytes / 1e6:g} MB total cap"
            excluded.extend({"path": rel, "reason": reason} for rel in dropped)
        return reuse, files, excluded

    def _commit(self, tree: str, parent: str | None, message: str) -> str:
        env = {}
        for key, value in (("NAME", "gamer-ai long run"), ("EMAIL", "long-run@localhost")):
            try:
                self._git("config", f"user.{key.lower()}")
            except SnapshotError:
                env[f"GIT_AUTHOR_{key}"] = env[f"GIT_COMMITTER_{key}"] = value
        parents = ["-p", parent] if parent else []
        return self._git("commit-tree", tree, *parents, "-m", message, env=env).decode().strip()

    def _bounded_parent(self, tip: str | None, keep: int) -> str | None:
        """Parent for the next commit so the branch holds at most *keep* commits."""
        if tip is None or keep <= 1:
            return None
        chain = self._git("rev-list", "--first-parent", tip).decode().split()
        if len(chain) < keep:
            return tip
        parent = None
        for sha in reversed(chain[: keep - 1]):
            tree = self._git("rev-parse", f"{sha}^{{tree}}").decode().strip()
            message = self._git("log", "-1", "--format=%B", sha).decode().strip()
            parent = self._commit(tree, parent, message)
        return parent

    def push(
        self,
        exp_dir: Path,
        status: dict,
        status_md: str,
        *,
        expected: str | None,
        keep: int = 5,
        max_file_mb: float = 45.0,
        max_total_mb: float = 150.0,
        include_replay_buffer: bool = False,
        attempted: str | None = None,
        on_attempt: Callable[[str | None, str], None] | None = None,
    ) -> tuple[str, list[dict]]:
        """Commit *exp_dir* plus the status to the branch.  Returns ``(sha, excluded)``.

        *expected* is the tip this run last restored or pushed; if the remote
        has moved on, :class:`SnapshotConflict` is raised and nothing changes.
        *attempted* is a commit this run tried to push without learning the
        outcome; finding it on the branch is our own push, not another runner.
        *on_attempt* is called with ``(tip, new_sha)`` right before pushing.
        """
        tip = self.remote_tip()
        if tip != expected and (tip is None or tip != attempted):
            raise SnapshotConflict(f"{self.branch} is at {tip}, expected {expected}: another runner pushed to it")
        previous: dict = {}
        if tip:
            self.fetch(tip)
            previous = {"sha": tip, "manifest": self.read_json(tip, MANIFEST)}
            if not previous["manifest"]:
                raise SnapshotError(f"refusing to overwrite {self.branch}: it holds no run snapshot")
        with tempfile.TemporaryDirectory(dir=self._temp.name) as tmp:
            staging = Path(tmp) / "tree"
            staging.mkdir()
            reuse, files, excluded = self._collect(
                Path(exp_dir),
                staging,
                previous,
                int(max_file_mb * 1_000_000),
                int(max_total_mb * 1_000_000),
                include_replay_buffer,
            )
            status = {**status, "excluded": excluded}
            manifest = {"format": 1, "files": files, "excluded": excluded, "created_at": time.time()}
            (staging / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
            (staging / "status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
            if excluded:
                status_md += "\nNot stored:\n\n" + "".join(f"- `{e['path']}`: {e['reason']}\n" for e in excluded[:50])
                if len(excluded) > 50:
                    status_md += f"- and {len(excluded) - 50} more (see manifest.json)\n"
            (staging / "STATUS.md").write_text(status_md, encoding="utf-8")

            index = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
            paths = sorted(p for p in staging.rglob("*") if p.is_file())
            listing = "".join(f"{p}\n" for p in paths).encode()
            blobs = self._git("hash-object", "-w", "--no-filters", "--stdin-paths", data=listing).decode().split()
            entries = {p.relative_to(staging).as_posix(): b for p, b in zip(paths, blobs, strict=True)}
            entries.update(reuse)
            info = "".join(f"100644 {blob}\t{path}\n" for path, blob in entries.items()).encode()
            self._git("update-index", "--add", "--index-info", env=index, data=info)
            tree = self._git("write-tree", env=index).decode().strip()

        message = f"{status.get('run_name', 'run')}: {status.get('state')} at {status.get('iterations_done')}"
        sha = self._commit(tree, self._bounded_parent(tip, keep), message)
        if on_attempt is not None:
            on_attempt(tip, sha)
        try:
            self._git(
                "push", "--quiet", f"--force-with-lease={self.ref}:{tip or ''}", self.push_url, f"{sha}:{self.ref}"
            )
        except SnapshotError as exc:
            if "stale info" in str(exc) or "fetch first" in str(exc):
                raise SnapshotConflict(str(exc)) from exc
            raise
        self._pushes += 1
        if self._pushes % _PUSHES_PER_OBJECT_DIR == 0:
            for child in self._objects.iterdir():
                shutil.rmtree(child, ignore_errors=True)
        return sha, excluded
