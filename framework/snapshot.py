"""Durable snapshots of an experiment directory on a dedicated git branch (issue #558).

Branch layout (an orphan branch, e.g. ``runs/my-run``, sharing no history with
the code)::

    STATUS.md, status.json   progress, readable on GitHub without the container
    manifest.json            what is stored, and what was left out and why
    experiment/...           the experiment directory (large files gzipped)

Everything goes through git plumbing and a private index, so the working tree,
the index and the checked-out branch of the repository are never touched.  The
branch keeps a bounded number of commits; older ones are dropped by rebuilding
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
from pathlib import Path, PurePosixPath

import yaml

logger = logging.getLogger(__name__)

MANIFEST = "manifest.json"
PAYLOAD = "experiment"
STATE_FILE = ".long_run_state.json"  # local bookkeeping, never stored
_GZIP_ABOVE = 1_000_000
_REPLAY_SUFFIX = "_sb3_replay_buffer.pkl"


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


def _problem(path: Path) -> str | None:
    """Why *path* looks half-written, or None when it reads back fine."""
    try:
        if path.suffix in (".zip", ".npz"):
            with zipfile.ZipFile(path) as zf:
                zf.namelist()
        elif path.suffix == ".json":
            with open(path, encoding="utf-8") as fh:
                json.load(fh)
        elif path.suffix in (".yaml", ".yml"):
            with open(path, encoding="utf-8") as fh:
                yaml.safe_load(fh)
    except Exception as exc:
        return type(exc).__name__
    return None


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
        self.repo_dir = Path(repo_dir)
        self.remote = remote
        self.branch = check_branch(branch)
        self.ref = f"refs/heads/{branch}"

    # ------------------------------------------------------------------ git

    def _git(self, *args: str, env: dict | None = None, data: bytes | None = None) -> bytes:
        proc = subprocess.run(
            ["git", "-C", str(self.repo_dir), *args],
            input=data,
            capture_output=True,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0", **(env or {})},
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
        out = self._git("ls-remote", self.remote, self.ref).decode()
        return out.split()[0] if out.strip() else None

    def fetch(self, sha: str) -> None:
        self._git("fetch", "--no-tags", "--quiet", self.remote, self.ref)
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
        self, exp_dir: Path, staging: Path, previous: dict, max_file_bytes: int, include_replay_buffer: bool
    ) -> tuple[dict[str, str], list[dict], list[dict]]:
        """Stage the experiment files.  Returns ``(reuse, files, excluded)``.

        ``reuse`` maps a stored path to a file that was unreadable this time and
        keeps its previous version (a git blob id).
        """
        old = {e["path"]: e for e in previous.get("manifest", {}).get("files", [])}
        reuse: dict[str, str] = {}
        files: list[dict] = []
        excluded: list[dict] = []
        for source in sorted(p for p in exp_dir.rglob("*") if p.is_file() and not p.is_symlink()):
            rel = source.relative_to(exp_dir).as_posix()
            if source.name == STATE_FILE or source.suffix in (".tmp", ".lock") or ".tmp." in source.name:
                continue
            if source.name.endswith(_REPLAY_SUFFIX) and not include_replay_buffer:
                excluded.append({"path": rel, "reason": "replay buffer (--include-replay-buffer to store it)"})
                continue
            try:
                size = source.stat().st_size
                compress = size > _GZIP_ABOVE and source.suffix not in (".gz", ".zip", ".png")
                stored = f"{PAYLOAD}/{rel}" + (".gz" if compress else "")
                staged = staging / stored
                _stage(source, staged, compress)
            except OSError as exc:  # removed or replaced while we were looking
                logger.debug("skipping %s: %s", rel, exc)
                continue
            problem = _problem(staged) if not compress else None
            if problem is None and staged.stat().st_size > max_file_bytes:
                excluded.append({"path": rel, "reason": f"larger than the {max_file_bytes // 1_000_000} MB cap"})
                staged.unlink()
                continue
            if problem is not None:
                staged.unlink()
                entry = old.get(rel)
                if entry is None:
                    excluded.append({"path": rel, "reason": f"unreadable ({problem})"})
                    continue
                stored = f"{PAYLOAD}/{rel}" + (".gz" if entry["gzip"] else "")
                reuse[stored] = self._git("rev-parse", f"{previous['sha']}:{stored}").decode().strip()
                files.append(entry)
                continue
            files.append({"path": rel, "gzip": compress, "size": size})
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
        include_replay_buffer: bool = False,
    ) -> tuple[str, list[dict]]:
        """Commit *exp_dir* plus the status to the branch.  Returns ``(sha, excluded)``.

        *expected* is the tip this run last restored or pushed; if the remote
        has moved on, :class:`SnapshotConflict` is raised and nothing changes.
        """
        tip = self.remote_tip()
        if tip != expected:
            raise SnapshotConflict(f"{self.branch} is at {tip}, expected {expected}: another runner pushed to it")
        previous: dict = {}
        if tip:
            self.fetch(tip)
            previous = {"sha": tip, "manifest": self.read_json(tip, MANIFEST)}
            if not previous["manifest"]:
                raise SnapshotError(f"refusing to overwrite {self.branch}: it holds no run snapshot")
        with tempfile.TemporaryDirectory(prefix="gamer-ai-snapshot-") as tmp:
            staging = Path(tmp) / "tree"
            staging.mkdir()
            reuse, files, excluded = self._collect(
                Path(exp_dir), staging, previous, int(max_file_mb * 1_000_000), include_replay_buffer
            )
            status = {**status, "excluded": excluded}
            manifest = {"format": 1, "files": files, "excluded": excluded, "created_at": time.time()}
            (staging / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
            (staging / "status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
            if excluded:
                status_md += "\nNot stored:\n\n" + "".join(f"- `{e['path']}`: {e['reason']}\n" for e in excluded)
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
        try:
            self._git("push", "--quiet", f"--force-with-lease={self.ref}:{tip or ''}", self.remote, f"{sha}:{self.ref}")
        except SnapshotError as exc:
            if "stale info" in str(exc) or "fetch first" in str(exc):
                raise SnapshotConflict(str(exc)) from exc
            raise
        return sha, excluded
