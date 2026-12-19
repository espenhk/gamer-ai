"""Code-version reporting for `gamer-ai`.

`code_version()` returns a string identifying the exact state of the
codebase at runtime, so it can be persisted alongside experiment results
and used to reproduce / debug a run later.

Format follows PEP 440 local version identifiers:

    <package_version>+g<sha7>            # clean working tree
    <package_version>+g<sha7>.dirty      # uncommitted changes
    <package_version>                    # not in a git repo

The package version is the highest `vX.Y.Z` git tag reachable from HEAD (without the
`v`).  Tags are created by `.github/workflows/auto-version-bump.yml` on every
merge to `main`, so nothing commits a version bump.  When there is no git
repo, no tag, or the tag is outside a shallow clone's history, it falls back
to `FALLBACK_VERSION`, which `scripts/release.py` refreshes in the release PR.
"""

from __future__ import annotations

import functools
import re
import subprocess
from pathlib import Path

# Used when no release tag can be read (source archive, shallow clone, no git).
FALLBACK_VERSION: str = "0.10.12"

_TAG_RE = re.compile(r"^v(\d+\.\d+\.\d+)$")

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_git(*args: str) -> str | None:
    """Run `git <args>` in the repo root, return stripped stdout or None."""
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
            timeout=2,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip()


def git_revision() -> tuple[str | None, bool]:
    """Return ``(short_sha, dirty)`` or ``(None, False)`` if not in a git repo.

    A working tree with any unstaged or uncommitted change is considered
    dirty.  Untracked files do not flip the flag — they're noise from
    experiment dumps under `experiments/` more often than not.
    """
    sha = _run_git("rev-parse", "--short=7", "HEAD")
    if sha is None:
        return None, False
    status = _run_git("status", "--porcelain", "--untracked-files=no")
    dirty = bool(status)
    return sha, dirty


def package_version() -> str:
    """Return the latest reachable release tag as `X.Y.Z`, else `FALLBACK_VERSION`."""
    tags = _run_git("tag", "--merged", "HEAD", "--list", "v[0-9]*", "--sort=-v:refname")
    for tag in (tags or "").splitlines():
        match = _TAG_RE.match(tag)
        if match:  # skips pre-releases such as v1.0.0-rc1
            return match.group(1)
    return FALLBACK_VERSION


@functools.lru_cache(maxsize=1)
def code_version() -> str:
    """Return a single string identifying the running code version."""
    version = package_version()
    sha, dirty = git_revision()
    if sha is None:
        return version
    suffix = f"+g{sha}"
    if dirty:
        suffix += ".dirty"
    return f"{version}{suffix}"
