#!/usr/bin/env python3
"""Prepare a release PR for `gamer-ai`.

Usage:
    python scripts/release.py <new_version>

The version itself comes from git tags (see `framework/version.py`), and
`.github/workflows/auto-version-bump.yml` pushes the tag when the PR merges, so
this script commits and tags nothing.  It edits two files in the working tree:
  1. `FALLBACK_VERSION` in `framework/version.py` (used when no tag is readable).
  2. `CHANGELOG.md` -- promotes the contents of `## [Unreleased]` into a dated
     `## [<new_version>] - YYYY-MM-DD` section and leaves a fresh empty
     `## [Unreleased]` at the top.

Run it on a branch, commit, and open a PR. When that PR merges the workflow
sees the new top changelog heading is ahead of the latest tag and tags exactly
that version instead of applying the Major/Minor/Patch bump.
"""

from __future__ import annotations

import argparse
import datetime
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VERSION_PY = REPO_ROOT / "framework" / "version.py"
CHANGELOG = REPO_ROOT / "CHANGELOG.md"

_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
_TAG_RE = re.compile(r"^v\d+\.\d+\.\d+$")


def _version_key(tag: str) -> tuple[int, ...]:
    return tuple(int(p) for p in tag.lstrip("v").split("."))


def _run(*args: str) -> str:
    out = subprocess.run(
        list(args),
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0:
        sys.exit(f"command failed: {' '.join(args)}\n{out.stderr}")
    return out.stdout.strip()


def _bump_version_py(new_version: str) -> None:
    text = VERSION_PY.read_text()
    new_text, n = re.subn(
        r'^FALLBACK_VERSION:\s*str\s*=\s*"[^"]+"',
        f'FALLBACK_VERSION: str = "{new_version}"',
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if n != 1:
        sys.exit("could not find FALLBACK_VERSION in framework/version.py")
    VERSION_PY.write_text(new_text)


def _roll_changelog(new_version: str, date: str) -> None:
    text = CHANGELOG.read_text()

    # Anchor on the H2 heading itself (start-of-line), not the bare
    # string, so prose mentions like `## [Unreleased]` inside backticks
    # don't trip the matcher.
    unreleased_h2 = re.search(r"^## \[Unreleased\]\s*$", text, flags=re.MULTILINE)
    if unreleased_h2 is None:
        sys.exit("CHANGELOG.md is missing the '## [Unreleased]' heading")

    head = text[: unreleased_h2.end()]
    tail = text[unreleased_h2.end() :]

    next_h2 = re.search(r"^## \[", tail, flags=re.MULTILINE)
    if next_h2:
        unreleased_body = tail[: next_h2.start()]
        rest = tail[next_h2.start() :]
    else:
        unreleased_body = tail
        rest = ""

    # Strip leading/trailing blank lines and `---` rules around the body
    # so the move is clean.
    body_stripped = unreleased_body.strip()
    body_stripped = re.sub(r"^-{3,}\s*", "", body_stripped).strip()
    body_stripped = re.sub(r"\s*-{3,}$", "", body_stripped).strip()

    new_section = f"\n\n---\n\n## [{new_version}] - {date}\n\n"
    if body_stripped:
        new_section += body_stripped + "\n\n"
    new_section += "---\n\n"

    CHANGELOG.write_text(head + new_section + rest.lstrip())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("new_version", help='New version, e.g. "0.2.0"')
    args = parser.parse_args()

    if not _SEMVER_RE.match(args.new_version):
        sys.exit(f"version must look like X.Y.Z, got {args.new_version!r}")

    tag = f"v{args.new_version}"
    if _run("git", "tag", "--list", tag):
        sys.exit(f"git tag {tag} already exists")
    tags = [t for t in _run("git", "tag", "--list", "v*").split() if _TAG_RE.match(t)]
    if tags:
        latest = max(tags, key=_version_key)
        if _version_key(tag) <= _version_key(latest):
            sys.exit(f"{tag} is not newer than the latest tag {latest}")

    _bump_version_py(args.new_version)
    _roll_changelog(args.new_version, datetime.date.today().isoformat())

    print(f"Prepared {tag}: framework/version.py and CHANGELOG.md updated.")
    print("Next: commit on a branch and open a PR; merging it tags " + tag + ".")


if __name__ == "__main__":
    main()
