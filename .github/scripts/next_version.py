"""Pick the next release tag for a merge to main (used by auto-version-bump.yml).

Usage: next_version.py <pr_body_file>   (run in a checkout with all tags)

Prints `bump=...`, `current=...`, `next=...` lines (empty `next` = nothing to tag).
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

_TAG_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")


def latest_version(tags: list[str]) -> tuple[int, int, int] | None:
    """Highest plain `vX.Y.Z` tag; pre-release tags (v1.0.0-rc1) are ignored."""
    found = [tuple(map(int, m.groups())) for t in tags if (m := _TAG_RE.match(t))]
    return max(found) if found else None


def checked(body: str, label: str) -> bool:
    return re.search(rf"- \[x\]\s+{re.escape(label)}\b", body, flags=re.IGNORECASE) is not None


def release_heading(changelog: str, fallback_source: str) -> tuple[int, int, int] | None:
    """Top versioned changelog heading, only if FALLBACK_VERSION agrees.

    scripts/release.py sets both together, so an ordinary PR that merely adds a
    heading is not mistaken for a release.
    """
    heading = re.search(r"^## \[(\d+)\.(\d+)\.(\d+)\]", changelog, flags=re.MULTILINE)
    fallback = re.search(r'^FALLBACK_VERSION:\s*str\s*=\s*"(\d+)\.(\d+)\.(\d+)"', fallback_source, flags=re.MULTILINE)
    if heading and fallback and heading.groups() == fallback.groups():
        return tuple(map(int, heading.groups()))
    return None


def choose(
    tags: list[str], body: str, changelog: str, fallback_source: str
) -> tuple[str, str, str] | None:
    """Return (bump, current, next) or None when there is no starting tag."""
    current = latest_version(tags)
    if current is None:
        return None
    cur = ".".join(map(str, current))
    release = release_heading(changelog, fallback_source)
    if release is not None and release > current:
        return "release", cur, ".".join(map(str, release))
    major, minor, patch = current
    if checked(body, "Major"):
        return "major", cur, f"{major + 1}.0.0"
    if checked(body, "Minor"):
        return "minor", cur, f"{major}.{minor + 1}.0"
    return "patch", cur, f"{major}.{minor}.{patch + 1}"


def main() -> None:
    body = Path(sys.argv[1]).read_text()
    tags = subprocess.run(
        ["git", "tag", "--list", "v*"], capture_output=True, text=True, check=True
    ).stdout.split()
    result = choose(
        tags,
        body,
        Path("CHANGELOG.md").read_text(),
        Path("framework/version.py").read_text(),
    )
    if result is None:
        print("::warning::No vX.Y.Z tag exists yet; create the starting tag by hand. Skipping.", file=sys.stderr)
        print("next=")
        return
    bump, current, nxt = result
    print(f"bump={bump}\ncurrent={current}\nnext={nxt}")


if __name__ == "__main__":
    main()
