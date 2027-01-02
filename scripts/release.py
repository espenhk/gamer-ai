#!/usr/bin/env python3
"""Prepare a release PR for `gamer-ai`.

Usage:
    python scripts/release.py <new_version>
    python scripts/release.py --preview-unreleased   # print [Unreleased], write nothing
    python scripts/release.py --check-entries        # validate changelog.d/

The version itself comes from git tags (see `framework/version.py`), and
`.github/workflows/auto-version-bump.yml` pushes the tag when the PR merges, so
this script commits and tags nothing.  It edits files in the working tree:
  1. `FALLBACK_VERSION` in `framework/version.py` (used when no tag is readable).
  2. `CHANGELOG.md` -- promotes the contents of `## [Unreleased]` into a dated
     `## [<new_version>] - YYYY-MM-DD` section and leaves a fresh empty
     `## [Unreleased]` at the top.
  3. The entry files in `changelog.d/` (see its README) are added to that section
     and deleted.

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
from typing import NamedTuple

REPO_ROOT = Path(__file__).resolve().parent.parent
VERSION_PY = REPO_ROOT / "framework" / "version.py"
CHANGELOG = REPO_ROOT / "CHANGELOG.md"

SECTIONS = ("Added", "Changed", "Fixed", "Removed", "Security", "Documentation")
_ENTRY_NAME_RE = re.compile(r"^(\d+)-[a-z0-9]+(?:-[a-z0-9]+)*\.md$")
_CONFLICT_RE = re.compile(r"^(<{7}|={7}|>{7}|\|{7})( |$)", flags=re.MULTILINE)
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


class Entry(NamedTuple):
    path: Path
    section: str
    text: str


def _entry_dir() -> Path:
    return CHANGELOG.parent / "changelog.d"


def _entry_problem(name: str, content: str) -> str | None:
    if not _ENTRY_NAME_RE.match(name):
        return "name must be <number>-<slug>.md (lowercase letters, digits, hyphens)"
    if _CONFLICT_RE.search(content):
        return "contains merge conflict markers"
    first, _, body = content.partition("\n")
    if first.rstrip() not in [f"section: {s}" for s in SECTIONS]:
        return f"first line must be 'section: <name>', one of {', '.join(SECTIONS)}"
    lines = [line for line in body.split("\n") if line.strip()]
    if not lines:
        return "has no entry text"
    if not lines[0].startswith("- ") or any(not line.startswith(("- ", " ", "\t")) for line in lines):
        return "text must be '- ' bullets with indented continuation lines (no headings)"
    return None


def _read_entries() -> list[Entry]:
    """The files in changelog.d/, by number then name; exits if any is invalid."""
    entries: list[Entry] = []
    problems: list[str] = []
    for path in sorted(_entry_dir().glob("*")):
        if path.name == "README.md" or path.name.startswith("."):
            continue
        try:
            content = path.read_text(encoding="utf-8-sig") if path.is_file() else ""
            problem = _entry_problem(path.name, content)
        except UnicodeDecodeError:
            problem = "is not UTF-8 text; save it as UTF-8"
        if problem:
            problems.append(f"changelog.d/{path.name}: {problem}")
            continue
        first, _, body = content.partition("\n")
        entries.append(Entry(path, first.split(":", 1)[1].strip(), body.strip("\n").rstrip()))
    if problems:
        sys.exit("invalid changelog entry files:\n" + "\n".join(problems))
    return sorted(entries, key=lambda e: (int(e.path.name.split("-")[0]), e.path.name))


def _add_entries(body: str, entries: list[Entry]) -> str:
    """Append each section's bullets to its plain `### <section>` block, made at the end if absent."""
    for section in SECTIONS:
        bullets = "\n".join(e.text for e in entries if e.section == section)
        if not bullets:
            continue
        heading = re.search(rf"^### {section}[ \t]*$", body, flags=re.MULTILINE)
        if heading is None:
            body = f"{body}\n\n### {section}\n\n{bullets}".lstrip()
            continue
        following = re.compile(r"^(?:##|###) |^-{3,}[ \t]*$", flags=re.MULTILINE).search(body, heading.end())
        cut = following.start() if following else len(body)
        block = body[:cut].rstrip()
        gap = "\n\n" if len(block) <= heading.end() else "\n"
        rest = body[cut:]
        body = block + gap + bullets + (f"\n\n{rest}" if rest else "")
    return body


def _split_changelog(entries: list[Entry]) -> tuple[str, str, str]:
    """CHANGELOG.md as (up to the Unreleased heading, its body with entries, the rest)."""
    text = CHANGELOG.read_text(encoding="utf-8")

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

    return head, _add_entries(body_stripped, entries), rest


def _roll_changelog(new_version: str, date: str, entries: list[Entry]) -> None:
    head, body, rest = _split_changelog(entries)

    new_section = f"\n\n---\n\n## [{new_version}] - {date}\n\n"
    if body:
        new_section += body + "\n\n"
    new_section += "---\n\n"

    CHANGELOG.write_text(head + new_section + rest.lstrip(), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("new_version", nargs="?", help='New version, e.g. "0.2.0"')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--preview-unreleased", action="store_true", help="print what [Unreleased] would contain; write nothing"
    )
    mode.add_argument("--check-entries", action="store_true", help="validate the files in changelog.d/")
    args = parser.parse_args()

    if args.preview_unreleased or args.check_entries:
        if args.new_version:
            parser.error("--preview-unreleased and --check-entries take no version")
        entries = _read_entries()
        if args.preview_unreleased:
            body = _split_changelog(entries)[1]
            sys.stdout.buffer.write(f"## [Unreleased]\n\n{body}\n".encode())
        return
    if not args.new_version:
        parser.error("new_version is required")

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

    # The tag only exists once the release PR merges, so a second run gets this far.
    heading = rf"^## \[{re.escape(args.new_version)}\]"
    if re.search(heading, CHANGELOG.read_text(encoding="utf-8"), flags=re.MULTILINE):
        sys.exit(
            f"CHANGELOG.md already has a '## [{args.new_version}]' heading; nothing was written. "
            "To prepare it again, first restore CHANGELOG.md and any deleted changelog.d/ files."
        )

    entries = _read_entries()  # before any write, so a bad file changes nothing
    _bump_version_py(args.new_version)
    _roll_changelog(args.new_version, datetime.date.today().isoformat(), entries)
    for entry in entries:
        entry.path.unlink()

    print(f"Prepared {tag}: framework/version.py and CHANGELOG.md updated.")
    print("Next: commit on a branch and open a PR; merging it tags " + tag + ".")


if __name__ == "__main__":
    main()
