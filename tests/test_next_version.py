"""Unit tests for .github/scripts/next_version.py (release-tag selection)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "next_version", Path(__file__).resolve().parent.parent / ".github" / "scripts" / "next_version.py"
)
nv = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(nv)

TAGS = ["v0.9.0", "v0.10.9", "v0.10.2", "v1.0.0-rc1", "nightly"]
FALLBACK = 'FALLBACK_VERSION: str = "0.10.9"\n'
CHANGELOG = "## [Unreleased]\n\n## [0.10.9] - 2026-12-18\n"


def test_no_tag_returns_none():
    assert nv.choose([], "", CHANGELOG, FALLBACK) is None
    assert nv.choose(["v1.0.0-rc1"], "", CHANGELOG, FALLBACK) is None


def test_patch_is_default_and_latest_ignores_prerelease_and_sorts_numerically():
    assert nv.choose(TAGS, "- [x] Patch", CHANGELOG, FALLBACK) == ("patch", "0.10.9", "0.10.10")


def test_minor_and_major_checkboxes():
    assert nv.choose(TAGS, "- [x] Minor\n- [ ] Major", CHANGELOG, FALLBACK)[2] == "0.11.0"
    assert nv.choose(TAGS, "- [ ] Minor\n- [x] Major", CHANGELOG, FALLBACK)[2] == "1.0.0"


def test_release_pr_tags_the_promoted_heading():
    changelog = "## [Unreleased]\n\n## [0.11.0] - x\n"
    fallback = 'FALLBACK_VERSION: str = "0.11.0"\n'
    assert nv.choose(TAGS, "- [x] Patch", changelog, fallback) == ("release", "0.10.9", "0.11.0")


def test_heading_without_matching_fallback_is_not_a_release():
    changelog = "## [Unreleased]\n\n## [0.11.0] - x\n"
    assert nv.choose(TAGS, "- [x] Patch", changelog, FALLBACK) == ("patch", "0.10.9", "0.10.10")


def test_major_wins_when_several_checkboxes_are_ticked():
    body = "- [x] Patch\n- [x] Minor\n- [x] Major"
    assert nv.choose(TAGS, body, CHANGELOG, FALLBACK)[2] == "1.0.0"
    assert nv.choose(TAGS, "- [x] Patch\n- [x] Minor", CHANGELOG, FALLBACK)[2] == "0.11.0"
