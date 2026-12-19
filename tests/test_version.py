"""Unit tests for framework.version (git-tag version + code_version reporting)."""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

from framework import version
from framework.version import FALLBACK_VERSION, code_version, git_revision, package_version

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


@pytest.fixture(autouse=True)
def _clear_cache():
    code_version.cache_clear()
    yield
    code_version.cache_clear()


def _git(repo, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A throwaway git repo with one commit, standing in for the project root."""
    _git(tmp_path, "init", "-q")
    (tmp_path / "f.txt").write_text("x")
    _git(tmp_path, "add", "f.txt")
    _git(tmp_path, "commit", "-q", "-m", "init")
    monkeypatch.setattr(version, "_REPO_ROOT", tmp_path)
    return tmp_path


def test_fallback_version_looks_like_semver():
    assert re.match(r"^\d+\.\d+\.\d+$", FALLBACK_VERSION), FALLBACK_VERSION


def test_package_version_looks_like_semver():
    assert re.match(r"^\d+\.\d+\.\d+$", package_version())


@needs_git
def test_version_comes_from_latest_tag(repo):
    _git(repo, "tag", "-a", "v1.2.3", "-m", "r")
    (repo / "g.txt").write_text("y")
    _git(repo, "add", "g.txt")
    _git(repo, "commit", "-q", "-m", "more")
    _git(repo, "tag", "-a", "v1.10.0", "-m", "r")
    assert package_version() == "1.10.0"
    assert re.match(r"^1\.10\.0\+g[0-9a-f]{7}$", code_version())


@needs_git
def test_commits_after_tag_keep_tag_version(repo):
    _git(repo, "tag", "-a", "v2.0.0", "-m", "r")
    (repo / "g.txt").write_text("y")
    _git(repo, "add", "g.txt")
    _git(repo, "commit", "-q", "-m", "more")
    assert package_version() == "2.0.0"


@needs_git
def test_no_tag_uses_fallback(repo):
    assert package_version() == FALLBACK_VERSION
    assert re.match(rf"^{re.escape(FALLBACK_VERSION)}\+g[0-9a-f]{{7}}$", code_version())


@needs_git
def test_prerelease_tag_does_not_hide_release_tag(repo):
    _git(repo, "tag", "-a", "v1.0.0", "-m", "r")
    _git(repo, "tag", "-a", "v2.0.0-rc1", "-m", "r")
    assert package_version() == "1.0.0"


@needs_git
def test_non_release_tags_are_ignored(repo):
    _git(repo, "tag", "-a", "nightly", "-m", "r")
    _git(repo, "tag", "-a", "v3", "-m", "r")
    assert package_version() == FALLBACK_VERSION


@needs_git
def test_shallow_clone_without_tag_uses_fallback(repo, tmp_path_factory, monkeypatch):
    _git(repo, "tag", "-a", "v4.0.0", "-m", "r")
    (repo / "g.txt").write_text("y")
    _git(repo, "add", "g.txt")
    _git(repo, "commit", "-q", "-m", "more")
    clone = tmp_path_factory.mktemp("clone")
    # --no-tags + depth 1: the tag is outside the clone, as in a default CI checkout.
    subprocess.run(
        ["git", "clone", "-q", "--depth", "1", "--no-tags", f"file://{repo}", str(clone)],
        check=True,
        capture_output=True,
    )
    monkeypatch.setattr(version, "_REPO_ROOT", clone)
    assert package_version() == FALLBACK_VERSION


@needs_git
def test_dirty_tree_appends_dirty_suffix(repo):
    _git(repo, "tag", "-a", "v1.0.0", "-m", "r")
    (repo / "f.txt").write_text("changed")
    assert re.match(r"^1\.0\.0\+g[0-9a-f]{7}\.dirty$", code_version())


def test_outside_git_repo_returns_bare_fallback(monkeypatch):
    monkeypatch.setattr(version, "_run_git", lambda *a: None)
    assert git_revision() == (None, False)
    assert package_version() == FALLBACK_VERSION
    assert code_version() == FALLBACK_VERSION


def test_code_version_is_cached():
    """Repeated calls return the identical string (functools.lru_cache)."""
    a = code_version()
    b = code_version()
    assert a is b  # lru_cache guarantees identity, not just equality


def test_git_revision_handles_missing_git(monkeypatch):
    """If `git` isn't available, both fields default safely."""

    def _raise(*args, **kwargs):
        raise FileNotFoundError("no git")

    monkeypatch.setattr(version.subprocess, "run", _raise)
    sha, dirty = git_revision()
    assert sha is None
    assert dirty is False
    assert code_version() == FALLBACK_VERSION
