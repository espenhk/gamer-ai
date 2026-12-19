"""Unit tests for scripts/release.py (release PR preparation)."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location("release_script", ROOT / "scripts" / "release.py")
release = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(release)

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=tmp_path, check=True, capture_output=True
        )

    git("init", "-q")
    (tmp_path / "framework").mkdir()
    (tmp_path / "framework" / "version.py").write_text('FALLBACK_VERSION: str = "1.0.0"\n')
    (tmp_path / "CHANGELOG.md").write_text("## [Unreleased]\n\n- thing\n\n## [1.0.0] - 2026-01-01\n")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    git("tag", "-a", "v1.0.0", "-m", "r")
    monkeypatch.setattr(release, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(release, "VERSION_PY", tmp_path / "framework" / "version.py")
    monkeypatch.setattr(release, "CHANGELOG", tmp_path / "CHANGELOG.md")
    return tmp_path


@pytest.mark.parametrize("version", ["1.0.0", "0.9.0"])
def test_rejects_version_not_newer_than_latest_tag(repo, monkeypatch, version):
    monkeypatch.setattr(sys, "argv", ["release.py", version])
    with pytest.raises(SystemExit):
        release.main()
    assert 'FALLBACK_VERSION: str = "1.0.0"' in (repo / "framework" / "version.py").read_text()


def test_newer_version_updates_fallback_and_changelog(repo, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["release.py", "1.1.0"])
    release.main()
    assert 'FALLBACK_VERSION: str = "1.1.0"' in (repo / "framework" / "version.py").read_text()
    changelog = (repo / "CHANGELOG.md").read_text()
    assert "## [1.1.0] -" in changelog
    assert changelog.index("## [Unreleased]") < changelog.index("## [1.1.0]") < changelog.index("- thing")
