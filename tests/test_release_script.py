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


LOG = (
    "# Changelog\n\n## [Unreleased]\n\n### Added — titled\n\n- old titled\n\n### Fixed\n\n- old fix\n\n"
    "---\n\n## [1.0.0] - 2026-01-01\n\n- first\n"
)


def _entry(repo, name, content):
    directory = repo / "changelog.d"
    directory.mkdir(exist_ok=True)
    (directory / name).write_bytes(content.encode())


def _run_main(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["release.py", *args])
    release.main()


def _released_body(repo):
    text = (repo / "CHANGELOG.md").read_text(encoding="utf-8")
    assert text.startswith("# Changelog\n\n## [Unreleased]\n\n\n---\n\n## [1.1.0] - ")
    body, rest = text.split("## [1.1.0] - ")[1].split("\n\n", 1)[1].split("\n\n---\n\n")
    assert rest == "## [1.0.0] - 2026-01-01\n\n- first\n"
    return body


def test_entries_are_gathered_by_section_number_and_name_then_removed(repo, monkeypatch):
    (repo / "CHANGELOG.md").write_text(LOG, encoding="utf-8")
    _entry(repo, "README.md", "rules\n")
    _entry(repo, "100-b.md", "section: Fixed\n\n- hundred b\n  continued — here\n")
    _entry(repo, "9-z.md", "section: Fixed\n- nine\n- nine again\n")
    _entry(repo, "100-a.md", "\ufeffsection: Fixed\r\n\r\n- hundred a\r\n  windows\r\n")
    _entry(repo, "5-new.md", "section: Removed\n\n- gone\n")
    _run_main(monkeypatch, "1.1.0")
    assert _released_body(repo) == (
        "### Added — titled\n\n- old titled\n\n"
        "### Fixed\n\n- old fix\n- nine\n- nine again\n- hundred a\n  windows\n- hundred b\n  continued — here\n\n"
        "### Removed\n\n- gone"
    )
    assert [p.name for p in (repo / "changelog.d").iterdir()] == ["README.md"]


def test_bullets_stay_inside_their_block(repo, monkeypatch):
    (repo / "CHANGELOG.md").write_text(LOG.replace("### Added — titled", "### Added"), encoding="utf-8")
    _entry(repo, "1-a.md", "section: Added\n\n- new\n")
    _run_main(monkeypatch, "1.1.0")
    assert _released_body(repo) == "### Added\n\n- old titled\n- new\n\n### Fixed\n\n- old fix"


def test_entries_fill_an_empty_unreleased_section(repo, monkeypatch):
    (repo / "CHANGELOG.md").write_text(
        "# Changelog\n\n## [Unreleased]\n\n---\n\n## [1.0.0] - 2026-01-01\n\n- first\n", encoding="utf-8"
    )
    _entry(repo, "1-a.md", "section: Added\n\n- new\n")
    _run_main(monkeypatch, "1.1.0")
    assert _released_body(repo) == "### Added\n\n- new"


@pytest.mark.parametrize("with_readme", [False, True])
def test_no_entry_files_output_is_unchanged(repo, monkeypatch, with_readme):
    (repo / "CHANGELOG.md").write_text(LOG, encoding="utf-8")
    if with_readme:
        _entry(repo, "README.md", "rules\n")
    _run_main(monkeypatch, "1.1.0")
    date = release.datetime.date.today().isoformat()
    # What the script wrote before entry files existed.
    expected = LOG.replace("## [Unreleased]\n\n", f"## [Unreleased]\n\n\n---\n\n## [1.1.0] - {date}\n\n")
    assert (repo / "CHANGELOG.md").read_bytes() == expected.encode()


def test_preview_prints_the_section_and_writes_nothing(repo, monkeypatch, capfdbinary):
    (repo / "CHANGELOG.md").write_text(LOG, encoding="utf-8")
    _entry(repo, "2-a.md", "section: Fixed\n\n- new — fix\n")
    _run_main(monkeypatch, "--preview-unreleased")
    assert capfdbinary.readouterr().out.decode() == (
        "## [Unreleased]\n\n### Added — titled\n\n- old titled\n\n### Fixed\n\n- old fix\n- new — fix\n"
    )
    assert (repo / "CHANGELOG.md").read_text(encoding="utf-8") == LOG
    assert (repo / "changelog.d" / "2-a.md").exists()
    assert 'FALLBACK_VERSION: str = "1.0.0"' in (repo / "framework" / "version.py").read_text()


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("no-number.md", "section: Fixed\n\n- x\n", "name must be"),
        ("1-Upper.md", "section: Fixed\n\n- x\n", "name must be"),
        ("1-a.txt", "section: Fixed\n\n- x\n", "name must be"),
        ("1-a.md", "- x\n", "first line must be"),
        ("1-a.md", "section: Fix\n\n- x\n", "first line must be"),
        ("1-a.md", "section: Fixed\n\n", "has no entry text"),
        ("1-a.md", "section: Fixed\n\ntext\n", "bullets"),
        ("1-a.md", "section: Fixed\n\n- x\n\n## Heading\n", "bullets"),
        ("1-a.md", "section: Fixed\n\n<<<<<<< HEAD\n- x\n=======\n- y\n>>>>>>> main\n", "conflict markers"),
    ],
)
def test_invalid_entry_is_named_and_nothing_is_written(repo, monkeypatch, name, content, message):
    _entry(repo, name, content)
    before = (repo / "CHANGELOG.md").read_bytes()
    for args in (["--check-entries"], ["1.1.0"]):
        with pytest.raises(SystemExit) as exit_info:
            _run_main(monkeypatch, *args)
        assert f"changelog.d/{name}" in str(exit_info.value)
        assert message in str(exit_info.value)
    assert (repo / "CHANGELOG.md").read_bytes() == before
    assert 'FALLBACK_VERSION: str = "1.0.0"' in (repo / "framework" / "version.py").read_text()
    assert (repo / "changelog.d" / name).exists()


def test_second_run_for_the_same_version_changes_nothing(repo, monkeypatch):
    _run_main(monkeypatch, "1.1.0")
    before = (repo / "CHANGELOG.md").read_bytes()
    _entry(repo, "2-late.md", "section: Fixed\n\n- late\n")
    with pytest.raises(SystemExit, match="already has"):
        _run_main(monkeypatch, "1.1.0")
    assert (repo / "CHANGELOG.md").read_bytes() == before
    assert (repo / "changelog.d" / "2-late.md").exists()


def test_non_utf8_entry_is_named_and_nothing_is_written(repo, monkeypatch):
    (repo / "changelog.d").mkdir()
    (repo / "changelog.d" / "1-a.md").write_bytes("section: Fixed\n\n- café\n".encode("cp1252"))
    before = (repo / "CHANGELOG.md").read_bytes()
    for args in (["--check-entries"], ["1.1.0"]):
        with pytest.raises(SystemExit, match=r"changelog\.d/1-a\.md: is not UTF-8"):
            _run_main(monkeypatch, *args)
    assert (repo / "CHANGELOG.md").read_bytes() == before
    assert 'FALLBACK_VERSION: str = "1.0.0"' in (repo / "framework" / "version.py").read_text()


def test_repository_entry_files_are_valid(monkeypatch):
    _run_main(monkeypatch, "--check-entries")
