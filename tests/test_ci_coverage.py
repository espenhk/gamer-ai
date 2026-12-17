"""Guard: every ``tests/**/test_*.py`` file must be run by some CI job.

The workflows under ``.github/workflows/`` pick jobs by path filter and each
job runs an explicit set of test files.  A test file that no job runs can fail
unnoticed on an approved PR.  This test statically reads the ``pytest``
invocations in the workflow files and fails when a test file is run by none of
them.  It also checks that, for ``tests.yml``, a job's own path filter matches
the test files the job runs (so editing a test triggers the job that runs it).

Nothing is executed: the workflow YAML is parsed and the ``pytest`` command
lines are expanded against the files on disk.
"""

from __future__ import annotations

import fnmatch
import re
import shlex
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
WORKFLOWS = REPO / ".github" / "workflows"
TESTS_YML = WORKFLOWS / "tests.yml"

_SHELL_BREAKS = {"|", "||", "&&", ";", ">", ">>", "2>&1"}
_VALUE_OPTS = {"-m", "-k", "-p", "-c", "--rootdir", "-o", "--tb", "--maxfail", "-n"}
_GLOB_CHARS = set("*?[")


def _all_test_files() -> set[str]:
    return {p.relative_to(REPO).as_posix() for p in (REPO / "tests").rglob("test_*.py")}


def _pytest_commands(run_script: str) -> list[list[str]]:
    """Return the argv tail (after ``pytest``) of each pytest call in a ``run:`` block."""
    script = run_script.replace("\\\n", " ")
    commands: list[list[str]] = []
    for line in script.splitlines():
        if "pytest" not in line:
            continue
        try:
            tokens = shlex.split(line, comments=True)
        except ValueError:
            continue
        if "pytest" not in tokens:
            continue
        tail: list[str] = []
        for tok in tokens[tokens.index("pytest") + 1 :]:
            if tok in _SHELL_BREAKS:
                break
            tail.append(tok)
        commands.append(tail)
    return commands


def _expand(args: list[str]) -> set[str]:
    """Files a pytest invocation collects, given its argv tail."""
    positional: list[str] = []
    ignores: list[str] = []
    ignore_globs: list[str] = []
    it = iter(args)
    for tok in it:
        if tok.startswith("--ignore-glob="):
            ignore_globs.append(tok.split("=", 1)[1])
        elif tok == "--ignore-glob":
            ignore_globs.append(next(it, ""))
        elif tok.startswith("--ignore="):
            ignores.append(tok.split("=", 1)[1])
        elif tok == "--ignore":
            ignores.append(next(it, ""))
        elif tok in _VALUE_OPTS:
            next(it, None)
        elif tok.startswith("-") or "$" in tok:
            continue
        else:
            positional.append(tok)

    collected: set[str] = set()
    for pos in positional:
        path = pos.split("::", 1)[0]
        if _GLOB_CHARS & set(path):
            matches = [p for p in REPO.glob(path)]
        else:
            matches = [REPO / path]
        for m in matches:
            if m.is_dir():
                collected |= {p.relative_to(REPO).as_posix() for p in m.rglob("test_*.py")}
            elif m.is_file():
                collected.add(m.relative_to(REPO).as_posix())

    def _ignored(f: str) -> bool:
        for ig in ignores:
            ig = ig.rstrip("/")
            if f == ig or f.startswith(ig + "/"):
                return True
        return any(fnmatch.fnmatch(f, g) for g in ignore_globs)

    return {f for f in collected if not _ignored(f)}


def _jobs(workflow: Path) -> dict[str, dict]:
    return (yaml.safe_load(workflow.read_text(encoding="utf-8")) or {}).get("jobs", {}) or {}


def _job_files(job: dict) -> set[str]:
    files: set[str] = set()
    for step in job.get("steps", []) or []:
        run = step.get("run")
        if run:
            for cmd in _pytest_commands(run):
                files |= _expand(cmd)
    return files


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    out, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out += "(?:.*/)?"
            i += 3
        elif pattern.startswith("**", i):
            out += ".*"
            i += 2
        elif pattern[i] == "*":
            out += "[^/]*"
            i += 1
        elif pattern[i] == "?":
            out += "[^/]"
            i += 1
        else:
            out += re.escape(pattern[i])
            i += 1
    return re.compile(out + r"\Z")


def _filters() -> dict[str, list[re.Pattern[str]]]:
    """``detect-changes`` filter name -> compiled path patterns (tests.yml)."""
    step = next(
        s for s in _jobs(TESTS_YML)["detect-changes"]["steps"] if str(s.get("uses", "")).startswith("dorny/paths-filter")
    )
    raw = yaml.safe_load(step["with"]["filters"])
    return {name: [_glob_to_regex(p) for p in patterns] for name, patterns in raw.items()}


def test_every_test_file_is_run_by_some_job():
    covered: set[str] = set()
    for wf in sorted(WORKFLOWS.glob("*.yml")):
        for job in _jobs(wf).values():
            covered |= _job_files(job)
    orphans = sorted(_all_test_files() - covered)
    assert not orphans, (
        "These test files are run by no CI job (see 'Registering a new test file' in tests/README.md):\n  "
        + "\n  ".join(orphans)
    )


def test_job_path_filters_match_the_tests_they_run():
    """Editing a test file must trigger the job that runs it."""
    filters = _filters()
    problems: list[str] = []
    for name, job in _jobs(TESTS_YML).items():
        m = re.search(r"outputs\.(\w+)", str(job.get("if", "")))
        if not m:
            continue
        patterns = filters[m.group(1)]
        for f in sorted(_job_files(job)):
            if not any(p.match(f) for p in patterns):
                problems.append(f"{name}: {f} is run but not matched by the '{m.group(1)}' path filter")
    assert not problems, "\n".join(problems)


def test_scripts_changes_trigger_the_framework_job():
    """``scripts/**`` (e.g. scripts/run_supervised.py) is covered by tests/ in the framework job."""
    patterns = _filters()["framework"]
    for probe in ("scripts/run_supervised.py", "tests/test_run_supervised.py", "grid_search.py", "distributed/worker.py"):
        assert any(p.match(probe) for p in patterns), probe


@pytest.mark.parametrize(
    "args, expected",
    [
        (["tests/test_grid_search.py"], {"tests/test_grid_search.py"}),
        (["tests/", "--ignore=tests/integration/", "--ignore-glob=tests/test_sc2_*.py"], None),
    ],
)
def test_expand_honours_ignores(args, expected):
    files = _expand(args)
    if expected is not None:
        assert files == expected
    else:
        assert "tests/test_grid_search.py" in files
        assert not any(f.startswith("tests/integration/") for f in files)
        assert not any(f.startswith("tests/test_sc2_") for f in files)
