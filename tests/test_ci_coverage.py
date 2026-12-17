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
import posixpath
import re
import shlex
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
WORKFLOWS = REPO / ".github" / "workflows"
TESTS_YML = WORKFLOWS / "tests.yml"

_SHELL_BREAKS = {"|", "||", "&&", ";", ">", ">>", "2>&1"}
_VALUE_OPTS = {"-p", "-c", "--rootdir", "-o", "--tb", "--maxfail", "-n"}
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


class UnsupportedSelection(AssertionError):
    """A pytest selection this guard cannot evaluate statically (fails loudly)."""


_BARE_NAME = re.compile(r"[A-Za-z_]\w*\Z")

# Test files that are collected by a job but skipped at module level in every
# job that collects them (no job installs the optional dependency).  The guard
# is static and cannot see module-level skips, so each such file must be listed
# here as a deliberate decision.  Adding a file here means "CI never actually
# runs it"; prefer wiring the dependency into a job instead.
ALWAYS_SKIPPED = {
    # pytest.importorskip("stable_baselines3") / ("sb3_contrib"); no workflow
    # installs the SB3/torch stack.
    "tests/test_sb3_policies.py": "no SB3 / sb3-contrib in CI",
}
_MODULE_SKIP = re.compile(r"^(?:pytest\.importorskip\(|pytest\.skip\(.*allow_module_level)", re.M)


def _norm(path: str) -> str:
    return posixpath.normpath(path.replace("\\", "/"))


def _has_marker(rel: str, name: str) -> bool:
    return re.search(rf"pytest\.mark\.{re.escape(name)}\b", (REPO / rel).read_text(encoding="utf-8")) is not None


def _expand(args: list[str]) -> set[str]:
    """Files a pytest invocation collects, given its argv tail.

    Conservative: ``--deselect`` drops the whole file, ``-m <bare name>`` keeps
    only files carrying ``pytest.mark.<name>``, and any other ``-m`` / ``-k``
    expression raises :class:`UnsupportedSelection` (nothing is counted).
    """
    positional: list[str] = []
    ignores: list[str] = []
    ignore_globs: list[str] = []
    deselects: list[str] = []
    marker: str | None = None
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
        elif tok.startswith("--deselect="):
            deselects.append(tok.split("=", 1)[1])
        elif tok == "--deselect":
            deselects.append(next(it, ""))
        elif tok in ("-m", "-k") or tok.startswith(("-m=", "-k=")):
            opt = tok[:2]
            expr = tok[3:] if "=" in tok[:3] else next(it, "")
            if opt == "-m" and _BARE_NAME.match(expr) and marker is None:
                marker = expr
            else:
                raise UnsupportedSelection(f"{opt} {expr!r}: cannot be evaluated statically; use a bare marker name")
        elif tok in _VALUE_OPTS:
            next(it, None)
        elif tok.startswith("-") or "$" in tok:
            continue
        else:
            positional.append(tok)

    collected: set[str] = set()
    for pos in positional:
        path = _norm(pos.split("::", 1)[0])
        if _GLOB_CHARS & set(path):
            matches = [p for p in REPO.glob(path)]
        else:
            matches = [REPO / path]
        for m in matches:
            if m.is_dir():
                collected |= {p.relative_to(REPO).as_posix() for p in m.rglob("test_*.py")}
            elif m.is_file():
                collected.add(m.relative_to(REPO).as_posix())

    ignores = [_norm(i) for i in ignores]
    deselect_files = {_norm(d.split("::", 1)[0]) for d in deselects}

    def _ignored(f: str) -> bool:
        for ig in ignores:
            if f == ig or f.startswith(ig + "/"):
                return True
        if f in deselect_files:
            return True
        return any(fnmatch.fnmatch(f, g) for g in ignore_globs)

    result = {f for f in collected if not _ignored(f)}
    if marker is not None:
        result = {f for f in result if _has_marker(f, marker)}
    return result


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
        s
        for s in _jobs(TESTS_YML)["detect-changes"]["steps"]
        if str(s.get("uses", "")).startswith("dorny/paths-filter")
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
    for probe in (
        "scripts/run_supervised.py",
        "tests/test_run_supervised.py",
        "grid_search.py",
        "distributed/worker.py",
    ):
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


def test_always_skipped_allowlist_is_exact():
    """Module-level skips hide a file from the static guard: each must be listed deliberately."""
    found = {
        p.relative_to(REPO).as_posix()
        for p in (REPO / "tests").rglob("test_*.py")
        if p != Path(__file__) and _MODULE_SKIP.search(p.read_text(encoding="utf-8"))
    }
    assert found == set(ALWAYS_SKIPPED), (
        f"module-level skips {sorted(found)} != ALWAYS_SKIPPED {sorted(ALWAYS_SKIPPED)}; "
        "add/remove the entry deliberately (and document it in tests/README.md)"
    )


@pytest.mark.parametrize(
    "args",
    [
        ["tests/test_grid_search.py", "-m", "integration"],  # file has no such marker
        ["tests/test_grid_search.py", "--deselect", "tests/test_grid_search.py"],
        ["tests/test_grid_search.py", "--deselect=tests/test_grid_search.py::TestX::test_y"],
        ["tests/", "--ignore=./tests/test_grid_search.py", "--ignore-glob=tests/[!t]*"],
        ["./tests/test_grid_search.py", "--ignore=tests/test_grid_search.py"],
    ],
)
def test_expand_does_not_count_selected_away_files(args):
    assert "tests/test_grid_search.py" not in _expand(args)


@pytest.mark.parametrize(
    "args", [["tests/", "-k", "nothing_matches"], ["tests/", "-m", "not slow"], ["tests/", "-m=a or b"]]
)
def test_unsupported_selection_fails_loudly(args):
    with pytest.raises(UnsupportedSelection):
        _expand(args)


def test_bare_marker_keeps_only_marked_files():
    got = _expand(["tests/integration/", "-m", "integration", "-v"])
    assert got == {
        "tests/integration/test_car_racing.py",
        "tests/integration/test_convergence_smoke.py",
        "tests/integration/test_sc2.py",
    }
    assert _expand(["./tests/test_grid_search.py"]) == {"tests/test_grid_search.py"}
