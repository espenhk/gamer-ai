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

import ast
import fnmatch
import io
import posixpath
import re
import shlex
import subprocess
import tokenize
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

# Module-level skips (``pytest.importorskip(...)``, ``pytest.skip(...,
# allow_module_level=True)``, ``raise unittest.SkipTest``) hide a file from this
# static guard: a job may "collect" it yet it never runs.  Every such file must
# be registered below, in exactly ONE of the two dicts.  Entries for files that
# do not exist in the checkout are ignored (so they can be added ahead of, or
# stay behind after, a branch that adds/removes the file).
#
# 1. The optional dependency is installed by a job: map file -> "<workflow
#    file>:<job id>".  The guard checks that job really runs the file.
DEP_INSTALLED_BY = {
    # Pre-registered for open PRs #522 / #521 so merge order cannot turn main
    # red.  Ignored while the file is absent; verified (job really runs the
    # file) once the file lands.  Register new Box2D / mujoco tests the same way.
    "tests/test_car_racing_lateral_offset.py": "integration-tests.yml:car-racing",
    "tests/test_car_racing_render_skip.py": "integration-tests.yml:car-racing",
    "tests/test_car_racing_policies.py": "integration-tests.yml:car-racing",
    "tests/test_car_racing_qtable.py": "integration-tests.yml:car-racing",
    "tests/integration/test_gym_mujoco.py": "integration-tests.yml:gym-mujoco",
    # pytest.importorskip("stable_baselines3") / ("sb3_contrib"); the test-sb3
    # job installs CPU torch + SB3.  test-framework still collects (and skips) it.
    "tests/test_sb3_policies.py": "tests.yml:test-sb3",
    # pytest.importorskip("pysc2..."); the sc2 job pip-installs PySC2.
    "tests/test_sc2_client_realmodules.py": "integration-tests.yml:sc2",
}
# 2. No job installs the dependency, so CI never actually runs the file:
#    map file -> reason.  Prefer wiring the dependency into a job instead.
ALWAYS_SKIPPED: dict[str, str] = {}


def _norm(path: str) -> str:
    return posixpath.normpath(path.replace("\\", "/"))


def _is_skip_call(node: ast.AST) -> bool:
    if isinstance(node, ast.Call):
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
        if name == "importorskip":
            return True
        if name == "skip" and any(k.arg == "allow_module_level" for k in node.keywords):
            return True
    if isinstance(node, ast.Raise) and node.exc is not None:
        exc = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
        return (exc.attr if isinstance(exc, ast.Attribute) else getattr(exc, "id", "")) == "SkipTest"
    return False


def _module_level_skip(path: Path) -> bool:
    """True if the module skips itself at import time (not inside a function/class)."""

    def walk(stmts) -> bool:
        for st in stmts:
            if isinstance(st, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                continue
            if any(_is_skip_call(n) for n in _shallow_nodes(st)):
                return True
            for field in ("body", "orelse", "finalbody", "handlers"):
                child = getattr(st, field, None)
                if child and walk([c for c in child if isinstance(c, ast.stmt) or hasattr(c, "body")]):
                    return True
        return False

    return walk(ast.parse(path.read_text(encoding="utf-8")).body)


def _shallow_nodes(st: ast.AST):
    """Nodes of one statement, not descending into nested statements' bodies or defs."""
    todo = [st]
    while todo:
        n = todo.pop()
        yield n
        for child in ast.iter_child_nodes(n):
            if isinstance(child, ast.stmt | ast.ExceptHandler):
                continue
            todo.append(child)


def _has_marker(path: Path, name: str) -> bool:
    """True if the file mentions ``pytest.mark.<name>`` outside comments."""
    src = path.read_text(encoding="utf-8")
    code = "".join(t.string for t in tokenize.generate_tokens(io.StringIO(src).readline) if t.type != tokenize.COMMENT)
    return re.search(rf"pytest\.mark\.{re.escape(name)}\b", code) is not None


def _expand(args: list[str], root: Path = REPO) -> set[str]:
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
    collect_only = False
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
        elif tok in ("--co", "--collect-only"):
            collect_only = True
        elif tok in ("-m", "-k") or (tok.startswith(("-m", "-k")) and not tok.startswith("--")):
            opt = tok[:2]
            expr = next(it, "") if tok == opt else tok[2:].removeprefix("=")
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
            matches = [p for p in root.glob(path)]
        else:
            matches = [root / path]
        for m in matches:
            if m.is_dir():
                collected |= {p.relative_to(root).as_posix() for p in m.rglob("test_*.py")}
            elif m.is_file():
                collected.add(m.relative_to(root).as_posix())

    ignores = [_norm(i) for i in ignores]
    deselect_files = {_norm(d.split("::", 1)[0]) for d in deselects}

    def _ignored(f: str) -> bool:
        for ig in ignores:
            if f == ig or f.startswith(ig + "/"):
                return True
        if f in deselect_files:
            return True
        return any(fnmatch.fnmatch(f, g) for g in ignore_globs)

    if collect_only:
        return set()  # --collect-only runs nothing
    result = {f for f in collected if not _ignored(f)}
    if marker is not None:
        result = {f for f in result if _has_marker(root / f, marker)}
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


def _paths_filter(workflow: Path, job_id: str) -> dict[str, list[str]]:
    step = next(s for s in _jobs(workflow)[job_id]["steps"] if str(s.get("uses", "")).startswith("dorny/paths-filter"))
    return yaml.safe_load(step["with"]["filters"])


def _ignored_patterns() -> list[str]:
    """Paths the catch-all (`framework` output) deliberately does not run for."""
    step = next(s for s in _jobs(TESTS_YML)["detect-changes"]["steps"] if s.get("id") == "relevant")
    return [p for p in step["env"]["IGNORED"].splitlines() if p.strip()]


class _CatchAll:
    """Everything except the IGNORED paths (``*`` crosses ``/`` like bash ``==``)."""

    def match(self, path: str) -> bool:
        return not any(fnmatch.fnmatchcase(path, pat) for pat in _ignored_patterns())


def _filters() -> dict[str, list]:
    """``detect-changes`` output name -> objects with ``.match(path)`` (tests.yml)."""
    out: dict[str, list] = {
        name: [_glob_to_regex(p) for p in patterns]
        for name, patterns in _paths_filter(TESTS_YML, "detect-changes").items()
    }
    out["framework"] = [_CatchAll()]
    return out


def _tracked_files() -> list[str]:
    res = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True)
    if res.returncode != 0:
        pytest.skip("not a git checkout")
    return res.stdout.splitlines()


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


def test_tests_workflow_runs_everything_on_push_to_main():
    """A push to main must run every job, not just the ones a path filter selects."""
    wf = yaml.safe_load(TESTS_YML.read_text(encoding="utf-8"))
    triggers = wf.get("on", wf.get(True))
    assert triggers["push"]["branches"] == ["main"]
    jobs = _jobs(TESTS_YML)
    outputs = jobs["detect-changes"]["outputs"]
    # framework is computed by the "relevant" step, which returns true for any non-PR event.
    unforced = [k for k, v in outputs.items() if k != "framework" and "github.event_name == 'push'" not in str(v)]
    assert not unforced, f"detect-changes outputs not forced on for push: {unforced}"
    relevant = next(s for s in jobs["detect-changes"]["steps"] if s.get("id") == "relevant")
    assert '"$EVENT" != "pull_request"' in relevant["run"]
    assert outputs["framework"] == "${{ steps.relevant.outputs.framework }}"


_DRAFT_GATE = "${{ !github.event.pull_request.draft }}"


def test_every_job_is_gated_only_by_detect_changes_outputs():
    """A job whose `if` uses anything else (e.g. a draft check) could silently skip on push."""
    jobs = _jobs(TESTS_YML)
    outputs = set(jobs["detect-changes"]["outputs"])
    problems = []
    for name, job in jobs.items():
        cond = str(job.get("if", "")).strip()
        if name in ("pre-commit", "detect-changes"):
            if cond != _DRAFT_GATE:
                problems.append(f"{name}: if must be exactly {_DRAFT_GATE!r}, got {cond!r}")
            continue
        m = re.fullmatch(r"needs\.detect-changes\.outputs\.(\w+) == 'true'", cond)
        if not m or m.group(1) not in outputs:
            problems.append(f"{name}: if must be `needs.detect-changes.outputs.<output> == 'true'`, got {cond!r}")
        if "detect-changes" not in ([job["needs"]] if isinstance(job.get("needs"), str) else job.get("needs", [])):
            problems.append(f"{name}: must declare needs: detect-changes")
    assert not problems, "\n".join(problems)


def test_every_detect_changes_output_has_a_filter_and_a_job():
    jobs = _jobs(TESTS_YML)
    outputs = set(jobs["detect-changes"]["outputs"])
    filters = set(_paths_filter(TESTS_YML, "detect-changes")) | {"framework"}
    assert outputs == filters, f"outputs vs filters differ: {sorted(outputs ^ filters)}"
    used = {m.group(1) for j in jobs.values() for m in [re.search(r"outputs\.(\w+)", str(j.get("if", "")))] if m}
    assert outputs <= used, f"outputs no job uses: {sorted(outputs - used)}"


def test_every_game_folder_runs_tests_on_change():
    """Done-when of #533: a PR touching any games/<game>/ folder runs that game's tests (at least the generic suite)."""
    filters = _filters()
    games = sorted(p.name for p in (REPO / "games").iterdir() if p.is_dir() and not p.name.startswith("__"))
    assert games, "no games found"
    for game in games:
        probe = f"games/{game}/anything.py"
        assert any(p.match(probe) for p in filters["framework"]), f"games/{game}/ does not trigger the generic suite"


def test_catch_all_ignores_only_paths_no_test_can_observe():
    """Source, tests, workflows and markdown (read by tests) must never be ignored."""
    catch_all = _CatchAll()
    ignorable = [f for f in _tracked_files() if not catch_all.match(f)]
    bad = [
        f
        for f in ignorable
        if f.endswith((".py", ".yml", ".yaml", ".md", ".toml", ".lock", ".sh"))
        and not f.startswith(("plans/", "infrastructure/", "graphify-out/"))
    ]
    assert not bad, f"catch-all ignores files tests or CI may depend on: {bad[:10]}"
    for probe in (
        ".pre-commit-config.yaml",
        ".github/workflows/integration-tests.yml",
        "new_root_module.py",
        "CLAUDE.md",
    ):
        assert catch_all.match(probe), probe


@pytest.mark.parametrize(
    "workflow, job_id", [("tests.yml", "detect-changes"), ("integration-tests.yml", "detect-changes")]
)
def test_path_filter_entries_match_something_in_the_tree(workflow, job_id):
    """A dead filter entry (renamed/removed path) silently stops triggering its job."""
    files = _tracked_files()
    dead = []
    for name, patterns in _paths_filter(WORKFLOWS / workflow, job_id).items():
        for pat in patterns:
            rx = _glob_to_regex(pat)
            if not any(rx.match(f) for f in files):
                dead.append(f"{workflow}:{name}: {pat}")
    assert not dead, "path-filter entries that match no tracked file:\n  " + "\n  ".join(dead)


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


def _registered() -> dict[str, str]:
    both = set(DEP_INSTALLED_BY) & set(ALWAYS_SKIPPED)
    assert not both, f"registered in both DEP_INSTALLED_BY and ALWAYS_SKIPPED: {sorted(both)}"
    return {f: v for f, v in {**ALWAYS_SKIPPED, **DEP_INSTALLED_BY}.items() if (REPO / f).is_file()}


def test_module_level_skips_are_registered_exactly():
    """Each module-level-skipping file must be registered deliberately (see the dicts above)."""
    found = {
        p.relative_to(REPO).as_posix()
        for p in (REPO / "tests").rglob("test_*.py")
        if p != Path(__file__) and _module_level_skip(p)
    }
    registered = set(_registered())
    assert found == registered, (
        f"unregistered module-level skips: {sorted(found - registered)}; "
        f"registered but no longer skipping: {sorted(registered - found)}. "
        "Register in DEP_INSTALLED_BY (a job installs the dependency) or ALWAYS_SKIPPED; see tests/README.md"
    )


def test_dep_installed_by_job_really_runs_the_file():
    for f, ref in DEP_INSTALLED_BY.items():
        if not (REPO / f).is_file():
            continue
        wf, _, job = ref.partition(":")
        jobs = _jobs(WORKFLOWS / wf)
        assert job in jobs, f"{f}: no job {ref!r}"
        assert f in _job_files(jobs[job]), f"{f}: job {ref!r} does not run it"


def test_registration_ignores_missing_files(monkeypatch):
    # File AND workflow AND job all absent: must be ignored without error.
    monkeypatch.setitem(DEP_INSTALLED_BY, "tests/test_does_not_exist_yet.py", "no-such-workflow.yml:nope")
    assert "tests/test_does_not_exist_yet.py" not in _registered()
    test_dep_installed_by_job_really_runs_the_file()  # must not raise for the missing file


def test_module_skip_detection(tmp_path):
    cases = {
        "a": "import pytest\npytest.importorskip('x')\n",
        "b": "import pytest\nx = pytest.importorskip('x')\n",
        "c": "import pytest\ntry:\n    import y\nexcept ImportError:\n    pytest.skip('n', allow_module_level=True)\n",
        "d": "import unittest\nif True:\n    raise unittest.SkipTest('n')\n",
    }
    for name, src in cases.items():
        (tmp_path / f"{name}.py").write_text(src)
        assert _module_level_skip(tmp_path / f"{name}.py"), name
    (tmp_path / "e.py").write_text(
        "import pytest\ndef test_a():\n    pytest.importorskip('x')\nclass T:\n    def t(self):\n        pytest.skip('s')\n"
    )
    assert not _module_level_skip(tmp_path / "e.py")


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


def test_bare_marker_keeps_only_marked_files(tmp_path):
    d = tmp_path / "tests" / "integration"
    d.mkdir(parents=True)
    (d / "test_marked.py").write_text("import pytest\npytestmark = pytest.mark.integration\n")
    (d / "test_unmarked.py").write_text("def test_a():\n    pass\n")
    (d / "test_commented.py").write_text("# pytest.mark.integration is only mentioned here\n")
    for opt in (["-m", "integration"], ["-mintegration"]):
        assert _expand(["tests/integration/", *opt, "-v"], root=tmp_path) == {"tests/integration/test_marked.py"}
    assert _expand(["./tests/test_grid_search.py"]) == {"tests/test_grid_search.py"}


def test_attached_short_options_and_collect_only():
    for bad in (["tests/", "-knothing"], ["tests/", "-mnot slow"]):
        with pytest.raises(UnsupportedSelection):
            _expand(bad)
    assert _expand(["tests/", "--collect-only"]) == set()
    assert _expand(["tests/", "--co"]) == set()
