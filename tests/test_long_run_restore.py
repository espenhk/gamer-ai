"""Restoring a long run on another machine (issue #707).

Each "machine" is a temporary copy of the code, run as the real
``scripts/long_run.py`` with the real trainer on ``gym_classic``, against a
local bare repository.

Training is the slow part, so each starting snapshot is trained once for the
module and copied per test.  A test that only asks where a run lands replaces
the trainer with a no-op that notes its command line, which is what decides the
folder and track a chunk trains.
"""

from __future__ import annotations

import compileall
import gzip
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml

from framework.snapshot import GitSnapshotStore

ROOT = Path(__file__).resolve().parent.parent
BRANCH = "runs/x"
GRID_FOLDER = "experiments/gym_classic/genetic/Acrobot-v1/x"
#: The name form's snapshot has a nested name, so part of it can be tried.
NAME_FOLDER = "experiments/gym_classic/genetic/Acrobot-v1/foo/x"
#: One made without --track, so no override is recorded.
PLAIN_FOLDER = "experiments/gym_classic/genetic/CartPole-v1/x"
FORMS = ["name", "grid"]
FOLDERS = {"name": NAME_FOLDER, "grid": GRID_FOLDER, "plain": PLAIN_FOLDER}


#: The checkout every machine is copied from, filled by the ``template`` fixture.
_TEMPLATE: list[Path] = []


@pytest.fixture(scope="module", autouse=True)
def template(tmp_path_factory):
    """The code, copied and compiled once: compiling it per machine costs more than the calls."""
    path = tmp_path_factory.mktemp("template")
    ignore = shutil.ignore_patterns("__pycache__", "experiments", "runs", "replays", "tracks")
    for name in ("framework", "games", "distributed", "scripts"):
        shutil.copytree(ROOT / name, path / name, ignore=ignore)
    for name in ("main.py", "grid_search.py"):
        shutil.copy(ROOT / name, path / name)
    grid = path / "grid_search.py"  # its pause between combinations is no part of what is tested
    grid.write_text(grid.read_text().replace("sleep(10)", "sleep(0)"))
    compileall.compile_dir(path, quiet=2)
    _TEMPLATE.append(path)
    yield
    _TEMPLATE.clear()


def _machine(path: Path, **master: object) -> Path:
    """A fresh checkout, its gym_classic master config overridden by *master*."""
    shutil.copytree(_TEMPLATE[0], path)
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    config = path / "games" / "gym_classic" / "config" / "training_params.yaml"
    params = {**yaml.safe_load(config.read_text()), "n_sims": 1000, "probe_s": 1.0, **master}
    params["policy_params"] = {"population_size": 2, "elite_k": 1}
    config.write_text(yaml.safe_dump(params))
    return path


def _grid(machine: Path) -> None:
    training = {"map_name": "CartPole-v1", "policy_type": "genetic", "n_sims": 1000, "speed": 1.0}
    training |= {"use_env_episode_length": True, "in_game_episode_s": 10.0, "mutation_scale": 0.05}
    training["policy_params"] = {"population_size": 2, "elite_k": 1}
    (machine / "x.yaml").write_text(
        yaml.safe_dump({"base_name": "x", "game": "gym_classic", "training_params": training, "reward_params": {}})
    )


def _long_run(machine: Path, remote: Path, *args: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "scripts/long_run.py", *args, "--remote", str(remote), "--run-name", "x"]
    return subprocess.run(cmd, cwd=machine, capture_output=True, text=True, timeout=600)


def _chunk(machine: Path, remote: Path, *args: str) -> None:
    proc = _long_run(machine, remote, *args, "--max-iterations", "1")
    assert proc.returncode == 0, proc.stdout + proc.stderr


def _status(remote: Path) -> dict:
    cmd = ["git", "-C", str(remote), "show", f"{BRANCH}:status.json"]
    return json.loads(subprocess.run(cmd, check=True, capture_output=True).stdout)


def _files(machine: Path) -> dict[str, bytes]:
    """The experiment files of a machine, without the harness's own bookkeeping."""
    root = machine / "experiments"
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file() and p.name not in (".long_run_state.json", ".x.lock") and ".pre-restore-" not in p.as_posix()
    }


def _folders(machine: Path) -> set[str]:
    return {p.parent.relative_to(machine).as_posix() for p in machine.glob("experiments/**/training_params.yaml")}


def _form(form: str, machine: Path) -> list[str]:
    """The arguments that name the run of the snapshot *form* on *machine*."""
    if form == "grid":
        _grid(machine)
        return ["--grid-config", "x.yaml"]
    return ["foo/x" if form == "name" else "x"]


def _train_snapshot(form: str, root: Path) -> tuple[Path, Path]:
    first, remote = _machine(root / "first"), root / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    track = [] if form == "plain" else ["--track", "Acrobot-v1"]
    _chunk(first, remote, *_form(form, first), "--game", "gym_classic", *track)
    assert _folders(first) == {FOLDERS[form]}
    return first, remote


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """``(machine, remote)`` of each starting snapshot; they are trained side by side."""
    roots = {form: tmp_path_factory.mktemp(form) for form in FOLDERS}
    with ThreadPoolExecutor(len(roots)) as pool:
        return dict(zip(roots, pool.map(_train_snapshot, roots, roots.values()), strict=True))


@pytest.fixture
def start(trained, tmp_path):
    """A copy of a starting snapshot for one test to change."""

    def copy(form: str) -> tuple[Path, Path]:
        first, remote = trained[form]
        shutil.copytree(first, tmp_path / "first")
        shutil.copytree(remote, tmp_path / "remote.git")
        return tmp_path / "first", tmp_path / "remote.git"

    return copy


# Stands in for main.py and for grid_search.py run as a script: notes its command line.
_NOTE_ARGV = "import json, sys; open('argv.json', 'w').write(json.dumps(sys.argv))"


def _restore_only(machine: Path, remote: Path, *args: str) -> list[str]:
    """A call that restores and trains nothing; returns the trainer's command line."""
    (machine / "main.py").write_text(_NOTE_ARGV + "\n")
    grid = machine / "grid_search.py"  # still imported to place a --grid-config run
    guard = 'if __name__ == "__main__":'
    grid.write_text(grid.read_text().replace(guard, f"{guard}\n    {_NOTE_ARGV}\n    raise SystemExit(0)\nif False:"))
    _chunk(machine, remote, *args)
    return json.loads((machine / "argv.json").read_text())


def _command(form: str, machine: Path, argument: str, track: str | None = "Acrobot-v1") -> list[str]:
    """The exact command line a chunk must start its trainer with."""
    script = ["grid_search.py", str(machine.resolve() / "x.yaml")] if form == "grid" else ["main.py", argument]
    return [*script, "--game", "gym_classic", "--no-interrupt", *(["--track", track] if track else [])]


def _strip_record(remote: Path, machine: Path, tmp_path: Path, *, no_chunk: bool = False) -> None:
    """Rewrite the branch as a snapshot from before the folder and track were recorded.

    *no_chunk* also removes everything a finished chunk left behind.
    """
    store = GitSnapshotStore(machine, str(remote), BRANCH)
    tip = store.remote_tip()
    store.fetch(tip)
    status = store.read_json(tip, "status.json")
    del status["experiment_path"], status["track"]
    old = tmp_path / "old"
    store.restore(tip, old)
    if no_chunk:
        shutil.rmtree(old / "chunks")
        (old / "results" / "experiment_data.json").unlink(missing_ok=True)
    store.push(old, status, "", expected=tip)


@pytest.mark.parametrize("given", [True, False], ids=["track-given", "track-omitted"])
@pytest.mark.parametrize("form", FORMS)
def test_fresh_machine_restores_to_the_recorded_folder_and_trains_it(tmp_path, start, form, given):
    first, remote = start(form)
    folder = FOLDERS[form]
    assert (_status(remote)["experiment_path"], _status(remote)["track"]) == (folder, "Acrobot-v1")

    # The fresh machine's master config names another policy type.
    fresh = _machine(tmp_path / "fresh", policy_type="hill_climbing")
    args = [*_form(form, fresh), *(["--game", "gym_classic", "--track", "Acrobot-v1"] if given else [])]
    status = _long_run(first, remote, *_form(form, first), "--status").stdout
    assert _long_run(fresh, remote, *_form(form, fresh), "--status").stdout == status
    assert folder in status

    if given:  # where it trains is settled by the command line; the omitted case trains for real
        assert _restore_only(fresh, remote, *args) == _command(form, fresh, "foo/x")
        assert _folders(fresh) == {folder}
        assert (_status(remote)["experiment_path"], _status(remote)["track"]) == (folder, "Acrobot-v1")
        return
    _chunk(fresh, remote, *args)
    assert _folders(fresh) == {folder}
    assert (_status(remote)["iterations_done"], _status(remote)["track"]) == (2, "Acrobot-v1")
    chunks = sorted((fresh / folder / "chunks").glob("chunk_*.json.gz"))
    assert len(chunks) == 2
    data = json.loads(gzip.decompress(chunks[-1].read_bytes()))
    assert (data["track"], data["training_params"]["policy_type"]) == ("Acrobot-v1", "genetic")


@pytest.mark.parametrize(("form", "snapshot"), [("name", "plain"), ("grid", "grid")], ids=FORMS)
def test_both_machines_hold_the_same_files_after_a_restore(tmp_path, start, form, snapshot):
    first, remote = start(snapshot)
    fresh = _machine(tmp_path / "fresh", policy_type="hill_climbing")
    _restore_only(fresh, remote, *_form(snapshot, fresh), "--game", "gym_classic")
    # The first machine's next call keeps its own folder; the branch is what both must match.
    _restore_only(first, remote, *_form(snapshot, first), "--takeover")
    # Only the run's folder travels; a grid search's __summary beside it is rebuilt by each chunk.
    run = FOLDERS[snapshot].removeprefix("experiments/") + "/"
    kept, restored = ({k: v for k, v in _files(m).items() if k.startswith(run)} for m in (first, fresh))
    assert restored and kept == restored


def test_directory_form_restores_without_game_or_track(tmp_path, start):
    _, remote = start("name")
    fresh = _machine(tmp_path / "fresh")
    argv = _restore_only(fresh, remote, NAME_FOLDER)
    assert argv == _command("name", fresh, str(fresh.resolve() / NAME_FOLDER))
    assert _folders(fresh) == {NAME_FOLDER}


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["foo/x", "--track", "CartPole-v1"], "conflicts with runs/x"),
        (["foo/x", "--game", "car_racing"], "conflicts with runs/x"),
        (["experiments/gym_classic/genetic/CartPole-v1/foo/x"], "holds the run in"),
        (["y"], "not one named 'y'"),
    ],
    ids=["track", "game", "directory", "name"],
)
def test_conflicting_arguments_are_refused_before_anything_is_written(tmp_path, start, args, message):
    _, remote = start("name")
    tip = _status(remote)["updated_at"]
    fresh = _machine(tmp_path / "fresh")
    proc = _long_run(fresh, remote, *args, "--max-iterations", "1", "--takeover")
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert message in proc.stderr
    assert not (fresh / "experiments").exists()
    assert _status(remote)["updated_at"] == tip


@pytest.mark.parametrize("name", ["x", "foo", "bar/foo/x"])
def test_part_of_a_nested_name_is_refused(tmp_path, start, name):
    _, remote = start("name")
    fresh = _machine(tmp_path / "fresh")
    proc = _long_run(fresh, remote, name, "--game", "gym_classic", "--max-iterations", "1", "--takeover")
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert f"not one named {name!r}" in proc.stderr
    assert not (fresh / "experiments").exists()
    assert _status(remote)["iterations_done"] == 1


@pytest.mark.parametrize(
    "spelling", ["foo/x", "foo/x/", "foo//x", NAME_FOLDER, f"./{NAME_FOLDER}", "{machine}/" + NAME_FOLDER]
)
def test_every_spelling_of_the_name_trains_in_the_recorded_folder(tmp_path, start, spelling):
    _, remote = start("name")
    fresh = _machine(tmp_path / "fresh", policy_type="hill_climbing")
    argv = _restore_only(fresh, remote, spelling.format(machine=fresh), "--game", "gym_classic")
    argument = str(fresh.resolve() / NAME_FOLDER) if "experiments" in spelling else "foo/x"
    assert argv == _command("name", fresh, argument)
    assert _folders(fresh) == {NAME_FOLDER}
    assert _status(remote)["experiment_path"] == NAME_FOLDER


def test_grid_config_that_means_another_folder_is_refused(tmp_path, start):
    _, remote = start("grid")
    fresh = _machine(tmp_path / "fresh")
    args = _form("grid", fresh)
    (fresh / "x.yaml").write_text((fresh / "x.yaml").read_text().replace("genetic", "cmaes"))
    proc = _long_run(fresh, remote, *args, "--game", "gym_classic", "--max-iterations", "1", "--takeover")
    assert proc.returncode == 2 and "holds the run in" in proc.stderr
    assert not (fresh / "experiments").exists()


@pytest.mark.parametrize("form", FORMS)
def test_another_run_in_the_destination_is_not_overwritten(tmp_path, start, form):
    first, remote = start(form)
    folder = FOLDERS[form]
    fresh = _machine(tmp_path / "fresh")
    (fresh / folder).mkdir(parents=True)
    (fresh / folder / "training_params.yaml").write_text("policy_type: genetic\nmap_name: Acrobot-v1\n")
    before = _files(fresh)
    proc = _long_run(fresh, remote, *_form(form, fresh), "--game", "gym_classic", "--max-iterations", "1", "--takeover")
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "already holds a run" in proc.stderr and "Move the folder away" in proc.stderr
    assert _files(fresh) == before
    assert list((fresh / folder).parent.iterdir()) == [fresh / folder]

    # The folder of runs/x is not replaced by what another branch holds.
    subprocess.run(["git", "-C", str(remote), "update-ref", "refs/heads/runs/y", BRANCH], check=True)
    before = _files(first)
    args = [*_form(form, first), "--game", "gym_classic", "--branch", "runs/y"]
    proc = _long_run(first, remote, *args, "--max-iterations", "1", "--takeover")
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "belongs to runs/x" in proc.stderr
    assert _files(first) == before


def test_another_run_of_the_same_name_elsewhere_is_refused(tmp_path, start):
    _, remote = start("name")
    fresh = _machine(tmp_path / "fresh")
    other = fresh / "experiments" / "gym_classic" / "cmaes" / "Acrobot-v1" / "foo" / "x"
    other.mkdir(parents=True)
    (other / "training_params.yaml").write_text("policy_type: cmaes\nmap_name: Acrobot-v1\n")
    proc = _long_run(fresh, remote, "foo/x", "--game", "gym_classic", "--max-iterations", "1", "--takeover")
    assert proc.returncode == 2 and "another run of that name" in proc.stderr
    assert not (fresh / NAME_FOLDER).exists()


@pytest.mark.parametrize("form", FORMS)
def test_old_snapshot_gets_folder_and_track_from_its_chunk_data(tmp_path, start, form):
    first, remote = start(form)
    folder = FOLDERS[form]
    _strip_record(remote, first, tmp_path)
    fresh = _machine(tmp_path / "fresh", policy_type="hill_climbing")
    argv = _restore_only(fresh, remote, *_form(form, fresh), "--game", "gym_classic")
    assert argv == _command(form, fresh, "foo/x")
    assert _folders(fresh) == {folder}
    assert (_status(remote)["experiment_path"], _status(remote)["track"]) == (folder, "Acrobot-v1")


@pytest.mark.parametrize("form", FORMS)
def test_old_snapshot_without_a_finished_chunk_needs_the_track(tmp_path, start, form):
    first, remote = start(form)
    folder = FOLDERS[form]
    _strip_record(remote, first, tmp_path, no_chunk=True)
    # The fresh machine's default track is not the run's (Acrobot-v1).
    fresh = _machine(tmp_path / "fresh", map_name="CartPole-v1")
    args = [*_form(form, fresh), "--game", "gym_classic"]

    refs = ["git", "-C", str(remote), "for-each-ref"]
    before = subprocess.run(refs, check=True, capture_output=True).stdout
    tree = {p: p.read_bytes() if p.is_file() else None for p in fresh.rglob("*")}
    proc = _long_run(fresh, remote, *args, "--max-iterations", "1", "--takeover")
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "Run again with --track" in proc.stderr
    assert {p: p.read_bytes() if p.is_file() else None for p in fresh.rglob("*")} == tree
    assert subprocess.run(refs, check=True, capture_output=True).stdout == before

    argv = _restore_only(fresh, remote, *args, "--track", "Acrobot-v1")
    assert argv == _command(form, fresh, "foo/x")
    assert _folders(fresh) == {folder}
    assert (_status(remote)["experiment_path"], _status(remote)["track"]) == (folder, "Acrobot-v1")


@pytest.mark.parametrize("form", FOLDERS)
def test_the_first_snapshot_of_a_run_records_its_folder_and_track(trained, form):
    """So a run started now needs no --track even if it dies before a chunk finishes."""
    _, remote = trained[form]
    log = ["git", "-C", str(remote), "log", "--reverse", "--format=%H", BRANCH]
    oldest = subprocess.run(log, check=True, capture_output=True, text=True).stdout.split()[0]
    show = ["git", "-C", str(remote), "show", f"{oldest}:status.json"]
    status = json.loads(subprocess.run(show, check=True, capture_output=True).stdout)
    assert status["history"] == []  # pushed before the first chunk trained
    assert status["experiment_path"] == FOLDERS[form]
    assert status["track"] == (None if form == "plain" else "Acrobot-v1")
