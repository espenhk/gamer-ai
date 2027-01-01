"""Restoring a long run on another machine (issue #707).

Each "machine" is a temporary copy of the code, run as the real
``scripts/long_run.py`` with the real trainer on ``gym_classic``, against a
local bare repository.
"""

from __future__ import annotations

import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from framework.snapshot import GitSnapshotStore

ROOT = Path(__file__).resolve().parent.parent
BRANCH = "runs/x"


def _machine(path: Path, **master: object) -> Path:
    """A fresh checkout, its gym_classic master config overridden by *master*."""
    ignore = shutil.ignore_patterns("__pycache__", "experiments", "runs", "replays", "tracks")
    for name in ("framework", "games", "distributed", "scripts"):
        shutil.copytree(ROOT / name, path / name, ignore=ignore)
    for name in ("main.py", "grid_search.py"):
        shutil.copy(ROOT / name, path / name)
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


@pytest.fixture
def remote(tmp_path):
    path = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(path)], check=True)
    return path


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


def _restore_only(machine: Path, remote: Path, *args: str) -> None:
    """A call that restores and trains nothing: its trainer is replaced by a no-op."""
    (machine / "main.py").write_text("")
    grid = machine / "grid_search.py"  # still imported to place a --grid-config run
    guard = 'if __name__ == "__main__":'
    grid.write_text(grid.read_text().replace(guard, f"{guard}\n    raise SystemExit(0)\nif False:"))
    _chunk(machine, remote, *args)


def _strip_record(remote: Path, machine: Path, tmp_path: Path) -> None:
    """Rewrite the branch as a snapshot from before the folder and track were recorded."""
    store = GitSnapshotStore(machine, str(remote), BRANCH)
    tip = store.remote_tip()
    store.fetch(tip)
    status = store.read_json(tip, "status.json")
    del status["experiment_path"], status["track"]
    old = tmp_path / "old"
    store.restore(tip, old)
    store.push(old, status, "", expected=tip)


FORMS = ["name", "grid"]
FOLDER = "experiments/gym_classic/genetic/Acrobot-v1/x"


def _form(form: str, machine: Path) -> list[str]:
    if form == "grid":
        _grid(machine)
        return ["--grid-config", "x.yaml"]
    return ["x"]


@pytest.mark.parametrize("given", [True, False], ids=["track-given", "track-omitted"])
@pytest.mark.parametrize("form", FORMS)
def test_fresh_machine_restores_to_the_recorded_folder_and_trains_it(tmp_path, remote, form, given):
    first = _machine(tmp_path / "first")
    _chunk(first, remote, *_form(form, first), "--game", "gym_classic", "--track", "Acrobot-v1")
    assert _folders(first) == {FOLDER}
    assert (_status(remote)["experiment_path"], _status(remote)["track"]) == (FOLDER, "Acrobot-v1")

    # The fresh machine's master config names another policy type.
    fresh = _machine(tmp_path / "fresh", policy_type="hill_climbing")
    args = [*_form(form, fresh), *(["--game", "gym_classic", "--track", "Acrobot-v1"] if given else [])]
    status = _long_run(first, remote, *_form(form, first), "--status").stdout
    assert _long_run(fresh, remote, *_form(form, fresh), "--status").stdout == status
    assert FOLDER in status

    _chunk(fresh, remote, *args)
    assert _folders(fresh) == {FOLDER}
    assert (_status(remote)["iterations_done"], _status(remote)["track"]) == (2, "Acrobot-v1")
    newest = sorted((fresh / FOLDER / "chunks").glob("chunk_*.json.gz"))[-1]
    data = json.loads(gzip.decompress(newest.read_bytes()))
    assert (data["track"], data["training_params"]["policy_type"]) == ("Acrobot-v1", "genetic")


@pytest.mark.parametrize("form", FORMS)
def test_both_machines_hold_the_same_files_after_a_restore(tmp_path, remote, form):
    first = _machine(tmp_path / "first")
    _chunk(first, remote, *_form(form, first), "--game", "gym_classic")
    fresh = _machine(tmp_path / "fresh", policy_type="hill_climbing")
    _restore_only(fresh, remote, *_form(form, fresh), "--game", "gym_classic")
    # The first machine's next call keeps its own folder; the branch is what both must match.
    _restore_only(first, remote, *_form(form, first), "--takeover")
    # Only the run's folder travels; a grid search's __summary beside it is rebuilt by each chunk.
    run = "gym_classic/genetic/CartPole-v1/x/"
    kept, restored = ({k: v for k, v in _files(m).items() if k.startswith(run)} for m in (first, fresh))
    assert restored and kept == restored


def test_directory_form_restores_without_game_or_track(tmp_path, remote):
    first = _machine(tmp_path / "first")
    _chunk(first, remote, "x", "--game", "gym_classic", "--track", "Acrobot-v1")
    fresh = _machine(tmp_path / "fresh")
    _chunk(fresh, remote, FOLDER)
    assert _folders(fresh) == {FOLDER}
    assert _status(remote)["iterations_done"] == 2


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["x", "--track", "CartPole-v1"], "conflicts with runs/x"),
        (["x", "--game", "car_racing"], "conflicts with runs/x"),
        (["experiments/gym_classic/genetic/CartPole-v1/x"], "holds the run in"),
        (["y"], "not one named 'y'"),
    ],
    ids=["track", "game", "directory", "name"],
)
def test_conflicting_arguments_are_refused_before_anything_is_written(tmp_path, remote, args, message):
    first = _machine(tmp_path / "first")
    _chunk(first, remote, "x", "--game", "gym_classic", "--track", "Acrobot-v1")
    tip = _status(remote)["updated_at"]
    fresh = _machine(tmp_path / "fresh")
    proc = _long_run(fresh, remote, *args, "--max-iterations", "1", "--takeover")
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert message in proc.stderr
    assert not (fresh / "experiments").exists()
    assert _status(remote)["updated_at"] == tip


NESTED = "experiments/gym_classic/genetic/CartPole-v1/foo/x"


@pytest.mark.parametrize("name", ["x", "foo", "bar/foo/x"])
def test_part_of_a_nested_name_is_refused(tmp_path, remote, name):
    first = _machine(tmp_path / "first")
    _chunk(first, remote, "foo/x", "--game", "gym_classic")
    fresh = _machine(tmp_path / "fresh")
    proc = _long_run(fresh, remote, name, "--game", "gym_classic", "--max-iterations", "1", "--takeover")
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert f"not one named {name!r}" in proc.stderr
    assert not (fresh / "experiments").exists()
    assert _status(remote)["iterations_done"] == 1


@pytest.mark.parametrize("spelling", ["foo/x", "foo/x/", "foo//x", NESTED, f"./{NESTED}", "{machine}/" + NESTED])
def test_every_spelling_of_the_name_trains_in_the_recorded_folder(tmp_path, remote, spelling):
    first = _machine(tmp_path / "first")
    _chunk(first, remote, "foo/x", "--game", "gym_classic")
    fresh = _machine(tmp_path / "fresh", policy_type="hill_climbing")
    _chunk(fresh, remote, spelling.format(machine=fresh), "--game", "gym_classic")
    assert _folders(fresh) == {NESTED}
    assert len(list((fresh / NESTED / "chunks").glob("chunk_*.json.gz"))) == 2
    assert (_status(remote)["experiment_path"], _status(remote)["iterations_done"]) == (NESTED, 2)


def test_grid_config_that_means_another_folder_is_refused(tmp_path, remote):
    first = _machine(tmp_path / "first")
    _chunk(first, remote, *_form("grid", first), "--game", "gym_classic")
    fresh = _machine(tmp_path / "fresh")
    args = _form("grid", fresh)
    (fresh / "x.yaml").write_text((fresh / "x.yaml").read_text().replace("genetic", "cmaes"))
    proc = _long_run(fresh, remote, *args, "--game", "gym_classic", "--max-iterations", "1")
    assert proc.returncode == 2 and "holds the run in" in proc.stderr
    assert not (fresh / "experiments").exists()


@pytest.mark.parametrize("form", FORMS)
def test_another_run_in_the_destination_is_not_overwritten(tmp_path, remote, form):
    first = _machine(tmp_path / "first")
    _chunk(first, remote, *_form(form, first), "--game", "gym_classic", "--track", "Acrobot-v1")
    fresh = _machine(tmp_path / "fresh")
    (fresh / FOLDER).mkdir(parents=True)
    (fresh / FOLDER / "training_params.yaml").write_text("policy_type: genetic\nmap_name: Acrobot-v1\n")
    before = _files(fresh)
    proc = _long_run(fresh, remote, *_form(form, fresh), "--game", "gym_classic", "--max-iterations", "1", "--takeover")
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "already holds a run" in proc.stderr and "Move the folder away" in proc.stderr
    assert _files(fresh) == before
    assert list((fresh / FOLDER).parent.iterdir()) == [fresh / FOLDER]

    # The folder of runs/x is not replaced by what another branch holds.
    subprocess.run(["git", "-C", str(remote), "update-ref", "refs/heads/runs/y", BRANCH], check=True)
    before = _files(first)
    args = [*_form(form, first), "--game", "gym_classic", "--branch", "runs/y"]
    proc = _long_run(first, remote, *args, "--max-iterations", "1", "--takeover")
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "belongs to runs/x" in proc.stderr
    assert _files(first) == before


def test_another_run_of_the_same_name_elsewhere_is_refused(tmp_path, remote):
    first = _machine(tmp_path / "first")
    _chunk(first, remote, "x", "--game", "gym_classic", "--track", "Acrobot-v1")
    fresh = _machine(tmp_path / "fresh")
    other = fresh / "experiments" / "gym_classic" / "cmaes" / "Acrobot-v1" / "x"
    other.mkdir(parents=True)
    (other / "training_params.yaml").write_text("policy_type: cmaes\nmap_name: Acrobot-v1\n")
    proc = _long_run(fresh, remote, "x", "--game", "gym_classic", "--max-iterations", "1", "--takeover")
    assert proc.returncode == 2 and "another run of that name" in proc.stderr
    assert not (fresh / FOLDER).exists()


@pytest.mark.parametrize("form", FORMS)
def test_old_snapshot_gets_folder_and_track_from_its_chunk_data(tmp_path, remote, form):
    first = _machine(tmp_path / "first")
    _chunk(first, remote, *_form(form, first), "--game", "gym_classic", "--track", "Acrobot-v1")
    _strip_record(remote, first, tmp_path)
    fresh = _machine(tmp_path / "fresh", policy_type="hill_climbing")
    _chunk(fresh, remote, *_form(form, fresh), "--game", "gym_classic")
    assert _folders(fresh) == {FOLDER}
    assert (_status(remote)["experiment_path"], _status(remote)["track"]) == (FOLDER, "Acrobot-v1")


def test_old_snapshot_without_a_finished_chunk_follows_its_settings(tmp_path, remote):
    first = _machine(tmp_path / "first")
    _chunk(first, remote, "x", "--game", "gym_classic")
    shutil.rmtree(first / "experiments/gym_classic/genetic/CartPole-v1/x/chunks")
    (first / "experiments/gym_classic/genetic/CartPole-v1/x/results/experiment_data.json").unlink(missing_ok=True)
    _restore_only(first, remote, "x", "--game", "gym_classic")
    _strip_record(remote, first, tmp_path)
    fresh = _machine(tmp_path / "fresh", policy_type="hill_climbing")
    _restore_only(fresh, remote, "x", "--game", "gym_classic")
    assert _folders(fresh) == {"experiments/gym_classic/genetic/CartPole-v1/x"}
