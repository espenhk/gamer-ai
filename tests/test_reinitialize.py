"""--re-initialize moves the saved policy into discarded/<timestamp>/ (issue #700).

The runs go through ``main.main()`` on Gymnasium classic control, so the code
under test is what ``python main.py <name> --re-initialize`` executes.
"""

import dataclasses
import datetime
import hashlib
import itertools
import json
import logging
import os
import shutil
import sys
import types
from pathlib import Path

import gymnasium
import numpy as np
import pytest
import yaml
from gymnasium import spaces
from test_readme_policies import _GAME_DIRS, build_game_spec, listed_policies

import grid_search
import main
from distributed.coordinator import Coordinator
from distributed.protocol import ComboSpec
from distributed.worker import run_worker
from framework import bc, cmaes, discard, training
from framework.base_env import BaseGameEnv
from framework.discard import (
    DiscardError,
    discard_saved_policy,
    discard_sb3_leftovers,
    restore_discarded,
    saved_policy_paths,
)
from framework.gym_support import GymnasiumEnv
from framework.obs_fingerprint import fingerprint_path
from framework.policies import WeightedLinearPolicy
from framework.run_config import ProbeAction, ProbeSpec, RunConfig
from games.gym_classic.adapter import GymClassicAdapter

REPO = Path(__file__).resolve().parents[1]
EXPERIMENT = Path("experiments/gym_classic/genetic/CartPole-v1")
WEIGHTS = "policy_weights.yaml"
SIDECAR = "policy_weights_obs_scales.json"
_REAL_RNG = np.random.default_rng

# policy_type -> (policy_params, files its champion consists of)
FRAMEWORK_POLICIES = {
    "genetic": ({"population_size": 4, "elite_k": 2}, [WEIGHTS]),
    "cmaes": ({"population_size": 4}, [WEIGHTS, "policy_weights_mean.yaml", "trainer_state.npz"]),
    "neural_dqn": ({"hidden_sizes": [4], "batch_size": 4, "min_replay_size": 8}, [WEIGHTS, "trainer_state.npz"]),
    "epsilon_greedy": ({}, [WEIGHTS, "policy_weights_qtable.npz"]),
}
_SMALL_SB3 = {"steps_per_sim": 60, "hidden_sizes": [8], "batch_size": 8}
SB3_POLICIES = {
    "ppo": ("CartPole-v1", {**_SMALL_SB3, "n_steps": 32}, ["policy_weights_sb3_model.zip"]),
    "sac": (
        "Pendulum-v1",
        {**_SMALL_SB3, "buffer_size": 200, "learning_starts": 20},
        ["policy_weights_sb3_model.zip", "policy_weights_sb3_replay_buffer.pkl"],
    ),
}


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path, monkeypatch):
    # Master configs and experiment directories are relative to the working directory.
    (tmp_path / "games").symlink_to(REPO / "games")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(training.time, "sleep", lambda _s: None)


def _params(policy_type, policy_params, map_name="CartPole-v1"):
    return {
        "game": "gym_classic",
        "map_name": map_name,
        "speed": 1.0,
        "use_env_episode_length": False,
        "max_episode_steps": 60,
        "in_game_episode_s": 2.0,
        "n_sims": 2,
        "mutation_scale": 0.05,
        "policy_type": policy_type,
        "policy_params": policy_params,
    }


def _experiment(policy_type, policy_params, map_name="CartPole-v1") -> Path:
    directory = EXPERIMENT / "run"
    directory.mkdir(parents=True)
    (directory / "training_params.yaml").write_text(yaml.dump(_params(policy_type, policy_params, map_name)))
    return directory


def _run(monkeypatch, *flags):
    monkeypatch.setattr(sys, "argv", ["main.py", "run", "--game", "gym_classic", "--no-interrupt", *flags])
    main.main()


def _hashes(directory: Path, names) -> dict:
    return {n: hashlib.sha256((directory / n).read_bytes()).hexdigest() for n in names}


def _sets(directory: Path) -> list[Path]:
    parent = directory / "discarded"
    return sorted(parent.iterdir()) if parent.exists() else []


def _spy_first_episode(monkeypatch, directory: Path) -> list[list[str]]:
    """Record which saved files exist when the new run starts its first episode."""
    seen: list[list[str]] = []
    real = GymnasiumEnv.reset

    def spy(self, *args, **kwargs):
        if not seen:
            paths = saved_policy_paths(str(directory / WEIGHTS))
            seen.append([os.path.basename(p) for p in paths if os.path.exists(p)])
        return real(self, *args, **kwargs)

    monkeypatch.setattr(GymnasiumEnv, "reset", spy)
    return seen


def _assert_discarded_and_clean(directory, champion, before, seen):
    [made] = _sets(directory)
    assert _hashes(made, champion) == before
    # Only the new run's own record (a linear policy's first weights aside) was there.
    assert seen == [[SIDECAR]]


@pytest.mark.parametrize("policy_type", sorted(FRAMEWORK_POLICIES))
def test_champion_is_moved_not_deleted(policy_type, monkeypatch):
    params, files = FRAMEWORK_POLICIES[policy_type]
    directory = _experiment(policy_type, params)
    _run(monkeypatch)
    champion = [*files, SIDECAR]
    before = _hashes(directory, champion)

    seen = _spy_first_episode(monkeypatch, directory)
    _run(monkeypatch, "--re-initialize")

    _assert_discarded_and_clean(directory, champion, before, seen)
    assert all((directory / n).exists() for n in champion)  # the new run saved its own


def test_restored_set_is_resumed(monkeypatch, caplog):
    params, files = FRAMEWORK_POLICIES["genetic"]
    directory = _experiment("genetic", params)
    _run(monkeypatch)
    before = _hashes(directory, [*files, SIDECAR])
    _run(monkeypatch, "--re-initialize")
    [made] = _sets(directory)

    for path in made.iterdir():  # the documented restore: move the files back
        path.replace(directory / path.name)
    assert _hashes(directory, [*files, SIDECAR]) == before
    caplog.set_level(logging.INFO)
    _run(monkeypatch)
    assert "seeded population from champion" in caplog.text


def test_failed_move_stops_the_run_and_leaves_everything(monkeypatch):
    params, files = FRAMEWORK_POLICIES["cmaes"]
    directory = _experiment("cmaes", params)
    _run(monkeypatch)
    champion = [*files, SIDECAR]
    before = _hashes(directory, champion)
    real = discard.replace

    def fail_on_state(src, dst):
        if src.endswith("trainer_state.npz"):
            raise OSError("locked")
        real(src, dst)

    monkeypatch.setattr(discard, "replace", fail_on_state)
    built = _spy_first_episode(monkeypatch, directory)
    # The message alone, as --bc and --restore-discarded exit: a non-zero status, no traceback.
    with pytest.raises(SystemExit, match="locked.*Nothing moved") as stopped:
        _run(monkeypatch, "--re-initialize")

    assert isinstance(stopped.value.code, str)
    assert built == []
    assert _hashes(directory, champion) == before
    assert not (directory / "discarded").exists()


def test_invalid_params_leave_the_champion_in_place(monkeypatch):
    params, files = FRAMEWORK_POLICIES["genetic"]
    directory = _experiment("genetic", params)
    _run(monkeypatch)
    before = _hashes(directory, files)
    (directory / "training_params.yaml").write_text(yaml.dump(_params("genetic", {"no_such_key": 1})))

    with pytest.raises(ValueError, match="no_such_key"):
        _run(monkeypatch, "--re-initialize")
    assert _hashes(directory, files) == before


GRID_POLICIES = {"genetic": {"population_size": 4, "elite_k": 2}, "cmaes": {"population_size": 4}}
CONFIGS = ("training_params.yaml", "reward_config.yaml")  # grid_search rewrites them on every run


class _Grid:
    """One grid combination on gym_classic, and a BC warm-start directory made from another one."""

    def __init__(self, monkeypatch, tmp_path, policy_type="genetic") -> None:
        monkeypatch.setattr(grid_search, "sleep", lambda _s: None)
        self.params = _params(policy_type, dict(GRID_POLICIES[policy_type]))
        if policy_type == "cmaes":  # a grid hands top-level settings to the policy
            del self.params["mutation_scale"]
        self.root = Path("experiments/gym_classic") / policy_type / "CartPole-v1"
        self.directory = self.root / "g"
        self.bc = tmp_path / "bc"
        self.bc.mkdir()
        self.run(name="source")
        for name in (WEIGHTS, SIDECAR):
            shutil.copy(self.root / "source" / name, self.bc / name)
        with open(self.bc / WEIGHTS, "a") as f:
            f.write("# from BC\n")  # recognisably not any run's own file

    def run(self, *, name="g", params=None, warm=False, **kwargs):
        grid_search._run_local(
            GymClassicAdapter(),
            [{"training_params": dict(params or self.params), "reward_params": {}}],
            [name],
            None,
            no_interrupt=True,
            bc_warmstart_dir=str(self.bc) if warm else None,
            **{"re_initialize": False, **kwargs},
        )

    def policy_files(self) -> dict:
        """Every file of the combination but its configs."""
        files = (p for p in sorted(self.directory.rglob("*")) if p.is_file() and p.name not in CONFIGS)
        return {str(p.relative_to(self.directory)): p.read_bytes() for p in files if p.parent.name != "results"}


def _spy_policy_source(monkeypatch) -> list[tuple[str, bytes, bool]]:
    """Per policy built: (file it is built from, that file's bytes, re_initialize)."""
    built = []
    real = training._make_policy

    def spy(**kwargs):
        path = Path(kwargs["weights_file"])
        built.append((str(path), path.read_bytes() if path.exists() else b"", kwargs["re_initialize"]))
        return real(**kwargs)

    monkeypatch.setattr(training, "_make_policy", spy)
    return built


@pytest.mark.parametrize("re_initialize", [False, True])
def test_grid_bc_warm_start_into_a_new_folder(re_initialize, monkeypatch, tmp_path):
    grid = _Grid(monkeypatch, tmp_path)
    built = _spy_policy_source(monkeypatch)

    grid.run(warm=True, re_initialize=re_initialize)

    [(source, loaded, flag)] = built
    assert grid.directory.name not in Path(source).parts  # built from a staged copy
    assert not Path(source).parent.exists()  # which is removed with the run
    assert loaded == (grid.bc / WEIGHTS).read_bytes() and flag is False
    assert not (grid.directory / "discarded").exists()


def test_grid_bc_warm_start_resumes_a_folder_with_progress_of_its_own(monkeypatch, tmp_path, caplog):
    grid = _Grid(monkeypatch, tmp_path)
    grid.run()  # a champion, no BC
    champion = (grid.directory / WEIGHTS).read_bytes()
    built = _spy_policy_source(monkeypatch)
    caplog.set_level(logging.INFO)

    grid.run(warm=True)

    [(source, loaded, _)] = built
    assert source == str(grid.directory / WEIGHTS) and loaded == champion
    [record] = [r for r in caplog.records if "BC warm start skipped" in r.getMessage()]
    assert record.levelno == logging.WARNING
    assert not (grid.directory / "discarded").exists()


@pytest.mark.parametrize("spelling", ["as is", "linked"])
def test_grid_bc_warm_start_from_the_runs_own_folder_is_ignored(spelling, monkeypatch, tmp_path, caplog):
    grid = _Grid(monkeypatch, tmp_path)
    grid.run()  # trained here, so warm-starting from here would mark and restart its own model (#728)
    champion = (grid.directory / WEIGHTS).read_bytes()
    grid.bc = grid.directory
    if spelling == "linked":
        grid.bc = tmp_path / "link"
        grid.bc.symlink_to(grid.directory.resolve())
    built = _spy_policy_source(monkeypatch)

    grid.run(warm=True)

    [(source, loaded, _)] = built
    assert source == str(grid.directory / WEIGHTS) and loaded == champion
    assert "is this run's own folder" in caplog.text


def test_grid_bc_warm_start_from_the_runs_own_folder_refuses_re_initialize(monkeypatch, tmp_path):
    grid = _Grid(monkeypatch, tmp_path)
    grid.run()
    before = grid.policy_files()
    grid.bc = grid.directory

    with pytest.raises(ValueError, match="no separate clone"):
        grid.run(warm=True, re_initialize=True)

    assert grid.policy_files() == before


def _experiment_tree() -> dict:
    return {str(p): p.read_bytes() for p in sorted(Path("experiments").rglob("*")) if p.is_file()}


@pytest.mark.parametrize("distribute", [False, True])
def test_grid_refuses_re_initialize_from_a_runs_own_folder_before_writing_anything(distribute, monkeypatch, tmp_path):
    # The BC directory is the folder of the last of three combinations.
    monkeypatch.setattr(grid_search, "sleep", lambda _s: None)
    params = _params("epsilon_greedy", {})
    del params["mutation_scale"]  # a grid hands top-level settings to the policy
    config = {"base_name": "g", "game": "gym_classic", "training_params": params}
    config["reward_params"] = {"step_penalty": [0.0, -0.1, -0.2]}  # swept, so part of the folder names
    Path("grid.yaml").write_text(yaml.dump(config))

    def grid(*flags):
        monkeypatch.setattr(sys, "argv", ["grid_search.py", "grid.yaml", "--no-interrupt", *flags])
        grid_search.main()

    grid()
    own = sorted(Path("experiments/gym_classic/epsilon_greedy/CartPole-v1/g").iterdir())
    own = [p for p in own if (p / WEIGHTS).exists()][-1]
    (own / "bc_summary.json").write_text('{"bc_target": "epsilon_greedy"}')
    before = _experiment_tree()
    monkeypatch.setattr(grid_search, "_run_distributed", lambda *a, **k: pytest.fail("the grid was started"))

    with pytest.raises(ValueError, match="no separate clone"):
        grid("--bc-warmstart-dir", str(own), "--re-initialize", *(["--distribute"] if distribute else []))

    assert _experiment_tree() == before


@pytest.mark.parametrize("target, marked", [("sc2_neural_dqn", False), ("sc2_neural_dqn", True), ("sc2_cmaes", False)])
def test_grid_bc_own_folder_warning_names_an_unmarked_gradient_clone(target, marked, tmp_path, caplog):
    (tmp_path / "bc_summary.json").write_text(f'{{"bc_target": "{target}"}}')
    (tmp_path / WEIGHTS).write_text("learning_rate: 0.001\n" + ("bc_clone: true\n" if marked else ""))
    spec = types.SimpleNamespace(weights_file=str(tmp_path / WEIGHTS))

    with grid_search._warm_started(spec, str(tmp_path), False) as run_spec:
        assert run_spec is spec

    assert ("no bc_clone mark" in caplog.text) == (target == "sc2_neural_dqn" and not marked)


def test_grid_bc_warm_start_with_re_initialize_moves_the_champion_and_starts_from_bc(monkeypatch, tmp_path, caplog):
    grid = _Grid(monkeypatch, tmp_path)
    grid.run()
    before = _hashes(grid.directory, [WEIGHTS, SIDECAR])
    built = _spy_policy_source(monkeypatch)
    seen = _spy_first_episode(monkeypatch, grid.directory)

    grid.run(warm=True, re_initialize=True)

    [made] = _sets(grid.directory)
    assert _hashes(made, [WEIGHTS, SIDECAR]) == before
    assert built[0][1:] == ((grid.bc / WEIGHTS).read_bytes(), False)
    assert sorted(seen[0]) == sorted([WEIGHTS, SIDECAR])  # the BC files are installed before the first episode
    [warning] = [r for r in caplog.records if r.levelno == logging.WARNING and "was moved to" in r.getMessage()]
    assert str(made) in warning.getMessage()


def test_grid_bc_warm_start_from_a_set_of_the_same_folder(monkeypatch, tmp_path):
    grid = _Grid(monkeypatch, tmp_path)
    grid.run()
    chosen = grid.directory / "discarded" / "20000101T000000.000000Z"  # the oldest: the move prunes it
    chosen.mkdir(parents=True)
    shutil.copy(grid.bc / WEIGHTS, chosen / WEIGHTS)
    for i in range(1, discard.DEFAULT_KEEP):
        (grid.directory / "discarded" / f"2000010{i + 1}T000000.000000Z").mkdir()
    grid.bc = chosen
    built = _spy_policy_source(monkeypatch)

    grid.run(warm=True, re_initialize=True)

    assert not chosen.exists()
    assert built[0][1].endswith(b"# from BC\n")


def test_grid_bc_warm_start_without_weights_moves_nothing(monkeypatch, tmp_path):
    grid = _Grid(monkeypatch, tmp_path)
    grid.run()
    before = grid.policy_files()
    (grid.bc / WEIGHTS).unlink()

    with pytest.raises(FileNotFoundError, match="No BC weight files"):
        grid.run(warm=True, re_initialize=True)

    assert grid.policy_files() == before


def _grid_refusals(monkeypatch, grid):
    """name -> (expected error, the refused run's params, what else makes it refuse)."""
    bad_env = _refusals(monkeypatch, grid.directory)["env construction"][1]
    confirm = {**grid.params, "champion_confirm_episodes": -1}
    return {
        "unknown policy_params key": (ValueError, {**grid.params, "policy_params": {"no_such_key": 1}}, None),
        "game compatibility": (
            ValueError,
            {**grid.params, "policy_type": "sc2_genetic", "policy_params": {}, "mutation_scale": 0.05},
            None,
        ),
        "env construction": (ImportError, grid.params, bad_env),
        "champion_confirm_episodes": (ValueError, confirm, None),
        "memory": (
            ValueError,
            grid.params,
            lambda: monkeypatch.setattr(cmaes, "_memory_limit_bytes", lambda: 1),
        ),
    }


@pytest.mark.parametrize("trained, re_initialize", [(True, True), (True, False), (False, False), (False, True)])
@pytest.mark.parametrize(
    "case",
    ["unknown policy_params key", "game compatibility", "env construction", "champion_confirm_episodes", "memory"],
)
def test_a_refused_grid_warm_start_leaves_the_folder_as_it_was(case, trained, re_initialize, monkeypatch, tmp_path):
    grid = _Grid(monkeypatch, tmp_path, "cmaes")
    error, params, arrange = _grid_refusals(monkeypatch, grid)[case]
    if trained:
        grid.run()
    if params["policy_type"] != "cmaes":  # its folder is another policy type's: give it the champion
        other = grid.root.parents[1] / params["policy_type"] / "CartPole-v1" / "g"
        if trained:
            shutil.copytree(grid.directory, other)
        grid.directory = other
    before = grid.policy_files() if grid.directory.exists() else {}
    if arrange:
        arrange()

    with pytest.raises(error):
        grid.run(params=params, warm=True, re_initialize=re_initialize)

    assert grid.policy_files() == before
    assert not (grid.directory / "discarded").exists()


def test_budgeted_grid_chunks_with_a_warm_start_reach_the_target(monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO)
    grid = _Grid(monkeypatch, tmp_path)
    grid.params["n_sims"] = 6
    record = (grid.directory / "run_progress.json").resolve()
    monkeypatch.setenv("GAMER_AI_PROGRESS_FILE", str(record))
    built = _spy_policy_source(monkeypatch)

    for stop_at in (2, 4, 6):
        monkeypatch.setenv("GAMER_AI_STOP_AT", str(stop_at))
        grid.run(warm=True)
        assert json.loads(record.read_text())["iterations_done"] == stop_at

    assert json.loads(record.read_text())["complete"] is True
    staged, *resumed = [source for source, _, _ in built]
    assert grid.directory.name not in Path(staged).parts
    assert resumed == [str(grid.directory / WEIGHTS)] * 2
    skipped = [r.levelno for r in caplog.records if "BC warm start skipped" in r.getMessage()]
    assert skipped == [logging.INFO] * 2  # expected of a continuation
    assert not (grid.directory / "discarded").exists()


@pytest.mark.parametrize("budgeted", [False, True])
def test_a_relaunch_after_a_crash_resumes_the_warm_started_run(budgeted, monkeypatch, tmp_path):
    grid = _Grid(monkeypatch, tmp_path)
    grid.params["n_sims"] = 3
    if budgeted:
        monkeypatch.setenv("GAMER_AI_PROGRESS_FILE", str((grid.directory / "run_progress.json").resolve()))
    real = GymnasiumEnv.reset
    episodes = itertools.count()

    def crash_in_the_second_generation(self, *args, **kwargs):
        if next(episodes) == 5:
            raise OSError("crashed")
        return real(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(GymnasiumEnv, "reset", crash_in_the_second_generation)
        with pytest.raises(OSError, match="crashed"):
            grid.run(warm=True)
    trained = (grid.directory / WEIGHTS).read_bytes()
    assert trained != (grid.bc / WEIGHTS).read_bytes()
    built = _spy_policy_source(monkeypatch)

    grid.run(warm=True)

    assert built[0][:2] == (str(grid.directory / WEIGHTS), trained)
    assert not (grid.directory / "discarded").exists()


@pytest.mark.parametrize("linked", [WEIGHTS, "resume", "dangling"])
def test_grid_bc_warm_start_refuses_to_move_a_linked_policy(linked, monkeypatch, tmp_path):
    grid = _Grid(monkeypatch, tmp_path)
    grid.run()
    if linked == "resume":
        (grid.directory / "resume").mkdir()
        (grid.directory / "resume" / WEIGHTS).write_text("resume: state\n")
    if linked == "dangling":
        (grid.directory / "trainer_state.npz").symlink_to(Path("elsewhere/gone").resolve())
    else:
        _link(grid.directory, linked)
    before = _tree(grid.directory)

    with pytest.raises(DiscardError, match="nothing was moved.*is a symbolic link"):
        grid.run(warm=True, re_initialize=True)
    after = _tree(grid.directory)
    assert {k: v for k, v in after.items() if not k.endswith(CONFIGS)} == {
        k: v for k, v in before.items() if not k.endswith(CONFIGS)
    }
    assert not (grid.directory / "discarded").exists()


def test_distributed_warm_start_is_left_to_the_workers(monkeypatch, tmp_path, caplog):
    grid = _Grid(monkeypatch, tmp_path)
    grid.run()
    before = grid.policy_files()
    launched = {}
    combos = []

    class _NoCoordinator:
        port = 1

        def __init__(self, specs, **_k):
            combos.extend(specs)

        start = stop = lambda self: None
        wait_for_all = failed_runs = lambda self: {}

    monkeypatch.setattr(grid_search, "Coordinator", _NoCoordinator)
    monkeypatch.setattr(grid_search, "_launch_local_workers", lambda **k: launched.update(k) or [])
    caplog.set_level(logging.INFO)
    grid_search._run_distributed(
        GymClassicAdapter(),
        [{"training_params": grid.params, "reward_params": {}}],
        ["g"],
        None,
        token="t",
        port=0,
        heartbeat_timeout=1.0,
        bind_host="127.0.0.1",
        allow_non_lan=False,
        game_name="gym_classic",
        monitor_username="u",
        monitor_password="p",
        re_initialize=True,
        bc_warmstart_dir=str(grid.bc),
    )

    assert grid.policy_files() == before
    assert (launched["bc_warmstart_dir"], launched["re_initialize"]) == (str(grid.bc), True)
    [combo] = combos
    assert sorted(combo.bc_files) == sorted([WEIGHTS, SIDECAR])
    assert f"--bc-warmstart-dir <copy of {grid.bc}>" in caplog.text  # in the command to start a worker


def test_the_score_record_moves_with_the_model(tmp_path):
    record = "policy_weights_sb3_best.json"
    _write(tmp_path, {WEIGHTS: "w", "policy_weights_sb3_model.zip": "m", record: "r"})

    made = Path(discard_saved_policy(str(tmp_path / WEIGHTS)))

    assert (made / record).read_text() == "r" and not (tmp_path / record).exists()


def test_leftover_sets_are_pruned_among_themselves_only(tmp_path):
    weights = str(tmp_path / WEIGHTS)

    def _leftovers(text):
        _write(tmp_path, {"policy_weights_sb3_replay_buffer.pkl": text})
        return Path(discard_sb3_leftovers(weights))

    def _policy(text):
        _write(tmp_path, {WEIGHTS: text})
        return Path(discard_saved_policy(weights))

    policies = [_policy(str(i)) for i in range(5)]
    for i in range(4):
        newest = _leftovers(str(i))

    # Only the newest leftovers set stays, and no policy set was counted or removed.
    assert sorted((tmp_path / "discarded").iterdir()) == sorted([*policies, newest])
    assert (newest / "policy_weights_sb3_replay_buffer.pkl").read_text() == "3"

    later = [_policy(str(i)) for i in range(5, 11)]

    # Policy sets keep their own limit of 5 and never remove the leftovers set.
    assert sorted((tmp_path / "discarded").iterdir()) == sorted([*later[-5:], newest])


def test_a_renamed_leftover_set_is_kept(tmp_path):
    weights = str(tmp_path / WEIGHTS)
    _write(tmp_path, {"policy_weights_sb3_replay_buffer.pkl": "a"})
    Path(discard_sb3_leftovers(weights)).rename(tmp_path / "discarded" / "my-buffer")
    _write(tmp_path, {"policy_weights_sb3_replay_buffer.pkl": "b"})

    newest = Path(discard_sb3_leftovers(weights))

    assert sorted((tmp_path / "discarded").iterdir()) == sorted([newest, tmp_path / "discarded" / "my-buffer"])


@pytest.mark.parametrize("linked", [WEIGHTS, "policy_weights_sb3_replay_buffer.pkl"])
def test_discard_itself_refuses_a_link(linked, tmp_path):
    (tmp_path / linked).symlink_to(tmp_path / "gone")

    with pytest.raises(DiscardError, match="symbolic link"):
        discard_saved_policy(str(tmp_path / WEIGHTS))

    assert (tmp_path / linked).is_symlink() and not (tmp_path / "discarded").exists()


def test_progress_record_and_resume_dir_move_with_the_policy(tmp_path):
    names = [WEIGHTS, "run_progress.json", "es_theta.npy", "resume/policy_weights.yaml", "resume/trainer_state.npz"]
    (tmp_path / "resume").mkdir()
    for name in names:
        (tmp_path / name).write_text(name)

    made = Path(discard_saved_policy(str(tmp_path / WEIGHTS)))

    assert [(made / n).read_text() for n in names] == names
    assert not any((tmp_path / n).exists() for n in names)


def test_list_covers_the_observation_record(tmp_path):
    weights = str(tmp_path / WEIGHTS)
    assert fingerprint_path(weights) in saved_policy_paths(weights)


def test_record_alone_makes_no_set(tmp_path):
    (tmp_path / SIDECAR).write_text("{}")
    assert discard_saved_policy(str(tmp_path / WEIGHTS)) is None
    assert not (tmp_path / "discarded").exists()


def test_only_the_newest_sets_are_kept(tmp_path):
    parent = tmp_path / "discarded"
    (parent / "my-keeper").mkdir(parents=True)  # renamed by the user
    (parent / "policy_weights.yaml").write_text("flat file from an older version")
    weights = tmp_path / WEIGHTS
    made = []
    for i in range(5):
        weights.write_text(str(i))
        made.append(Path(discard_saved_policy(str(weights), keep=3)))

    assert [p.name for p in made[-3:]] == sorted(
        p.name for p in parent.iterdir() if p.is_dir() and p.name != "my-keeper"
    )
    assert (parent / "my-keeper").exists() and (parent / "policy_weights.yaml").exists()


def test_the_set_just_written_survives_a_clock_running_behind(tmp_path):
    later = [tmp_path / "discarded" / f"2999010{i}T000000.000000Z" for i in range(1, 4)]
    for directory in later:
        directory.mkdir(parents=True)
    (tmp_path / WEIGHTS).write_text("champion")

    made = Path(discard_saved_policy(str(tmp_path / WEIGHTS), keep=2))

    assert (made / WEIGHTS).read_text() == "champion"
    assert sorted((tmp_path / "discarded").iterdir()) == [made, later[-1]]


def test_linear_policy_built_to_start_over_leaves_the_old_file(tmp_path):
    weights = tmp_path / WEIGHTS
    weights.write_text("old champion")
    adapter = GymClassicAdapter()
    spec = adapter.build_game_spec("x", str(tmp_path), str(weights), "unused", _params("genetic", {}), None)

    policy = WeightedLinearPolicy._construct_or_resume(
        obs_spec=spec.obs_spec,
        head_names=spec.head_names,
        discrete_actions=None,
        weights_file=str(weights),
        policy_params={},
        re_initialize=True,
    )

    assert weights.read_text() == "old champion"
    assert policy._weights_file == str(weights)
    assert not _sets(tmp_path)


def _champion(policy_type="genetic"):
    params, files = FRAMEWORK_POLICIES[policy_type]
    directory = _experiment(policy_type, params)
    return directory, [*files, SIDECAR]


def _refusals(monkeypatch, directory):
    """name -> (expected error, what makes the next run refuse)."""

    def bad_env():
        def boom(*_a, **_k):
            raise ImportError("no such dependency")

        monkeypatch.setattr(gymnasium, "make", boom)

    def rewrite(**changes):
        path = directory / "training_params.yaml"
        path.write_text(yaml.dump({**yaml.safe_load(path.read_text()), **changes}))

    return {
        "env construction": (ImportError, bad_env),
        "champion_confirm_episodes": (ValueError, lambda: rewrite(champion_confirm_episodes=-1)),
        "cmaes memory": (ValueError, lambda: monkeypatch.setattr(cmaes, "_memory_limit_bytes", lambda: 1)),
        "game compatibility": (
            ValueError,
            # Marked: sc2_genetic takes the file's top-level mutation_scale, which would be refused first.
            lambda: rewrite(policy_type="sc2_genetic", policy_params={}, settings_format=2),
        ),
    }


@pytest.mark.parametrize(
    "case", ["env construction", "champion_confirm_episodes", "cmaes memory", "game compatibility"]
)
def test_a_refused_run_moves_nothing(case, monkeypatch):
    directory, champion = _champion("cmaes")
    _run(monkeypatch)
    before = _hashes(directory, champion)
    error, arrange = _refusals(monkeypatch, directory)[case]
    arrange()

    with pytest.raises(error):
        _run(monkeypatch, "--re-initialize")

    assert _hashes(directory, champion) == before
    assert not (directory / "discarded").exists()


def test_sb3_model_that_cannot_be_built_moves_nothing(monkeypatch):
    pytest.importorskip("stable_baselines3")
    map_name, params, files = SB3_POLICIES["ppo"]
    directory = _experiment("ppo", params, map_name)
    _run(monkeypatch)
    (directory / "policy_weights_sb3_checkpoint.zip").unlink()
    before = _hashes(directory, [WEIGHTS, SIDECAR, *files])
    path = directory / "training_params.yaml"
    path.write_text(yaml.dump(_params("ppo", {**params, "n_steps": 1}, map_name)))

    with pytest.raises(AssertionError):  # SB3 refuses n_steps=1 when it builds the model
        _run(monkeypatch, "--re-initialize")

    assert _hashes(directory, [WEIGHTS, SIDECAR, *files]) == before
    assert not (directory / "discarded").exists()


def test_linear_hill_climbing_starts_over_and_keeps_the_champion(monkeypatch):
    directory = _experiment("hill_climbing", {}, "Pendulum-v1")
    _run(monkeypatch)
    before = _hashes(directory, [WEIGHTS, SIDECAR])

    _run(monkeypatch, "--re-initialize")

    [made] = _sets(directory)
    assert _hashes(made, [WEIGHTS, SIDECAR]) == before
    assert _hashes(directory, [WEIGHTS]) != {WEIGHTS: before[WEIGHTS]}


@pytest.mark.parametrize("probes_fail", [False, True])
def test_cold_start_moves_the_champion_only_after_the_probes(probes_fail, monkeypatch, tmp_path):
    weights = tmp_path / WEIGHTS
    weights.write_text("old champion")
    spec = GymClassicAdapter().build_game_spec(
        "x", str(tmp_path), str(weights), "unused", _params("hill_climbing", {}, "Pendulum-v1"), None
    )
    spec = dataclasses.replace(spec, make_env_fn=lambda: _StubEnv(spec.obs_spec.dim, 3), save_results_fn=None)
    probe = ProbeSpec([ProbeAction(np.zeros(3, np.float32), "idle")], 1.0, 1, 1)
    real = training._run_probes

    def probes(*args, **kwargs):
        assert weights.read_text() == "old champion"
        if probes_fail:
            raise RuntimeError("game crashed")
        return real(*args, **kwargs)

    monkeypatch.setattr(training, "_run_probes", probes)
    config = RunConfig.from_training_params({**_params("hill_climbing", {}), "n_sims": 1})
    try:
        training.train_rl(spec, config, probe=probe, no_interrupt=True, re_initialize=True)
    except RuntimeError:
        assert probes_fail

    if probes_fail:
        assert weights.read_text() == "old champion"
        assert not _sets(tmp_path)
    else:
        [made] = _sets(tmp_path)
        assert (made / WEIGHTS).read_text() == "old champion"


class _StubEnv(BaseGameEnv):
    def __init__(self, obs_dim: int, action_dim: int) -> None:
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (action_dim,), np.float32)
        self._steps = 0

    def _build_obs(self, step=None):
        return np.ones(self.observation_space.shape, np.float32)

    def reset(self, **_):
        self._steps = 0
        return np.ones(self.observation_space.shape, np.float32), {}

    def step(self, action):
        self._steps += 1
        return np.ones(self.observation_space.shape, np.float32), 1.0, False, self._steps >= 4, {}

    def get_episode_time_limit(self):
        return None

    def set_episode_time_limit(self, seconds):
        pass


# ---------------------------------------------------------------------------
# An SB3 folder whose recorded encoding is refused (games with io_encoding)
# ---------------------------------------------------------------------------


def _sb3_run(directory, game, **kwargs):
    spec, params = build_game_spec(game, directory, "ppo")
    params.update(n_sims=1, policy_params={"total_timesteps": 8, "n_steps": 8, "batch_size": 8, "seed": 0})
    (directory / "reward_config.yaml").write_text((REPO / f"games/{game}/config/reward_config.yaml").read_text())
    env = _StubEnv(spec.obs_spec.dim, len(spec.head_names))
    spec = dataclasses.replace(spec, make_env_fn=lambda: env, save_results_fn=None)
    assert spec.io_encoding is not None
    training.train_rl(spec, RunConfig.from_training_params(params), no_interrupt=True, **kwargs)


def _sb3_folder(tmp_path, game):
    pytest.importorskip("stable_baselines3")
    directory = tmp_path / game
    directory.mkdir()
    _sb3_run(directory, game)
    return directory


@pytest.mark.parametrize("game", ["atari", "minerl"])
def test_refused_sb3_folder_starts_over_checkpoint_included(game, tmp_path):
    directory = _sb3_folder(tmp_path, game)
    record = directory / SIDECAR
    data = json.loads(record.read_text())
    tag = data.pop("io_encoding")  # what a run from before the tag existed looks like
    record.write_text(json.dumps(data))
    files = [WEIGHTS, SIDECAR, "policy_weights_sb3_checkpoint.zip", "policy_weights_sb3_model.zip"]
    before = _hashes(directory, files)
    with pytest.raises(ValueError, match="would not behave as trained"):
        _sb3_run(directory, game)
    assert _hashes(directory, files) == before

    _sb3_run(directory, game, re_initialize=True)

    [made] = _sets(directory)
    assert _hashes(made, files) == before
    assert json.loads(record.read_text())["io_encoding"] == tag
    _sb3_run(directory, game)  # the new run resumes normally


@pytest.mark.parametrize("game", ["atari", "minerl"])
def test_current_sb3_folder_still_resumes_its_checkpoint(game, tmp_path, caplog):
    directory = _sb3_folder(tmp_path, game)
    caplog.set_level(logging.INFO)

    _sb3_run(directory, game, re_initialize=True)

    assert "will resume from saved model" in caplog.text
    assert not (directory / "discarded").exists()


# ---------------------------------------------------------------------------
# --bc, with and without --re-initialize
# ---------------------------------------------------------------------------


class _StubBC:
    name = "gym_classic"
    supported_targets = ("stub",)
    default_target = "stub"

    def __init__(self, fail_at=None):
        self.fail_at = fail_at

    def _maybe_fail(self, step, error=ValueError):
        if self.fail_at == step:
            raise error(f"{step} failed")

    def validate_replay_dir(self, replay_dir, *, race=None):
        self._maybe_fail("validate")
        self._maybe_fail("import", ImportError)

    def build_dataset(self, *_a, **_k):
        return {}

    def fit_bc(self, *_a, **_k):
        self._maybe_fail("fit")

        class Fitted:
            def save(self, path):
                Path(path).write_text("bc: champion\n")

        return Fitted(), 0.0


def _run_bc(monkeypatch, fail_at=None, *flags, target="stub"):
    monkeypatch.setattr(GymClassicAdapter, "bc", _StubBC(fail_at), raising=False)
    monkeypatch.setattr(
        main,
        "_build_bc_obs_spec",
        lambda *_a: GymClassicAdapter().build_game_spec("x", ".", "w", "r", _params("genetic", {}), None).obs_spec,
    )
    monkeypatch.setattr(bc, "load_dataset", lambda _p: {})
    _run(monkeypatch, "--bc", "--bc-target", target, *flags)


@pytest.mark.parametrize("flags", [(), ("--re-initialize",)])
def test_bc_keeps_the_old_champion(flags, monkeypatch, caplog):
    directory, champion = _champion()
    _run(monkeypatch)
    champion.append("trainer_state.npz")  # of another policy type's run: BC writes none
    (directory / "trainer_state.npz").write_bytes(b"state")
    before = _hashes(directory, champion)

    _run_bc(monkeypatch, None, *flags)

    [made] = _sets(directory)
    assert _hashes(made, champion) == before
    assert (directory / WEIGHTS).read_text() == "bc: champion\n"
    assert not (directory / "trainer_state.npz").exists()
    [warning] = [r for r in caplog.records if r.levelno == logging.WARNING and "was moved to" in r.getMessage()]
    assert str(made) in warning.getMessage()


@pytest.mark.parametrize("flags", [(), ("--re-initialize",)])
@pytest.mark.parametrize("fail_at", ["validate", "import", "fit", "target"])
def test_failed_bc_moves_nothing(fail_at, flags, monkeypatch):
    directory, champion = _champion()
    _run(monkeypatch)
    before = _hashes(directory, champion)

    with pytest.raises(SystemExit):
        _run_bc(monkeypatch, fail_at, *flags, target="nope" if fail_at == "target" else "stub")

    assert _hashes(directory, champion) == before
    assert not (directory / "discarded").exists()


# ---------------------------------------------------------------------------
# --restore-discarded
# ---------------------------------------------------------------------------


def _policy(directory) -> dict:
    return {
        os.path.relpath(p, directory): Path(p).read_text()
        for p in saved_policy_paths(str(directory / WEIGHTS))
        if os.path.exists(p)
    }


def _write(directory, files: dict):
    for name, text in files.items():
        (directory / name).parent.mkdir(parents=True, exist_ok=True)
        (directory / name).write_text(text)


A = {WEIGHTS: "A", "trainer_state.npz": "A state", "resume/policy_weights.yaml": "A resume"}
B = {WEIGHTS: "B", "resume/policy_weights.yaml": "B resume"}
C = {WEIGHTS: "C", "es_theta.npy": "C theta"}


def _sets_a_b_current_c(tmp_path):
    weights = str(tmp_path / WEIGHTS)
    _write(tmp_path, A)
    a = Path(discard_saved_policy(weights))
    _write(tmp_path, B)
    b = Path(discard_saved_policy(weights))
    _write(tmp_path, C)
    return weights, a, b


def test_restore_twice_loses_nothing_and_mixes_nothing(tmp_path):
    weights, a, b = _sets_a_b_current_c(tmp_path)

    c_set = Path(restore_discarded(weights, a.name))
    assert _policy(tmp_path) == A
    assert _policy_in(c_set) == C and not a.exists()

    a_set = Path(restore_discarded(weights, b.name))
    assert _policy(tmp_path) == B  # no trainer_state.npz of A left behind
    assert _policy_in(a_set) == A and _policy_in(c_set) == C


def _policy_in(set_dir) -> dict:
    return {p.relative_to(set_dir).as_posix(): p.read_text() for p in set_dir.rglob("*") if p.is_file()}


def test_restore_that_fails_halfway_changes_nothing(tmp_path, monkeypatch):
    weights, a, b = _sets_a_b_current_c(tmp_path)
    real = discard.replace

    def fail_on_resume_from_a(src, dst):
        if src == str(a / "resume" / WEIGHTS):
            raise OSError("locked")
        real(src, dst)

    monkeypatch.setattr(discard, "replace", fail_on_resume_from_a)
    with pytest.raises(DiscardError, match="locked.*Nothing moved"):
        restore_discarded(weights, a.name)

    assert _policy(tmp_path) == C
    assert _policy_in(a) == A and _policy_in(b) == B
    assert _sets(tmp_path) == [a, b]


@pytest.mark.parametrize("name", ["nope", "", "..", "../x"])
def test_restore_of_an_unknown_set_changes_nothing(name, tmp_path):
    weights, a, b = _sets_a_b_current_c(tmp_path)
    with pytest.raises(DiscardError, match=a.name):
        restore_discarded(weights, name)
    assert _policy(tmp_path) == C and _sets(tmp_path) == [a, b]


def test_restore_command(monkeypatch, caplog):
    directory, champion = _champion()
    _run(monkeypatch)
    before = _hashes(directory, champion)
    _run(monkeypatch, "--re-initialize")
    newer = _hashes(directory, champion)
    [made] = _sets(directory)

    _run(monkeypatch, "--restore-discarded", made.name)

    assert _hashes(directory, champion) == before
    [other] = _sets(directory)
    assert _hashes(other, champion) == newer
    caplog.set_level(logging.INFO)
    _run(monkeypatch)
    assert "seeded population from champion" in caplog.text
    with pytest.raises(SystemExit, match="No saved policy"):
        _run(monkeypatch, "--restore-discarded", "nope")
    with pytest.raises(SystemExit, match="only restores"):
        _run(monkeypatch, "--restore-discarded", other.name, "--re-initialize")


# ---------------------------------------------------------------------------
# Bounds of discarded/
# ---------------------------------------------------------------------------


def test_five_sets_are_kept_by_default(tmp_path):
    weights = tmp_path / WEIGHTS
    made = []
    for i in range(7):
        weights.write_text(str(i))
        made.append(Path(discard_saved_policy(str(weights))))
    assert _sets(tmp_path) == made[-5:]


def test_two_sets_of_the_same_instant_do_not_share_a_directory(tmp_path, monkeypatch):
    class Frozen(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2030, 1, 1, tzinfo=tz)

    monkeypatch.setattr(discard.datetime, "datetime", Frozen)
    weights = tmp_path / WEIGHTS
    made = []
    for text in ("first", "second"):
        weights.write_text(text)
        made.append(Path(discard_saved_policy(str(weights))))
    assert [(m / WEIGHTS).read_text() for m in made] == ["first", "second"]


def test_a_symlink_named_like_a_set_does_not_count(tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "discarded").mkdir()
    (tmp_path / "discarded" / "29990101T000000.000000Z").symlink_to(elsewhere)
    weights = tmp_path / WEIGHTS
    made = []
    for i in range(2):
        weights.write_text(str(i))
        made.append(Path(discard_saved_policy(str(weights), keep=2)))
    assert all((m / WEIGHTS).exists() for m in made)
    assert elsewhere.exists()


@pytest.mark.parametrize("policy_type", sorted(SB3_POLICIES))
def test_sb3_model_without_checkpoint_is_moved(policy_type, monkeypatch):
    pytest.importorskip("stable_baselines3")
    map_name, params, files = SB3_POLICIES[policy_type]
    directory = _experiment(policy_type, params, map_name)
    _run(monkeypatch)
    # A run interrupted before its first checkpoint has only the best-reward model.
    (directory / "policy_weights_sb3_checkpoint.zip").unlink()
    champion = [WEIGHTS, SIDECAR, *files]
    before = _hashes(directory, champion)

    seen = _spy_first_episode(monkeypatch, directory)
    _run(monkeypatch, "--re-initialize")

    _assert_discarded_and_clean(directory, champion, before, seen)


def test_sb3_checkpoint_is_resumed_and_nothing_is_moved(monkeypatch, caplog):
    pytest.importorskip("stable_baselines3")
    map_name, params, files = SB3_POLICIES["sac"]
    directory = _experiment("sac", params, map_name)
    _run(monkeypatch)
    kept = [SIDECAR, *files]
    before = _hashes(directory, kept)
    caplog.set_level(logging.INFO)

    _run(monkeypatch, "--re-initialize")

    assert "resuming from it instead" in caplog.text
    assert (directory / "policy_weights_sb3_checkpoint.zip").exists()
    assert _hashes(directory, [SIDECAR]) == {SIDECAR: before[SIDECAR]}
    assert not (directory / "discarded").exists()


def test_checkpoint_left_by_another_policy_type_is_moved(monkeypatch):
    params, _ = FRAMEWORK_POLICIES["genetic"]
    directory = _experiment("genetic", params)
    (directory / "policy_weights_sb3_checkpoint.zip").write_bytes(b"from an earlier ppo run")

    _run(monkeypatch, "--re-initialize")

    [made] = _sets(directory)
    assert (made / "policy_weights_sb3_checkpoint.zip").read_bytes() == b"from an earlier ppo run"
    assert (directory / SIDECAR).exists()


# ---------------------------------------------------------------------------
# A run that starts over must not read the old policy
# ---------------------------------------------------------------------------


def test_five_re_initializes_keep_five_sets_and_the_sixth_removes_the_oldest(monkeypatch):
    directory, _ = _champion()
    _run(monkeypatch)
    for _ in range(5):
        _run(monkeypatch, "--re-initialize")
    first_five = _sets(directory)
    assert len(first_five) == 5

    _run(monkeypatch, "--re-initialize")

    assert _sets(directory)[:4] == first_five[1:]
    assert len(_sets(directory)) == 5


def test_a_run_started_over_under_a_run_budget_counts_from_zero(monkeypatch):
    directory, _ = _champion()
    record = directory / "run_progress.json"
    monkeypatch.setenv("GAMER_AI_PROGRESS_FILE", str(record.resolve()))
    params = _params("genetic", FRAMEWORK_POLICIES["genetic"][0])
    (directory / "training_params.yaml").write_text(yaml.dump({**params, "n_sims": 3}))
    _run(monkeypatch)
    assert json.loads(record.read_text())["iterations_done"] == 3
    (directory / "training_params.yaml").write_text(yaml.dump(params))  # n_sims: 2

    _run(monkeypatch, "--re-initialize")

    progress = json.loads(record.read_text())
    assert (progress["iterations_done"], progress["episodes"]) == (2, 2)


def test_restore_by_directory_of_a_grid_combination(monkeypatch, caplog):
    """A grid folder of a policy type that is not in the master config."""
    monkeypatch.setattr(grid_search, "sleep", lambda _s: None)
    params = {**_params("cmaes", {}), "population_size": 4}
    del params["mutation_scale"]
    combo = [{"training_params": params, "reward_params": {}}]
    for re_initialize in (False, True):
        grid_search._run_local(
            GymClassicAdapter(), combo, ["gs__n2"], None, no_interrupt=True, re_initialize=re_initialize
        )
    directory = Path("experiments/gym_classic/cmaes/CartPole-v1/gs/n2")
    [made] = _sets(directory)
    before = _hashes(made, [WEIGHTS, "trainer_state.npz"])

    def restore(*args):
        monkeypatch.setattr(sys, "argv", ["main.py", *args, "--game", "gym_classic", "--restore-discarded"])
        main.main()

    with pytest.raises(SystemExit, match=f"Sets in .*{made.name}"):
        restore("gs/n2")  # found under cmaes, not the master config's policy_type (issue #697)
    with pytest.raises(SystemExit, match=f"Sets in .*{made.name}"):
        restore(str(directory))
    _run_args = ["main.py", str(directory), "--game", "gym_classic", "--restore-discarded", made.name]
    monkeypatch.setattr(sys, "argv", _run_args)
    main.main()

    assert _hashes(directory, [WEIGHTS, "trainer_state.npz"]) == before


def test_restore_deletes_no_set(tmp_path):
    weights, a, b = _sets_a_b_current_c(tmp_path)
    for i in range(1, 4):
        _write(tmp_path / "discarded" / f"2000010{i}T000000.000000Z", {WEIGHTS: str(i)})
    keeper = tmp_path / "discarded" / "champ"
    _write(keeper, {WEIGHTS: "champ"})
    before = _sets(tmp_path)

    new = Path(restore_discarded(str(tmp_path / WEIGHTS), "champ"))

    assert _sets(tmp_path) == sorted([*(s for s in before if s != keeper), new])


@pytest.mark.parametrize("linked", ["set", "file", "resume directory"])
def test_restore_takes_nothing_from_outside_the_set(linked, tmp_path):
    weights, a, b = _sets_a_b_current_c(tmp_path)
    outside = tmp_path / "other_experiment"
    theirs = {WEIGHTS: "theirs", "resume/policy_weights.yaml": "their resume"}
    _write(outside, theirs)
    chosen = tmp_path / "discarded" / "link"
    if linked == "set":
        chosen.symlink_to(outside)
    elif linked == "file":
        chosen.mkdir()
        (chosen / WEIGHTS).symlink_to(outside / WEIGHTS)
    else:
        chosen.mkdir()
        (chosen / "resume").symlink_to(outside / "resume")

    with pytest.raises(DiscardError) as refusal:
        restore_discarded(weights, "link")

    assert _policy(tmp_path) == C
    assert _policy_in(outside) == theirs
    if linked == "set":
        assert "link" not in str(refusal.value).split("Sets in")[1].split(": ", 1)[1]


# ---------------------------------------------------------------------------
# ... for every policy type: it acts exactly like a run in an empty folder
# ---------------------------------------------------------------------------

# Every type some game's README lists (test_readme_policies keeps those tables true).
# alphazero_mcts and cnn are registered but no game can run them.
_ALL_POLICIES = sorted({p for g in _GAME_DIRS for p in listed_policies(g)})
_SB3_TYPES = {"ppo", "a2c", "sac", "td3", "qr_dqn", "recurrent_ppo"}
_GREEDY = {"epsilon": 0.0, "epsilon_min": 0.0}
_TINY = {
    "genetic": {"population_size": 3, "elite_k": 1},
    "cmaes": {"population_size": 4},
    "sc2_genetic": {"population_size": 3, "elite_k": 1},
    "sc2_cmaes": {"population_size": 4, "covariance": "diagonal"},
    "sc2_lstm": {"population_size": 4, "hidden_size": 4},
    "lstm": {"population_size": 4, "hidden_size": 4},
    "cnn": {"population_size": 4},
    "sc2_cnn": {"population_size": 4},
    "cnn_discrete": {"population_size": 4},
    # No exploration, so that what a resumed run does comes from what it loaded.
    "epsilon_greedy": _GREEDY,
    "neural_dqn": {"epsilon_start": 0.0, "epsilon_end": 0.0, "hidden_sizes": [4]},
    "sc2_neural_dqn": {"epsilon_start": 0.0, "epsilon_end": 0.0, "hidden_sizes": [4]},
}
_SB3_TINY = {"seed": 0, "hidden_sizes": [8]}
_SB3_EXTRA = {
    "ppo": {"n_steps": 8, "batch_size": 8},
    "recurrent_ppo": {"n_steps": 8, "batch_size": 8},
    "a2c": {"n_steps": 8},
    "sac": {"buffer_size": 100, "batch_size": 8, "learning_starts": 4},
    "td3": {"buffer_size": 100, "batch_size": 8, "learning_starts": 4},
    "qr_dqn": {"buffer_size": 100, "batch_size": 8, "learning_starts": 4, "exploration_final_eps": 0.0},
}


def _game_for(policy_type: str) -> str:
    preferred = ["car_racing", *[d for d in _GAME_DIRS if d != "car_racing"]]
    return next(g for g in preferred if policy_type in listed_policies(g))


class _RecordingEnv(_StubEnv):
    """Same observations in every run; keeps the actions, so two runs can be compared."""

    def __init__(self, spec, params) -> None:
        super().__init__(spec.obs_spec.dim, len(spec.head_names))
        self.channels = params["policy_params"].get("_n_channels")
        self.actions: list[np.ndarray] = []

    def _build_obs(self, step=None):
        rng = np.random.Generator(np.random.PCG64(self._steps))
        flat = rng.uniform(-1.0, 1.0, self.observation_space.shape).astype(np.float32)
        if self.channels is None:
            return flat
        return {"flat": flat, "spatial": rng.random((self.channels, 64, 64), dtype=np.float32)}

    def reset(self, **_):
        self._steps = 0
        return self._build_obs(), {}

    def step(self, action):
        self._steps += 1
        self.actions.append(np.asarray(action, np.float64).ravel().copy())
        return self._build_obs(), float(np.sum(self.actions[-1])), False, self._steps >= 8, {}


def _train(monkeypatch, directory, game, policy_type, *, seed=0, timesteps=24, **kwargs) -> list[np.ndarray]:
    """One short seeded run; returns every action it sent to the env."""
    directory.mkdir(exist_ok=True)
    spec, params = build_game_spec(game, directory, policy_type)
    policy_params = {**_TINY.get(policy_type, {})}
    if policy_type in _SB3_TYPES:
        # More than the old run trained for, so that a resume would have steps left to run.
        policy_params = {**_SB3_TINY, **_SB3_EXTRA[policy_type], "total_timesteps": timesteps}
        torch = pytest.importorskip("torch")
        torch.manual_seed(seed)
    channels = params["policy_params"].get("_n_channels")
    params.update(n_sims=1, policy_params=policy_params)
    if channels is not None:
        params["policy_params"]["_n_channels"] = channels
    real, seeds = _REAL_RNG, itertools.count(seed)
    monkeypatch.setattr(np.random, "default_rng", lambda s=None: real(next(seeds) if s is None else s))
    np.random.seed(seed)
    env = _RecordingEnv(spec, params)
    spec = dataclasses.replace(spec, make_env_fn=lambda: env, save_results_fn=None)
    training.train_rl(spec, RunConfig.from_training_params(params), no_interrupt=True, **kwargs)
    assert env.actions
    return env.actions


def _same(a, b) -> bool:
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def _make_recognisable(directory):
    """Tabular champions: a table that picks the last action wherever it has been."""
    table = directory / "policy_weights_qtable.npz"
    if not table.exists():
        return
    with np.load(table) as data:
        arrays = {k: data[k] for k in data.files}
    arrays["q_vals"][:, -1] = 100.0
    arrays["n_sa_vals"][:] = 1000
    np.savez(table, **arrays)


@pytest.mark.parametrize("policy_type", _ALL_POLICIES)
def test_starting_over_acts_like_an_empty_folder(policy_type, tmp_path, monkeypatch, caplog):
    if policy_type in _SB3_TYPES:
        pytest.importorskip("stable_baselines3")
        pytest.importorskip("sb3_contrib")
    game = _game_for(policy_type)
    old = tmp_path / "old"
    _train(monkeypatch, old, game, policy_type, seed=500, timesteps=8)
    if policy_type in _SB3_TYPES:  # a run cut short before its first checkpoint
        (old / "policy_weights_sb3_checkpoint.zip").unlink()
    _make_recognisable(old)
    for copy in ("resumed", "flagged"):
        shutil.copytree(old, tmp_path / copy)

    fresh = _train(monkeypatch, tmp_path / "empty", game, policy_type)
    resumed = _train(monkeypatch, tmp_path / "resumed", game, policy_type)
    caplog.set_level(logging.INFO)
    caplog.clear()
    flagged = _train(monkeypatch, tmp_path / "flagged", game, policy_type, re_initialize=True)

    assert not _same(resumed, fresh), "the old policy is not recognisable: the comparison below proves nothing"
    assert _same(flagged, fresh)
    if policy_type in _SB3_TYPES:
        assert len(flagged) == 24  # counted from 0: every step of the run was taken and recorded
    assert "resume" not in caplog.text and "loaded weights from" not in caplog.text


@pytest.mark.parametrize("policy_type", sorted(_SB3_TYPES & set(listed_policies("atari"))))
def test_starting_over_from_a_refused_checkpoint_does_not_load_it(policy_type, tmp_path, monkeypatch, caplog):
    pytest.importorskip("stable_baselines3")
    pytest.importorskip("sb3_contrib")
    old = tmp_path / "old"
    _train(monkeypatch, old, "atari", policy_type, seed=500, timesteps=8)
    record = old / SIDECAR
    data = json.loads(record.read_text())
    if "io_encoding" not in data:
        pytest.skip(f"{policy_type} is not refused: its encoding did not change")
    del data["io_encoding"]
    record.write_text(json.dumps(data))
    fresh = _train(monkeypatch, tmp_path / "empty", "atari", policy_type)
    caplog.set_level(logging.INFO)
    caplog.clear()

    flagged = _train(monkeypatch, old, "atari", policy_type, re_initialize=True)

    assert "will resume" not in caplog.text and "loaded SB3 model" not in caplog.text
    assert _same(flagged, fresh)
    from stable_baselines3.common.save_util import load_from_zip_file

    saved, _, _ = load_from_zip_file(old / "policy_weights_sb3_checkpoint.zip", device="cpu")
    assert saved["num_timesteps"] == len(flagged) == 24  # counted from 0: a resume would run 16 more


# ---------------------------------------------------------------------------
# Symbolic links and a missing training_params.yaml (issue #705)
# ---------------------------------------------------------------------------


def _tree(directory: Path) -> dict:
    """Every path under *directory* and beside it in ``elsewhere/``: link target or bytes."""
    found = {}
    for root in (directory, Path("elsewhere")):
        for path in sorted(root.rglob("*")):
            if path.is_symlink():
                found[str(path)] = f"-> {os.readlink(path)}"
            elif path.is_file():
                found[str(path)] = path.read_bytes()
    return found


def _link(directory: Path, name: str) -> None:
    """Move *name* out of the experiment and leave a link to it."""
    Path("elsewhere").mkdir()
    target = Path("elsewhere", Path(name).name).resolve()
    shutil.move(directory / name, target)
    (directory / name).symlink_to(target)


def _linked_champion(monkeypatch, linked: str) -> Path:
    directory, _ = _champion("cmaes")
    _run(monkeypatch)
    if linked.startswith("resume"):
        (directory / "resume").mkdir()
        (directory / "resume" / WEIGHTS).write_text("resume: state\n")
    _link(directory, linked)
    return directory


def _stub_bc(monkeypatch, *flags):
    _run_bc(monkeypatch, "fit", *flags)  # a fit that would fail: the refusal comes first


@pytest.mark.parametrize("command", [_run, _stub_bc], ids=["re-initialize", "bc"])
@pytest.mark.parametrize("linked", [WEIGHTS, "trainer_state.npz", "resume", f"resume/{WEIGHTS}"])
def test_a_linked_policy_file_is_refused_before_anything_moves(linked, command, monkeypatch):
    directory = _linked_champion(monkeypatch, linked)
    before = _tree(directory)
    seen = _spy_first_episode(monkeypatch, directory)

    flags = ("--re-initialize",) if command is _run else ()
    with pytest.raises((DiscardError, SystemExit), match=f"nothing was moved.*{linked} is a symbolic link"):
        command(monkeypatch, *flags)

    assert seen == []
    assert _tree(directory) == before
    assert not (directory / "discarded").exists()


def test_a_linked_policy_file_is_resumed_without_the_flag(monkeypatch):
    _linked_champion(monkeypatch, "trainer_state.npz")
    _run(monkeypatch)


def test_an_empty_linked_resume_folder_is_no_obstacle(monkeypatch):
    directory, _ = _champion()
    _run(monkeypatch)
    Path("elsewhere").mkdir()
    (directory / "resume").symlink_to(Path("elsewhere").resolve())

    _run(monkeypatch, "--re-initialize")

    assert len(_sets(directory)) == 1


@pytest.mark.parametrize("linked", [WEIGHTS, "resume"])
def test_restore_refuses_to_move_a_linked_current_policy(linked, monkeypatch):
    directory = _linked_champion(monkeypatch, linked)
    chosen = directory / "discarded" / "20260101T000000.000000Z"
    chosen.mkdir(parents=True)
    (chosen / WEIGHTS).write_text("older: champion\n")
    before = _tree(directory)

    with pytest.raises(SystemExit, match="symbolic link"):
        _run(monkeypatch, "--restore-discarded", chosen.name)

    assert _tree(directory) == before


def test_restore_without_training_params_names_the_missing_file(monkeypatch):
    directory, _ = _champion()
    _run(monkeypatch)
    _run(monkeypatch, "--re-initialize")
    [made] = _sets(directory)
    (directory / "training_params.yaml").unlink()
    before = _tree(directory)
    argv = ["main.py", str(directory), "--game", "gym_classic", "--restore-discarded", made.name]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit, match="has no training_params.yaml.*Put that file back"):
        main.main()

    assert _tree(directory) == before


# Last in the file: its server and heartbeat threads reserve address space that
# the sc2_cnn case above needs when the file is run under a memory cap.
def test_a_worker_with_the_bc_directory_builds_the_bc_policy(monkeypatch, tmp_path):
    grid = _Grid(monkeypatch, tmp_path)
    combo = ComboSpec(
        name="g",
        track="CartPole-v1",
        training_params=grid.params,
        reward_params={},
        game="gym_classic",
        bc_files=grid_search._bc_file_hashes(str(grid.bc)),
    )
    built = _spy_policy_source(monkeypatch)
    coord = Coordinator([combo], token="t", port=0)
    coord.start()
    try:
        run_worker(
            f"http://127.0.0.1:{coord.port}",
            "t",
            "w",
            heartbeat_interval=60.0,
            no_interrupt=True,
            re_initialize=False,
            pending_dir=str(tmp_path / "pending"),
            bc_warmstart_dir=str(grid.bc),
        )
    finally:
        coord.stop()

    assert coord.failed_runs() == {}
    [(_, loaded, _)] = built
    assert loaded == (grid.bc / WEIGHTS).read_bytes()
