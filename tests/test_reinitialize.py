"""--re-initialize moves the saved policy into discarded/<timestamp>/ (issue #700).

The runs go through ``main.main()`` on Gymnasium classic control, so the code
under test is what ``python main.py <name> --re-initialize`` executes.
"""

import hashlib
import logging
import os
import sys
from pathlib import Path

import pytest
import yaml

import grid_search
import main
from framework import discard, training
from framework.discard import DiscardError, discard_saved_policy, saved_policy_paths
from framework.obs_fingerprint import fingerprint_path
from framework.policies import WeightedLinearPolicy
from games.gym_classic.adapter import GymClassicAdapter

REPO = Path(__file__).resolve().parents[1]
EXPERIMENT = Path("experiments/gym_classic/genetic/CartPole-v1")
WEIGHTS = "policy_weights.yaml"
SIDECAR = "policy_weights_obs_scales.json"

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


def _spy_policy_start(monkeypatch, directory: Path) -> list[list[str]]:
    """Record which saved files exist at the moment the new run builds its policy."""
    seen: list[list[str]] = []
    real = training._make_policy

    def spy(*args, **kwargs):
        paths = saved_policy_paths(str(directory / WEIGHTS))
        seen.append([os.path.basename(p) for p in paths if os.path.exists(p)])
        return real(*args, **kwargs)

    monkeypatch.setattr(training, "_make_policy", spy)
    return seen


def _assert_discarded_and_clean(directory, champion, before, seen):
    [made] = _sets(directory)
    assert _hashes(made, champion) == before
    assert seen == [[SIDECAR]]  # only the new run's own record was there


@pytest.mark.parametrize("policy_type", sorted(FRAMEWORK_POLICIES))
def test_champion_is_moved_not_deleted(policy_type, monkeypatch):
    params, files = FRAMEWORK_POLICIES[policy_type]
    directory = _experiment(policy_type, params)
    _run(monkeypatch)
    champion = [*files, SIDECAR]
    before = _hashes(directory, champion)

    seen = _spy_policy_start(monkeypatch, directory)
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
    built = _spy_policy_start(monkeypatch, directory)
    with pytest.raises(DiscardError, match="locked.*Nothing moved"):
        _run(monkeypatch, "--re-initialize")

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


def test_grid_search_run_keeps_champion_even_with_bc_warmstart(monkeypatch, tmp_path):
    """The BC copy used to land on top of the champion before it was moved."""
    monkeypatch.setattr(grid_search, "sleep", lambda _s: None)
    params = _params("genetic", {})
    params.update(population_size=4, elite_k=2)
    combo = [{"training_params": params, "reward_params": {}}]

    def run(**kwargs):
        grid_search._run_local(
            GymClassicAdapter(), combo, ["g"], None, no_interrupt=True, **{"re_initialize": False, **kwargs}
        )

    run()
    directory = EXPERIMENT / "g"
    before = _hashes(directory, [WEIGHTS])
    (tmp_path / "bc").mkdir()
    (tmp_path / "bc" / WEIGHTS).write_text("bc: weights\n")
    run(re_initialize=True, bc_warmstart_dir=str(tmp_path / "bc"))

    [made] = _sets(directory)
    assert _hashes(made, [WEIGHTS]) == before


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


def test_linear_policy_built_directly_moves_the_old_file(tmp_path):
    weights = tmp_path / WEIGHTS
    weights.write_text("old champion")
    adapter = GymClassicAdapter()
    spec = adapter.build_game_spec("x", str(tmp_path), str(weights), "unused", _params("genetic", {}), None)

    WeightedLinearPolicy._construct_or_resume(
        obs_spec=spec.obs_spec,
        head_names=spec.head_names,
        discrete_actions=None,
        weights_file=str(weights),
        policy_params={},
        re_initialize=True,
    )

    [made] = _sets(tmp_path)
    assert (made / WEIGHTS).read_text() == "old champion"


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

    seen = _spy_policy_start(monkeypatch, directory)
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
