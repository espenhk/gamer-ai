"""--re-initialize moves the saved policy into discarded/<timestamp>/ (issue #700).

The runs go through ``main.main()`` on Gymnasium classic control, so the code
under test is what ``python main.py <name> --re-initialize`` executes.
"""

import dataclasses
import datetime
import hashlib
import json
import logging
import os
import sys
from pathlib import Path

import gymnasium
import numpy as np
import pytest
import yaml
from gymnasium import spaces
from test_readme_policies import build_game_spec

import grid_search
import main
from framework import bc, cmaes, discard, training
from framework.base_env import BaseGameEnv
from framework.discard import DiscardError, discard_saved_policy, restore_discarded, saved_policy_paths
from framework.gym_support import GymnasiumEnv
from framework.obs_fingerprint import fingerprint_path
from framework.policies import WeightedLinearPolicy
from framework.run_config import ProbeAction, ProbeSpec, RunConfig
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
        "game compatibility": (ValueError, lambda: rewrite(policy_type="sc2_genetic", policy_params={})),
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
# --bc --re-initialize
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


def test_bc_re_initialize_keeps_the_old_champion(monkeypatch):
    directory, champion = _champion()
    _run(monkeypatch)
    before = _hashes(directory, champion)

    _run_bc(monkeypatch, None, "--re-initialize")

    [made] = _sets(directory)
    assert _hashes(made, champion) == before
    assert (directory / WEIGHTS).read_text() == "bc: champion\n"


@pytest.mark.parametrize("fail_at", ["validate", "import", "fit", "target"])
def test_failed_bc_re_initialize_moves_nothing(fail_at, monkeypatch):
    directory, champion = _champion()
    _run(monkeypatch)
    before = _hashes(directory, champion)

    with pytest.raises(SystemExit):
        _run_bc(monkeypatch, fail_at, "--re-initialize", target="nope" if fail_at == "target" else "stub")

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
