"""How the tabular policies form states, and what happens to tables formed otherwise (issue #679).

The held-out games of the measurement have their own files, so they run in the
CI job that has their dependency: ``test_gym_classic_qtable.py``,
``test_atari_qtable.py`` and ``test_car_racing_qtable.py``.
"""

import collections
import hashlib
import json
import shutil
import socket
import sys
import threading
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import yaml

import grid_search
import main
from framework import training
from framework.obs_fingerprint import write_obs_fingerprint
from framework.obs_spec import ObsDim, ObsSpec
from framework.policies import (
    DEFAULT_N_BINS,
    EpsilonGreedyPolicy,
    UCBQPolicy,
    _discretize_obs,
    _state_peak_bytes,
    check_qtable_binning,
    load_qtable_npz,
    resolve_max_states,
    save_qtable_npz,
)
from games.sc2.obs_spec import SC2_MINIGAME_OBS_SPEC
from games.sc2.replay_bc import _fit_bc_tabular
from games.tmnf.obs_spec import TMNF_OBS_SPEC

REPO = Path(__file__).resolve().parents[1]
_TABLE_ARRAYS = ("q_keys", "q_vals", "n_sa_keys", "n_sa_vals", "n_s_keys", "n_s_vals")


def _states(spec, observations, n_bins=DEFAULT_N_BINS):
    return collections.Counter(_discretize_obs(o, spec.scales, n_bins) for o in observations)


def _as_old_table(path):
    """Rewrite *path* as versions before the state encoding saved it."""
    with np.load(path) as data:
        arrays = {k: data[k] for k in _TABLE_ARRAYS}
    np.savez(path, **arrays)


def test_bins_cover_the_obs_spec_range():
    scales = np.array([2.0], dtype=np.float32)
    values = [-5.0, -2.0, -1.5, -0.5, -1e-3, 0.0, 0.5, 1.5, 2.0, 5.0]
    bins = [_discretize_obs(np.array([v], dtype=np.float32), scales, 4)[0] for v in values]
    assert bins == [0, 0, 0, 1, 1, 2, 2, 3, 3, 3]


@pytest.mark.parametrize("n_bins", [2, DEFAULT_N_BINS, 6])
def test_even_n_bins_keeps_the_sign(n_bins):
    one = np.ones(1, dtype=np.float32)
    assert _discretize_obs(one * -1e-6, one, n_bins) != _discretize_obs(one * 1e-6, one, n_bins)


def test_features_in_zero_to_one_are_told_apart():
    """The Atari RAM and most SC2 features: one bin each at the old default."""
    spec = ObsSpec([ObsDim("a", 255.0, "")])
    assert len(_states(spec, np.arange(256, dtype=np.float32)[:, None])) == 2


def test_sc2_minigame_observations_differ():
    """Synthetic (no StarCraft II here): every feature non-negative, as in the minigames."""
    rng = np.random.default_rng(0)
    observations = rng.uniform(0, 1, (2000, SC2_MINIGAME_OBS_SPEC.dim)).astype(np.float32)
    observations *= SC2_MINIGAME_OBS_SPEC.scales
    assert len(_states(SC2_MINIGAME_OBS_SPEC, observations)) > 100


def test_tmnf_states_repeat_over_a_smooth_drive():
    """Synthetic (no game here): slowly varying features give neither one state nor one per step."""
    t = np.linspace(0, 20, 2000)[:, None]
    observations = (np.sin(t * np.linspace(0.3, 1.0, TMNF_OBS_SPEC.dim)) * 0.8).astype(np.float32)
    observations *= TMNF_OBS_SPEC.scales
    assert 20 < len(_states(TMNF_OBS_SPEC, observations)) < 1000


@pytest.mark.parametrize("cls", [EpsilonGreedyPolicy, UCBQPolicy])
def test_table_stays_within_max_states(cls):
    spec = ObsSpec([ObsDim(f"f{i}", 1.0, "") for i in range(128)])
    policy = cls(spec, np.eye(3, dtype=np.float32), max_states=50)
    rng = np.random.default_rng(0)
    for _ in range(300):
        obs, next_obs = rng.uniform(-1, 1, (2, 128)).astype(np.float32)
        policy.update(obs, 0, 1.0, next_obs, False)
    assert policy.n_states_visited == 50
    assert len(policy._n_sa) <= 50 and len(policy._n_s) <= 50


def test_n_bins_below_two_is_refused():
    with pytest.raises(ValueError, match="n_bins"):
        EpsilonGreedyPolicy(ObsSpec([ObsDim("a", 1.0, "")]), np.eye(2), n_bins=1)


def _trained(tmp_path, **kwargs):
    spec = ObsSpec([ObsDim("a", 1.0, "")])
    policy = EpsilonGreedyPolicy(spec, np.eye(2, dtype=np.float32), **kwargs)
    obs = np.array([0.5], dtype=np.float32)
    policy.update(obs, 0, 1.0, obs, False)
    weights = str(tmp_path / "w.yaml")
    policy.save(weights)
    return spec, weights


def _resume(spec, weights, **policy_params):
    return EpsilonGreedyPolicy._construct_or_resume(
        obs_spec=spec,
        head_names=None,
        discrete_actions=np.eye(2, dtype=np.float32),
        weights_file=weights,
        policy_params=policy_params,
        re_initialize=False,
    )


def test_own_table_is_loaded(tmp_path):
    spec, weights = _trained(tmp_path, n_bins=6)
    assert _resume(spec, weights, n_bins=6).n_states_visited == 1


def test_old_table_is_refused(tmp_path):
    spec, weights = _trained(tmp_path)
    _as_old_table(tmp_path / "w_qtable.npz")
    with pytest.raises(ValueError, match=r"state encoding 1.*new experiment name.*--re-initialize"):
        _resume(spec, weights)


def test_table_built_with_another_n_bins_is_refused(tmp_path):
    spec, weights = _trained(tmp_path, n_bins=6)
    with pytest.raises(ValueError, match="Set n_bins: 6"):
        _resume(spec, weights)


def test_converted_pickle_table_is_refused(tmp_path):
    """scripts/migrate_qtable_pkl.py writes no state encoding."""
    path = str(tmp_path / "w_qtable.npz")
    save_qtable_npz(path, {(1,): np.zeros(2, np.float32)}, {}, {}, n_actions=2)
    assert load_qtable_npz(path)[0]
    with pytest.raises(ValueError, match="state encoding 1"):
        check_qtable_binning(path, DEFAULT_N_BINS)


# -- through main.main(), as `python main.py <name> --game gym_classic` runs -------------

EXPERIMENT = Path("experiments/gym_classic/epsilon_greedy/CartPole-v1/run")


@pytest.fixture
def run(tmp_path, monkeypatch):
    (tmp_path / "games").symlink_to(REPO / "games")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(training.time, "sleep", lambda _s: None)
    EXPERIMENT.mkdir(parents=True)
    params = {
        "game": "gym_classic",
        "map_name": "CartPole-v1",
        "speed": 1.0,
        "in_game_episode_s": 1.0,
        "n_sims": 2,
        "policy_type": "epsilon_greedy",
        "policy_params": {},
    }
    (EXPERIMENT / "training_params.yaml").write_text(yaml.dump(params))
    reward_config = REPO / "games/gym_classic/config/reward_config.yaml"
    (EXPERIMENT / "reward_config.yaml").write_text(reward_config.read_text())

    def _run(*flags):
        monkeypatch.setattr(sys, "argv", ["main.py", "run", "--game", "gym_classic", "--no-interrupt", *flags])
        main.main()

    return _run


def _tree():
    return {
        p.relative_to(EXPERIMENT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in EXPERIMENT.rglob("*")
        if p.is_file()
    }


def test_resume_of_an_old_folder_writes_nothing(run):
    run()
    _as_old_table(EXPERIMENT / "policy_weights_qtable.npz")
    before = _tree()
    with pytest.raises(ValueError, match="state encoding 1"):
        run()
    assert _tree() == before


def test_re_initialize_keeps_the_old_table(run):
    run()
    table = EXPERIMENT / "policy_weights_qtable.npz"
    _as_old_table(table)
    old = hashlib.sha256(table.read_bytes()).hexdigest()
    run("--re-initialize")
    [kept] = (EXPERIMENT / "discarded").iterdir()
    assert hashlib.sha256((kept / table.name).read_bytes()).hexdigest() == old
    check_qtable_binning(str(table), DEFAULT_N_BINS)
    run()


# -- the cap follows the size of a state -------------------------------------------------


def test_default_cap_falls_with_the_observation_size():
    small, atari, rich, belief = (
        resolve_max_states(None, dim, actions) for dim, actions in ((4, 2), (128, 18), (323, 66), (3395, 66))
    )
    assert small == 500_000
    assert small > atari > rich > belief
    assert 10_000 < belief < 30_000


def test_policy_takes_the_derived_cap():
    spec = ObsSpec([ObsDim(f"f{i}", 1.0, "") for i in range(3395)])
    policy = UCBQPolicy(spec, np.zeros((66, 1), np.float32))
    assert policy.to_cfg()["max_states"] == resolve_max_states(None, 3395, 66) < 30_000


def test_explicit_cap_that_cannot_fit_is_refused(monkeypatch):
    monkeypatch.setattr("framework.cmaes._memory_limit_bytes", lambda: 2**30)
    spec = ObsSpec([ObsDim(f"f{i}", 1.0, "") for i in range(3395)])
    with pytest.raises(ValueError, match=r"max_states=500,000 .* 3,395 features .*GiB .*1\.0 GiB"):
        EpsilonGreedyPolicy(spec, np.zeros((66, 1), np.float32), max_states=500_000)
    assert EpsilonGreedyPolicy(spec, np.zeros((66, 1), np.float32), max_states=1000)


@pytest.mark.parametrize(("dim", "n_actions"), [(4, 2), (128, 18), (323, 66)])
def test_estimate_covers_the_measured_peaks(dim, n_actions, tmp_path):
    spec = ObsSpec([ObsDim(f"f{i}", 1.0, "") for i in range(dim)])
    states = 4000
    rng = np.random.default_rng(0)
    observations = rng.uniform(-1, 1, (states, dim)).astype(np.float32)
    weights = str(tmp_path / "w.yaml")
    tracemalloc.start()
    try:
        policy = EpsilonGreedyPolicy(spec, np.zeros((n_actions, 1), np.float32), n_bins=64, max_states=states)
        for obs in observations:
            policy.update(obs, 0, 1.0, obs, False)
        tracemalloc.reset_peak()
        policy.save(weights)
        save_peak = tracemalloc.get_traced_memory()[1]
        stored = policy.n_states_visited  # a few random observations may share a state
        del policy
        tracemalloc.reset_peak()
        loaded = _resume_any(spec, n_actions, weights, n_bins=64, max_states=states)
        held, load_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert loaded.n_states_visited == stored > 0.99 * states
    estimate = states * _state_peak_bytes(dim, n_actions) + 2_000_000  # fixed overheads
    assert save_peak < estimate
    assert load_peak < estimate
    assert held < estimate
    # The three tables share each key, as while training.
    assert next(iter(loaded._q_table)) is next(iter(loaded._n_sa)) is next(iter(loaded._n_s))


def _resume_any(spec, n_actions, weights, **policy_params):
    return EpsilonGreedyPolicy._construct_or_resume(
        obs_spec=spec,
        head_names=None,
        discrete_actions=np.zeros((n_actions, 1), np.float32),
        weights_file=weights,
        policy_params=policy_params,
        re_initialize=False,
    )


def test_table_larger_than_the_derived_cap_is_refused_and_loads_when_asked_for(tmp_path, monkeypatch):
    spec = ObsSpec([ObsDim("a", 1.0, ""), ObsDim("b", 1.0, "")])
    policy = EpsilonGreedyPolicy(spec, np.zeros((2, 1), np.float32), n_bins=100, max_states=100)
    for i in range(20):
        obs = np.array([-0.99 + 0.05 * i, 0.0], dtype=np.float32)
        policy.update(obs, 0, 1.0, obs, False)
    weights = str(tmp_path / "w.yaml")
    policy.save(weights)
    monkeypatch.setattr("framework.policies._DEFAULT_QTABLE_BYTES", 10 * _state_peak_bytes(2, 2))

    def load(**params):
        return _resume_any(spec, 2, weights, n_bins=100, **params)

    with pytest.raises(ValueError, match="holds 20 states.*Set policy_params max_states: 20"):
        load()
    assert load(max_states=20).n_states_visited == 20
    assert load(max_states=5).n_states_visited == 5


def test_bc_table_takes_the_derived_cap():
    spec = ObsSpec([ObsDim(f"f{i}", 1.0, "") for i in range(3395)])
    observations = np.zeros((3, 3395), np.float32)
    policy, _loss = _fit_bc_tabular(
        observations, np.zeros((3, 4), np.float32), spec, target="epsilon_greedy", n_bins=4, seed=0
    )
    assert policy._max_states == resolve_max_states(None, 3395, len(policy._discrete_actions)) < 30_000


def test_odd_n_bins_warns_once(caplog):
    with caplog.at_level("WARNING"):
        EpsilonGreedyPolicy(ObsSpec([ObsDim("a", 1.0, "")]), np.eye(2), n_bins=3)
    assert sum("odd" in r.message for r in caplog.records) == 1


# -- other features or scales ------------------------------------------------------------


@pytest.mark.parametrize(
    ("dims", "named"),
    [
        ([("a", 10.0)], "a: 1 -> 10"),
        ([("a", 1.0), ("b", 1.0)], "b: added"),
        ([("c", 1.0)], "c: added, a: removed"),
    ],
)
def test_table_from_other_features_or_scales_is_refused(dims, named, tmp_path):
    spec, weights = _trained(tmp_path)
    write_obs_fingerprint(weights, spec)
    assert _resume(spec, weights).n_states_visited == 1
    changed = ObsSpec([ObsDim(name, scale, "") for name, scale in dims])
    with pytest.raises(ValueError, match=f"{named}.*--re-initialize"):
        _resume(changed, weights)
    # The learner state of a run under a run budget is described by the same record.
    (tmp_path / "resume").mkdir()
    (tmp_path / "w_qtable.npz").rename(tmp_path / "resume" / "w_qtable.npz")
    (tmp_path / "w.yaml").rename(tmp_path / "resume" / "w.yaml")
    with pytest.raises(ValueError, match=named):
        _resume(changed, str(tmp_path / "resume" / "w.yaml"))


def test_table_without_a_record_loads(tmp_path):
    _spec, weights = _trained(tmp_path)
    changed = ObsSpec([ObsDim("a", 10.0, "")])
    assert _resume(changed, weights).n_states_visited == 1


# -- through grid_search.main() ----------------------------------------------------------


def _grid(tmp_path, **training_params):
    config = {
        "base_name": "g",
        "game": "gym_classic",
        "training_params": {
            "map_name": "CartPole-v1",
            "speed": 1.0,
            "in_game_episode_s": 1.0,
            "n_sims": 2,
            "policy_type": "epsilon_greedy",
            **training_params,
        },
        "reward_params": {},
    }
    path = tmp_path / "grid.yaml"
    path.write_text(yaml.dump(config))
    return str(path)


def _grid_tree(root):
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(root).rglob("*")
        if p.is_file()
    }


def _run_grid(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["grid_search.py", *argv, "--no-interrupt"])
    grid_search.main()


def _distributed():
    # A free port: --port 0 means "unset" to grid_search, which then takes 5555.
    with socket.socket() as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    return ["--distribute", "--port", str(port), "--local-workers", "1"]


@pytest.fixture
def in_tmp(tmp_path, monkeypatch):
    (tmp_path / "games").symlink_to(REPO / "games")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(REPO))  # for the local workers of --distribute, which run in tmp_path
    monkeypatch.setattr(training.time, "sleep", lambda _s: None)
    monkeypatch.setattr(grid_search, "sleep", lambda _s: None)  # the pause between combos
    return tmp_path


@pytest.mark.parametrize("distribute", [False, True])
@pytest.mark.parametrize("old", ["table", "pickle"])
def test_grid_rerun_of_an_old_folder_writes_nothing(distribute, old, in_tmp, monkeypatch):
    sweep = {"alpha": [0.1, 0.2]}
    _run_grid(monkeypatch, _grid(in_tmp, n_bins=3, **sweep))
    root = in_tmp / "experiments/gym_classic"
    tables = sorted(root.rglob("policy_weights_qtable.npz"))
    assert len(tables) == 2
    # Only the second combo is old: the first must not be rewritten before the refusal either.
    if old == "table":
        _as_old_table(tables[1])
    else:
        tables[1].unlink()
        tables[1].with_suffix(".pkl").write_bytes(b"not read")
    rerun_config = _grid(in_tmp, n_bins=3, n_sims=3, **sweep)
    before = _grid_tree(root)
    flags = _distributed() if distribute else []
    with pytest.raises(ValueError, match="state encoding 1|legacy Q-table"):
        _run_grid(monkeypatch, rerun_config, *flags)
    assert _grid_tree(root) == before


def test_setup_of_one_old_folder_writes_nothing(in_tmp, monkeypatch):
    """What a distributed worker runs on its own machine."""
    _run_grid(monkeypatch, _grid(in_tmp, n_bins=6))
    root = in_tmp / "experiments/gym_classic"
    [table] = root.rglob("policy_weights_qtable.npz")
    before = _grid_tree(root)
    t = {"map_name": "CartPole-v1", "policy_type": "epsilon_greedy", "n_bins": 4, "in_game_episode_s": 1.0}
    adapter = grid_search.GAME_ADAPTERS["gym_classic"]()
    with pytest.raises(ValueError, match="Set n_bins: 6"):
        grid_search._setup_experiment_dir(adapter, "g", t, {}, None)
    assert _grid_tree(root) == before


def test_grid_main_checks_the_bc_warm_start_table(in_tmp, monkeypatch):
    bc_dir = in_tmp / "bc"
    bc_dir.mkdir()
    _spec, weights = _trained(bc_dir)
    (bc_dir / "w.yaml").rename(bc_dir / "policy_weights.yaml")
    (bc_dir / "w_qtable.npz").rename(bc_dir / "policy_weights_qtable.npz")
    _as_old_table(bc_dir / "policy_weights_qtable.npz")
    (bc_dir / "bc_summary.json").write_text('{"bc_target": "epsilon_greedy"}')
    with pytest.raises(ValueError, match="delete .* to run BC again"):
        _run_grid(monkeypatch, _grid(in_tmp), "--bc-warmstart-dir", str(bc_dir))
    assert not (in_tmp / "experiments").exists()


def test_grid_with_a_bc_warm_start_checks_resumed_folders_first(in_tmp, monkeypatch):
    sweep = {"alpha": [0.1, 0.2]}
    _run_grid(monkeypatch, _grid(in_tmp, **sweep))
    root = in_tmp / "experiments/gym_classic"
    tables = sorted(root.rglob("policy_weights_qtable.npz"))
    bc_dir = in_tmp / "bc"
    bc_dir.mkdir()
    for name in ("policy_weights.yaml", "policy_weights_qtable.npz", "policy_weights_obs_scales.json"):
        (bc_dir / name).write_bytes((tables[0].parent / name).read_bytes())
    (bc_dir / "bc_summary.json").write_text('{"bc_target": "epsilon_greedy"}')
    _as_old_table(tables[1])
    rerun = _grid(in_tmp, n_sims=3, **sweep)
    before = _grid_tree(root)
    with pytest.raises(ValueError, match="state encoding 1"):
        _run_grid(monkeypatch, rerun, "--bc-warmstart-dir", str(bc_dir))
    assert _grid_tree(root) == before


def _bc_dir(tmp_path, monkeypatch, **training_params):
    """A BC warm-start directory: the champion of a one-combo grid run."""
    _run_grid(monkeypatch, _grid(tmp_path, **training_params))
    [table] = (tmp_path / "experiments").rglob("policy_weights_qtable.npz")
    bc_dir = tmp_path / "bc"
    shutil.copytree(table.parent, bc_dir)
    shutil.rmtree(tmp_path / "experiments")
    (bc_dir / "bc_summary.json").write_text('{"bc_target": "epsilon_greedy"}')
    return bc_dir


def _change_a_scale(bc_dir):
    record = bc_dir / "policy_weights_obs_scales.json"
    data = json.loads(record.read_text())
    data["scales"][0] *= 10
    record.write_text(json.dumps(data))


@pytest.mark.parametrize("distribute", [False, True])
def test_bc_warm_start_table_of_other_scales_is_refused_before_any_write(distribute, in_tmp, monkeypatch):
    bc_dir = _bc_dir(in_tmp, monkeypatch)
    _change_a_scale(bc_dir)
    config = _grid(in_tmp, alpha=[0.1, 0.2])
    before = _grid_tree(in_tmp)
    flags = _distributed() if distribute else []
    with pytest.raises(ValueError) as refusal:
        _run_grid(monkeypatch, config, "--bc-warmstart-dir", str(bc_dir), *flags)
    message = str(refusal.value)
    assert str(bc_dir) in message and "cart_position" in message and "g__alpha" in message
    assert "gamer-ai-bc-" not in message
    assert _grid_tree(in_tmp) == before
    assert not list((in_tmp / "experiments").rglob("*.yaml"))


@pytest.mark.parametrize("distribute", [False, True])
@pytest.mark.parametrize(("spoil", "named"), [(_change_a_scale, "cart_position"), (None, "state encoding 1")])
def test_re_initialize_with_an_unusable_bc_table_writes_nothing(distribute, spoil, named, in_tmp, monkeypatch):
    """A combination that starts over starts from the BC weights again, so they are checked."""
    bc_dir = _bc_dir(in_tmp, monkeypatch)
    sweep = {"alpha": [0.1, 0.2]}
    _run_grid(monkeypatch, _grid(in_tmp, n_bins=3, **sweep))
    if spoil is None:
        _as_old_table(bc_dir / "policy_weights_qtable.npz")
    else:
        spoil(bc_dir)
    config = _grid(in_tmp, **sweep)
    before = _grid_tree(in_tmp)
    flags = _distributed() if distribute else []
    with pytest.raises(ValueError) as refusal:
        _run_grid(monkeypatch, config, "--bc-warmstart-dir", str(bc_dir), "--re-initialize", *flags)
    message = str(refusal.value)
    assert str(bc_dir) in message and named in message
    assert "--re-initialize" not in message and "gamer-ai-bc-" not in message
    assert _grid_tree(in_tmp) == before


def test_re_initialize_with_a_good_bc_table_runs(in_tmp, monkeypatch):
    bc_dir = _bc_dir(in_tmp, monkeypatch)
    _run_grid(monkeypatch, _grid(in_tmp, n_bins=3))
    _run_grid(monkeypatch, _grid(in_tmp), "--bc-warmstart-dir", str(bc_dir), "--re-initialize")
    tables = sorted((in_tmp / "experiments").rglob("policy_weights_qtable.npz"))
    assert len(tables) == 2  # the new one, and the old one under discarded/
    [new] = [p for p in tables if "discarded" not in p.parts]
    check_qtable_binning(str(new), DEFAULT_N_BINS)


def test_refusal_of_a_staged_bc_table_names_the_real_directory(in_tmp, monkeypatch):
    """What a worker reports if the staged copy is refused after all."""
    bc_dir = _bc_dir(in_tmp, monkeypatch)
    game_spec = grid_search.GAME_ADAPTERS["gym_classic"]().build_game_spec(
        "g", "run", "run/policy_weights.yaml", "run/reward_config.yaml", {"map_name": "CartPole-v1"}, None
    )
    with pytest.raises(ValueError) as refusal:
        with grid_search._warm_started(game_spec, str(bc_dir), True) as started:
            staged = Path(started.warm_start.weights_file)
            _as_old_table(staged.with_name("policy_weights_qtable.npz"))
            check_qtable_binning(str(staged.with_name("policy_weights_qtable.npz")), DEFAULT_N_BINS)
    message = str(refusal.value)
    assert str(bc_dir / "policy_weights_qtable.npz") in message
    assert "--re-initialize" not in message and "gamer-ai-bc-" not in message


def test_fully_refused_distributed_grid_says_why(in_tmp, monkeypatch):
    config = _grid(in_tmp, n_bins=1)
    errors: list[BaseException] = []

    def run():
        try:
            _run_grid(monkeypatch, config, *_distributed(), "--max-attempts", "1")
        except BaseException as exc:
            errors.append(exc)

    # The grid needs a live worker: the wait for it is limited here.
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(90.0)
    assert not thread.is_alive(), "the distributed grid did not finish"
    with pytest.raises(RuntimeError, match=r"All 1 combination\(s\) failed.*n_bins must be >= 2"):
        raise errors[0]


def test_bc_warm_start_table_is_checked_against_every_map(in_tmp, monkeypatch):
    bc_dir = _bc_dir(in_tmp, monkeypatch)
    config = _grid(in_tmp, map_name=["CartPole-v1", "Acrobot-v1"])
    before = _grid_tree(in_tmp)
    with pytest.raises(ValueError, match="Acrobot-v1"):
        _run_grid(monkeypatch, config, "--bc-warmstart-dir", str(bc_dir))
    assert _grid_tree(in_tmp) == before


def test_inline_bc_refuses_other_observations_before_it_starts(in_tmp, monkeypatch):
    """``enable_belief`` is the sweep two shipped SC2 templates have."""
    calls = []
    monkeypatch.setattr("games.sc2.replay_bc.run", lambda *args, **kwargs: calls.append(kwargs))
    config = {
        "base_name": "g",
        "game": "sc2",
        "training_params": {
            "map_name": "MoveToBeacon",
            "in_game_episode_s": 1.0,
            "n_sims": 1,
            "policy_type": "epsilon_greedy",
            "enable_belief": [False, True],
        },
        "reward_params": {},
        "bc": {"bc_target": "epsilon_greedy", "replay_dir": str(in_tmp)},
    }
    path = in_tmp / "sc2.yaml"
    path.write_text(yaml.dump(config))
    before = _grid_tree(in_tmp)
    with pytest.raises(ValueError, match="another observation.*enable_belief=False"):
        _run_grid(monkeypatch, str(path))
    assert calls == []
    assert _grid_tree(in_tmp) == before
    assert not list(in_tmp.glob("experiments/**/*.*"))


@pytest.fixture
def bc_calls(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("games.sc2.replay_bc.run", lambda *args, **kwargs: calls.append(kwargs))
    adapter = grid_search.GAME_ADAPTERS["sc2"]()
    monkeypatch.setattr(adapter, "experiment_dir_root", lambda *_: str(tmp_path))

    def run(bc_cfg, **training_spec):
        cfg = {"bc_target": "epsilon_greedy", "replay_dir": str(tmp_path), **bc_cfg}
        grid_search._run_inline_bc(cfg, adapter, "g", {"map_name": "MoveToBeacon", **training_spec}, None, "sc2")
        return calls

    run.calls = calls
    return run


@pytest.mark.parametrize("spec", [{"n_bins": 6}, {"policy_params": {"n_bins": 6}}, {"n_bins": [6]}])
def test_inline_bc_builds_the_table_the_grid_will_load(spec, bc_calls):
    bc_cfg = {"n_bins": 6} if spec == {"n_bins": [6]} else {}
    assert [c["n_bins"] for c in bc_calls(bc_cfg, **spec)] == [6]


@pytest.mark.parametrize(
    ("bc_cfg", "spec"),
    [({}, {"n_bins": [3, 4, 6]}), ({"n_bins": 6}, {"n_bins": [4, 6]}), ({"n_bins": 6}, {})],
)
def test_inline_bc_refuses_a_swept_n_bins_before_it_starts(bc_cfg, spec, bc_calls):
    with pytest.raises(ValueError, match="one BC clone, but n_bins differs"):
        bc_calls(bc_cfg, **spec)
    assert bc_calls.calls == []
