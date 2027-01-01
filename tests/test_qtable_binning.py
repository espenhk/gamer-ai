"""How the tabular policies form states, and what happens to tables formed otherwise (issue #679).

The held-out games of the measurement have their own files, so they run in the
CI job that has their dependency: ``test_gym_classic_qtable.py``,
``test_atari_qtable.py`` and ``test_car_racing_qtable.py``.
"""

import collections
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

import grid_search
import main
from framework import training
from framework.obs_spec import ObsDim, ObsSpec
from framework.policies import (
    DEFAULT_N_BINS,
    EpsilonGreedyPolicy,
    UCBQPolicy,
    _discretize_obs,
    check_qtable_binning,
    load_qtable_npz,
    save_qtable_npz,
)
from games.sc2.obs_spec import SC2_MINIGAME_OBS_SPEC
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


def test_grid_refuses_an_unusable_bc_table_before_any_combo(tmp_path):
    _spec, weights = _trained(tmp_path)
    Path(weights).with_name("w_qtable.npz").rename(tmp_path / "policy_weights_qtable.npz")
    good = {"training_params": {"policy_params": {}}}
    grid_search._check_bc_qtable(str(tmp_path), [good])
    with pytest.raises(ValueError, match="delete .* to run BC again"):
        grid_search._check_bc_qtable(str(tmp_path), [good, {"training_params": {"n_bins": 3}}])


def test_inline_bc_bins_as_the_grid_does():
    assert grid_search._base_n_bins({"policy_params": {"n_bins": 6}}) == 6
    assert grid_search._base_n_bins({"n_bins": [3, 6]}) == DEFAULT_N_BINS
    assert grid_search._base_n_bins({}) == DEFAULT_N_BINS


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
