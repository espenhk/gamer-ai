"""SC2 --play and behaviour-cloning gaps (issue #694).  Neither PySC2 nor StarCraft II is needed."""

from __future__ import annotations

import dataclasses
import os
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import yaml

import grid_search
from framework.bc import run as bc_run
from framework.policies import POLICY_REGISTRY, EpsilonGreedyPolicy, UCBQPolicy
from games.sc2.actions import DISCRETE_ACTIONS, fn_ids_for_race
from games.sc2.adapter import SC2Adapter, _get_obs_spec
from games.sc2.bc_adapter import SC2BCAdapter, spatial_channels
from games.sc2.cnn_policy import _GRID_XY, _ROW_XY, SC2CNNEvolutionPolicy, SC2CNNModel
from games.sc2.obs_spec import SC2_MINIGAME_OBS_SPEC as SPEC
from games.sc2.play import _run_episode
from games.sc2.sc2_policies import (
    N_FUNCTION_IDS,
    SC2CMAESPolicy,
    SC2GeneticPolicy,
    SC2LSTMEvolutionPolicy,
    SC2LSTMPolicy,
    SC2MultiHeadLinearPolicy,
    SC2NeuralDQNPolicy,
    SC2NeuralNetPolicy,
    SC2REINFORCEPolicy,
)
from grid_search import (
    _check_bc_clone_observations,
    _check_bc_observations,
    _copy_bc_weights,
    _inline_clone_settings,
    _load_grid_config,
    _run_inline_bc,
    _setup_experiment_dir,
    _validate_bc_warmstart_combos,
    _warm_started,
)

_HEADS = ["fn_idx", "x", "y", "queue"]
_OBS = np.ones(SPEC.dim, dtype=np.float32)


def _demos(n: int = 12) -> dict:
    rng = np.random.default_rng(0)
    actions = np.zeros((n, 4), dtype=np.float32)
    actions[:, 0] = 2
    actions[:, 1:3] = rng.random((n, 2))
    return {"obs": rng.random((n, SPEC.dim)).astype(np.float32), "actions": actions}


# -- item 1: --play ----------------------------------------------------------


class _Client:
    """Only no_op and select_army at the start; function 2 from the first step on."""

    def __init__(self):
        self.actions: list[int] = []

    def reset(self):
        return _OBS, {"available_fn_ids": {0, 1}}

    def step(self, action):
        self.actions.append(int(action[0]))
        return _OBS, 0.0, len(self.actions) == 3, {"available_fn_ids": {0, 1, 2}}


def test_play_uses_each_steps_available_functions():
    fn_weights = np.zeros((N_FUNCTION_IDS, SPEC.dim), dtype=np.float32)
    fn_weights[2] = 1.0  # function 2 scores highest whenever it is allowed
    policy = SC2MultiHeadLinearPolicy(SPEC)
    policy._fn_weights = fn_weights
    client = _Client()
    _run_episode(client, policy)
    assert client.actions[0] != 2
    assert client.actions[1:] == [2, 2]


def test_play_does_not_reset_the_lstm_state_between_steps():
    policy = SC2LSTMPolicy(SPEC, hidden_size=4, seed=0)
    with patch.object(SC2LSTMPolicy, "_reset_hidden_state", autospec=True) as reset:
        _run_episode(_Client(), policy)
    assert reset.call_count == 2  # episode start and end only


# -- item 2: the inline BC clone of a grid -----------------------------------


def _inline_bc(tmp_path: Path, monkeypatch, training: dict, bc: dict | None = None) -> dict:
    monkeypatch.chdir(tmp_path)
    training = {"map_name": "MoveToBeacon", **training}
    with patch("games.sc2.replay_bc.run") as run:
        _run_inline_bc({"replay_dir": "replays", **(bc or {})}, SC2Adapter(), "g", training, None, "sc2")
    return run.call_args.kwargs


@pytest.mark.parametrize(
    ("training", "argument", "value"),
    [
        ({"policy_type": "sc2_reinforce", "hidden_sizes": [[24, 12]]}, "hidden_sizes", [24, 12]),
        ({"policy_type": "sc2_neural_net", "policy_params": {"hidden_sizes": [24]}}, "hidden_sizes", [24]),
        # The top level wins over policy_params, as in the grid's own runs.
        (
            {"policy_type": "sc2_neural_net", "hidden_sizes": [[8]], "policy_params": {"hidden_sizes": [24]}},
            "hidden_sizes",
            [8],
        ),
        ({"policy_type": "epsilon_greedy", "n_bins": 5}, "n_bins", 5),
        ({"policy_type": "sc2_lstm", "hidden_size": 16}, "bc_lstm_hidden_size", 16),
        ({"policy_type": "sc2_cmaes", "policy_params": {"covariance": "diagonal"}}, "covariance", "diagonal"),
        ({"policy_type": "sc2_cnn", "screen_layers": ["a", "b"]}, "n_channels", 2),
        ({"policy_type": "sc2_reinforce", "agent_race": "terran"}, "agent_race", "terran"),
        ({"policy_type": "sc2_reinforce", "agent_race": ["terran", "zerg"]}, "agent_race", "random"),
        ({"policy_type": "sc2_cnn", "screen_layers": ["a"], "minimap_layers": ["b"]}, "n_channels", 2),
        ({"policy_type": "sc2_neural_dqn", "policy_params": {"dueling": True}}, "dueling", True),
        (
            {"policy_type": "sc2_neural_dqn", "policy_params": {"replay_buffer_size": 300}},
            "replay_buffer_size",
            300,
        ),
    ],
)
def test_the_inline_clone_is_built_with_the_grids_settings(tmp_path, monkeypatch, training, argument, value):
    training = {"bc_target": training["policy_type"], **training}
    assert _inline_bc(tmp_path, monkeypatch, training)[argument] == value


@pytest.mark.parametrize(
    ("training", "bc"),
    [
        ({"policy_type": "sc2_reinforce", "hidden_sizes": [[8], [16]]}, {}),
        ({"policy_type": "sc2_reinforce", "hidden_sizes": [[8]]}, {"hidden_sizes": [16]}),
        ({"policy_type": "epsilon_greedy", "bc_target": "epsilon_greedy"}, {"n_bins": 5}),
        ({"policy_type": "sc2_cnn", "bc_target": "sc2_cnn"}, {}),
    ],
)
def test_a_grid_that_one_clone_cannot_serve_is_refused_before_anything_is_written(tmp_path, monkeypatch, training, bc):
    with pytest.raises(ValueError):
        _inline_bc(tmp_path, monkeypatch, training, bc)
    assert list(tmp_path.iterdir()) == []


def test_shipped_grids_with_a_bc_section_can_be_served_by_one_clone():
    shipped = Path(__file__).resolve().parents[1] / "games" / "sc2" / "config"
    grids = [_load_grid_config(str(path)) for path in sorted(shipped.glob("gs*.yaml"))]
    with_bc = [(training, bc) for *_, training, _, _, bc in grids if bc]
    assert with_bc
    for training, bc in with_bc:
        _inline_clone_settings(bc, bc["bc_target"], training)


def test_a_saved_clone_of_another_size_is_refused(tmp_path):
    (tmp_path / "bc_summary.json").write_text('{"bc_target": "sc2_reinforce"}')
    (tmp_path / "policy_weights.yaml").write_text(yaml.safe_dump({"hidden_sizes": [128, 64]}))
    combo = {"training_params": {"policy_type": "sc2_reinforce", "hidden_sizes": [16]}}
    with pytest.raises(ValueError, match=r"hidden_sizes=\[16\].*built with hidden_sizes=\[128, 64\]"):
        _validate_bc_warmstart_combos(str(tmp_path), [combo], ["g__hs16"])
    combo["training_params"]["hidden_sizes"] = [128, 64]
    _validate_bc_warmstart_combos(str(tmp_path), [combo], ["g__hs128x64"])


# -- item 4: sc2_cnn channels ------------------------------------------------


def _resume_cnn(weights: str, n_channels: int) -> SC2CNNEvolutionPolicy:
    return SC2CNNEvolutionPolicy._construct_or_resume(
        obs_spec=SPEC,
        head_names=_HEADS,
        discrete_actions=DISCRETE_ACTIONS,
        weights_file=weights,
        policy_params={"_n_channels": n_channels, "population_size": 4},
        re_initialize=False,
    )


def test_the_cnn_clone_has_one_channel_per_spatial_layer_and_loads_in_training(tmp_path):
    params = {"screen_layers": ["player_relative", "unit_density"], "seed": 0}
    policy, _ = SC2BCAdapter().fit_bc(_demos(), SPEC, target="sc2_cnn", training_params=params)
    weights = str(tmp_path / "policy_weights.yaml")
    policy.save(weights)
    loaded = _resume_cnn(weights, 2)
    np.testing.assert_array_equal(loaded._champion.to_flat(), policy._champion.to_flat())


def test_a_cnn_champion_that_does_not_fit_is_refused_not_replaced(tmp_path):
    policy, _ = SC2BCAdapter().fit_bc(_demos(), SPEC, target="sc2_cnn", training_params={"screen_layers": ["a"]})
    weights = str(tmp_path / "policy_weights.yaml")
    policy.save(weights)
    before = (tmp_path / "policy_weights.npz").read_bytes()
    with pytest.raises(ValueError, match="--re-initialize"):
        _resume_cnn(weights, 2)
    assert (tmp_path / "policy_weights.npz").read_bytes() == before


# -- item 6: agent_race ------------------------------------------------------


@pytest.mark.parametrize("target", ["sc2_reinforce", "sc2_neural_net", "sc2_neural_dqn"])
def test_the_clone_records_the_agent_race(target):
    params = {"agent_race": "terran", "bc_epochs": 1, "hidden_sizes": [4], "seed": 0}
    policy, _ = SC2BCAdapter().fit_bc(_demos(), SPEC, target=target, training_params=params)
    assert policy.to_cfg()["race"] == "terran"


def test_a_resumed_lstm_champion_keeps_the_race_mask(tmp_path):
    weights = str(tmp_path / "policy_weights.yaml")
    SC2LSTMPolicy(SPEC, hidden_size=4, seed=0).save(weights)
    policy = SC2LSTMEvolutionPolicy._construct_or_resume(
        obs_spec=SPEC,
        head_names=_HEADS,
        discrete_actions=DISCRETE_ACTIONS,
        weights_file=weights,
        policy_params={"hidden_size": 4, "_agent_race": "terran"},
        re_initialize=False,
    )
    assert policy._champion._race_fn_ids == fn_ids_for_race("terran")


# -- item 7: sc2_cnn spatial head --------------------------------------------


def test_the_cnn_spatial_head_has_one_output_per_screen_point():
    assert len(_GRID_XY) == len({tuple(row[1:3]) for row in DISCRETE_ACTIONS.tolist()}) == 65
    assert SC2CNNModel(1, SPEC, seed=0).W_sp.shape == (65, 256)


def test_a_champion_with_the_old_spatial_head_still_loads_and_resumes(tmp_path):
    """The files as main wrote them: one spatial output per action row."""
    old = SC2CNNModel(1, SPEC, seed=0, grid_xy=_ROW_XY)
    assert old.W_sp.shape == (len(DISCRETE_ACTIONS), 256)
    flat = old.to_flat()
    weights = str(tmp_path / "policy_weights.yaml")
    np.savez(tmp_path / "policy_weights.npz", flat=flat, n_channels=1, obs_dim=SPEC.dim, flat_dim=len(flat))
    mean = flat.astype(np.float64) + 0.5
    np.savez(tmp_path / "trainer_state.npz", mean=mean, sigma=0.02, flat_dim=len(flat))

    policy = _resume_cnn(weights, 1)
    np.testing.assert_array_equal(policy._champion.to_flat(), flat)
    np.testing.assert_array_equal(policy._mean, mean)
    assert policy.sigma == 0.02
    obs = {"flat": _OBS, "spatial": np.random.default_rng(1).random((1, 16, 16)).astype(np.float32)}
    np.testing.assert_array_equal(policy(obs), old(obs))
    assert all(ind.W_sp.shape == old.W_sp.shape for ind in policy.sample_population())
    policy.update_distribution([float("inf"), 0.0, 0.0, 0.0])
    policy.save(weights)
    assert os.path.exists(tmp_path / "policy_weights.npz")
    assert _resume_cnn(weights, 1)._champion.W_sp.shape == old.W_sp.shape


def test_minimap_layers_are_input_channels():
    assert spatial_channels({"screen_layers": ["a"], "minimap_layers": ["b", "c"]}) == 3


def test_a_saved_cnn_clone_of_another_channel_count_is_refused(tmp_path):
    (tmp_path / "bc_summary.json").write_text('{"bc_target": "sc2_cnn"}')
    np.savez(tmp_path / "policy_weights.npz", n_channels=1)
    combo = {"training_params": {"policy_type": "sc2_cnn", "screen_layers": ["a", "b"]}}
    with pytest.raises(ValueError, match="built with 1 channel"):
        _validate_bc_warmstart_combos(str(tmp_path), [combo], ["g"])
    combo["training_params"]["screen_layers"] = ["a"]
    _validate_bc_warmstart_combos(str(tmp_path), [combo], ["g"])


@pytest.mark.parametrize(("saved", "other"), [("full", "diagonal"), ("diagonal", "full")])
def test_a_saved_clone_of_another_covariance_mode_is_refused(tmp_path, saved, other):
    params = {"policy_params": {"fn_subset": "minigame_move", "covariance": saved}}
    policy, _ = SC2BCAdapter().fit_bc(_demos(), SPEC, target="sc2_cmaes", training_params=params)
    policy.save_trainer_state(str(tmp_path / "trainer_state.npz"))
    (tmp_path / "bc_summary.json").write_text('{"bc_target": "sc2_cmaes"}')

    def combo(mode: str) -> dict:
        return {"training_params": {"policy_type": "sc2_cmaes", "policy_params": {"covariance": mode}}}

    with pytest.raises(ValueError, match=f"covariance='{other}'.*covariance='{saved}'"):
        _validate_bc_warmstart_combos(str(tmp_path), [combo(saved), combo(other)], ["a", "b"])
    _validate_bc_warmstart_combos(str(tmp_path), [combo(saved)], ["a"])


# -- a warm start takes the network, not the clone's hyperparameters ---------

_RUNS = {
    "sc2_neural_dqn": (
        SC2NeuralDQNPolicy,
        {
            "learning_rate": 0.05,
            "epsilon_start": 0.7,
            "epsilon_decay_steps": 168_000,
            "gamma": 0.9,
            "replay_buffer_size": 7,
            "min_replay_size": 5,
        },
    ),
    "sc2_reinforce": (
        SC2REINFORCEPolicy,
        {"learning_rate": 0.05, "gamma": 0.9, "entropy_coeff": 0.2, "gae_lambda": 0.5, "spatial_std": 0.3},
    ),
}


@dataclasses.dataclass(frozen=True)
class _Spec:
    """What ``_warm_started`` reads and sets of a ``GameSpec``."""

    weights_file: str
    warm_start: object = None


def _resume(target: str, weights: str, wanted: dict):
    return _RUNS[target][0]._construct_or_resume(
        obs_spec=SPEC,
        head_names=_HEADS,
        discrete_actions=DISCRETE_ACTIONS,
        weights_file=weights,
        policy_params={**wanted, "hidden_sizes": [64], "_agent_race": "terran"},
        re_initialize=False,
    )


def _saved_clone(folder: Path, target: str, *, marked: bool = True):
    """A clone as ``--bc`` writes it; ``marked=False``: as it was written before the mark."""
    params = {"hidden_sizes": [4], "bc_epochs": 1, "seed": 0}
    clone, _ = SC2BCAdapter().fit_bc(_demos(), SPEC, target=target, training_params=params)
    if not marked:
        clone.bc_clone = False
    folder.mkdir()
    clone.save(str(folder / "policy_weights.yaml"))
    clone.save_trainer_state(str(folder / "trainer_state.npz"))
    (folder / "bc_summary.json").write_text(f'{{"bc_target": "{target}"}}')
    return clone


@pytest.mark.parametrize("target", sorted(_RUNS))
@pytest.mark.parametrize("marked", [True, False], ids=["new clone", "clone without the mark"])
def test_a_warm_started_run_has_its_own_hyperparameters(tmp_path, target, marked):
    wanted = _RUNS[target][1]
    clone = _saved_clone(tmp_path / "bc", target, marked=marked)
    (tmp_path / "run").mkdir()
    weights = str(tmp_path / "run" / "policy_weights.yaml")
    with _warm_started(_Spec(weights), str(tmp_path / "bc"), False) as spec:
        policy = _resume(target, spec.warm_start.weights_file, wanted)
        spec.warm_start.install()
    cfg, cloned = policy.to_cfg(), clone.to_cfg()
    assert {key: cfg[key] for key in wanted} == wanted
    assert cfg["race"] == "terran"
    assert "bc_clone" not in cfg
    network = "online_weights" if target == "sc2_neural_dqn" else "trunk_weights"
    assert cfg["hidden_sizes"] == [4]
    assert cfg[network] == cloned[network]
    if target == "sc2_neural_dqn":
        assert cfg["epsilon"] == pytest.approx(0.7)
        assert len(policy._replay) == 7  # the newest demonstrations that fit
    # The installed copy, not yet trained, is warm-started again.
    with _warm_started(_Spec(weights), str(tmp_path / "bc"), False) as spec:
        assert spec.warm_start is not None


def test_an_untrained_folder_with_an_unmarked_clone_is_warm_started_again(tmp_path):
    """As code before the mark left it: a plain copy of the clone, never trained."""
    _saved_clone(tmp_path / "bc", "sc2_neural_dqn", marked=False)
    (tmp_path / "run").mkdir()
    _copy_bc_weights(str(tmp_path / "bc"), str(tmp_path / "run"))
    weights = str(tmp_path / "run" / "policy_weights.yaml")
    with _warm_started(_Spec(weights), str(tmp_path / "bc"), False) as spec:
        wanted = _RUNS["sc2_neural_dqn"][1]
        cfg = _resume("sc2_neural_dqn", spec.warm_start.weights_file, wanted).to_cfg()
    assert cfg["learning_rate"] == wanted["learning_rate"]


def test_a_clone_from_main_py_bc_takes_the_runs_hyperparameters(tmp_path):
    """``--bc`` writes into the experiment itself: no grid copy marks the file."""
    for target, (_, wanted) in _RUNS.items():
        _saved_clone(tmp_path / target, target)
        cfg = _resume(target, str(tmp_path / target / "policy_weights.yaml"), wanted).to_cfg()
        assert {key: cfg[key] for key in wanted} == wanted, target


@pytest.mark.parametrize("target", sorted(_RUNS))
def test_a_trained_folder_is_resumed_as_it_is(tmp_path, target):
    wanted = {**_RUNS[target][1], "learning_rate": 0.05}
    if target == "sc2_neural_dqn":
        wanted.update(epsilon_decay_steps=10, batch_size=4)
    _saved_clone(tmp_path / "bc", target)
    (tmp_path / "run").mkdir()
    weights = str(tmp_path / "run" / "policy_weights.yaml")
    with _warm_started(_Spec(weights), str(tmp_path / "bc"), False) as spec:
        policy = _resume(target, spec.warm_start.weights_file, wanted)
        spec.warm_start.install()
    rng = np.random.default_rng(0)
    for step in range(4):
        obs = rng.random(SPEC.dim).astype(np.float32)
        action = policy(obs)
        policy.update(obs, action, 1.0, obs, step == 3, info={})
    policy.on_episode_end()
    policy.save(weights)
    policy.save_trainer_state(str(tmp_path / "run" / "trainer_state.npz"))
    trained = policy.to_cfg()
    assert "bc_clone" not in (tmp_path / "run" / "policy_weights.yaml").read_text()

    before = {path.name: path.read_bytes() for path in (tmp_path / "run").iterdir()}
    with _warm_started(_Spec(weights), str(tmp_path / "bc"), False) as spec:
        assert spec.warm_start is None  # neither copied over nor marked
    assert {path.name: path.read_bytes() for path in (tmp_path / "run").iterdir()} == before
    resumed = _resume(target, weights, {**wanted, "learning_rate": 0.001}).to_cfg()
    assert resumed["learning_rate"] == 0.05
    if target == "sc2_neural_dqn":
        assert resumed["epsilon"] == pytest.approx(trained["epsilon"])
        assert trained["epsilon"] < 0.7


def test_the_dqn_clone_fills_the_runs_replay_buffer():
    params = {"policy_params": {"replay_buffer_size": 5, "hidden_sizes": [4]}}
    policy, fill = SC2BCAdapter().fit_bc(_demos(), SPEC, target="sc2_neural_dqn", training_params=params)
    assert (len(policy._replay), fill) == (5, 1.0)


# -- the run's own initial_sigma / epsilon / race win over the clone's (#722) -

_BY_TYPE = {
    "sc2_cmaes": SC2CMAESPolicy,
    "sc2_lstm": SC2LSTMEvolutionPolicy,
    "sc2_cnn": SC2CNNEvolutionPolicy,
    "sc2_genetic": SC2GeneticPolicy,
    "sc2_neural_net": SC2NeuralNetPolicy,
    "epsilon_greedy": EpsilonGreedyPolicy,
    "ucb_q": UCBQPolicy,
}
_SMALL = {"hidden_size": 4, "population_size": 4, "_n_channels": 1, "fn_subset": "minigame_move"}


def _write_clone(folder: Path, target: str, *, marked: bool = True, fn_subset="minigame_move") -> None:
    """A clone folder as ``--bc`` writes it; ``marked=False``: as code before #722 wrote it."""
    params = {
        "hidden_sizes": [4],
        "bc_epochs": 1,
        "seed": 0,
        "screen_layers": ["a"],
        "bc_lstm_hidden_size": 4,
        "policy_params": {"fn_subset": fn_subset},
    }
    adapter = SC2BCAdapter()
    fit = adapter.fit_bc

    def fit_as_asked(*args, **kwargs):
        policy, loss = fit(*args, **kwargs)
        if not marked:
            policy.bc_clone = False
        return policy, loss

    dataset = {**_demos(), "episode_starts": np.array([0]), "episode_lengths": np.array([12])}
    with patch.object(adapter, "validate_replay_dir"), patch.object(adapter, "fit_bc", fit_as_asked):
        with patch.object(adapter, "build_dataset", return_value={"n_episodes": 1, "n_steps": 12}):
            with patch("framework.bc.load_dataset", return_value=dataset):
                bc_run(adapter, None, folder, obs_spec=SPEC, target=target, training_params=params)


def _make(policy_type: str, weights: str, wanted: dict):
    return _BY_TYPE[policy_type]._construct_or_resume(
        obs_spec=SPEC,
        head_names=_HEADS,
        discrete_actions=DISCRETE_ACTIONS,
        weights_file=weights,
        policy_params={**_SMALL, **wanted},
        re_initialize=False,
    )


def _warm_run(tmp_path: Path, name: str, policy_type: str, wanted: dict):
    """The policy a grid combo starts from, and its folder's weights file."""
    (tmp_path / name).mkdir()
    weights = str(tmp_path / name / "policy_weights.yaml")
    with _warm_started(_Spec(weights), str(tmp_path / "bc"), False) as spec:
        policy = _make(policy_type, spec.warm_start.weights_file, wanted)
        spec.warm_start.install()
    return policy, weights


def _network(policy) -> np.ndarray:
    champion = getattr(policy, "_champion", None)
    return (champion if champion is not None else policy).to_flat()


@pytest.mark.parametrize("marked", [True, False], ids=["new clone", "clone without the mark"])
@pytest.mark.parametrize("target", ["sc2_cmaes", "sc2_lstm", "sc2_cnn"])
def test_each_combo_of_a_warm_start_has_its_own_initial_sigma(tmp_path, target, marked):
    _write_clone(tmp_path / "bc", target, marked=marked)
    first, _ = _warm_run(tmp_path, "a", target, {"initial_sigma": 0.123})
    second, _ = _warm_run(tmp_path, "b", target, {"initial_sigma": 0.25})
    assert (first.sigma, second.sigma) == (0.123, 0.25)
    np.testing.assert_array_equal(_network(first), _network(second))
    # Installed but not yet trained: the combo starts again, with its own value.
    with _warm_started(_Spec(str(tmp_path / "a" / "policy_weights.yaml")), str(tmp_path / "bc"), False) as spec:
        assert spec.warm_start is not None


@pytest.mark.parametrize("target", ["sc2_cmaes", "sc2_lstm", "sc2_cnn"])
def test_a_run_after_main_py_bc_has_its_initial_sigma_and_then_keeps_its_own(tmp_path, target):
    _write_clone(tmp_path / "bc", target)
    weights = str(tmp_path / "bc" / "policy_weights.yaml")
    policy = _make(target, weights, {"initial_sigma": 0.123})
    assert policy.sigma == 0.123
    population = len(policy.sample_population())
    if hasattr(policy, "update_distribution"):
        policy.update_distribution([float(i) for i in range(population)])
    adapted = policy.sigma
    assert adapted != 0.123
    policy.save(weights)
    policy.save_trainer_state(str(tmp_path / "bc" / "trainer_state.npz"))
    assert _make(target, weights, {"initial_sigma": 0.5}).sigma == pytest.approx(adapted)


@pytest.mark.parametrize("marked", [True, False], ids=["new clone", "clone without the mark"])
def test_each_combo_of_a_warm_started_epsilon_greedy_has_its_own_epsilon(tmp_path, marked):
    _write_clone(tmp_path / "bc", "epsilon_greedy", marked=marked)
    first, weights = _warm_run(tmp_path, "a", "epsilon_greedy", {"epsilon": 0.33})
    second, _ = _warm_run(tmp_path, "b", "epsilon_greedy", {"epsilon": 0.5})
    assert (first.to_cfg()["epsilon"], second.to_cfg()["epsilon"]) == (0.33, 0.5)
    assert first.n_states_visited > 0  # the table is the clone's
    assert "bc_clone" not in first.to_cfg()
    first.on_episode_end()
    first.save(weights)
    # Saved by the run: its decayed epsilon is resumed, whatever is configured.
    assert _make("epsilon_greedy", weights, {"epsilon": 0.9}).to_cfg()["epsilon"] == first.to_cfg()["epsilon"]


@pytest.mark.parametrize("marked", [True, False], ids=["new clone", "clone without the mark"])
def test_a_warm_started_neural_net_has_the_runs_race(tmp_path, marked):
    _write_clone(tmp_path / "bc", "sc2_neural_net", marked=marked)
    policy, _ = _warm_run(tmp_path, "a", "sc2_neural_net", {"_agent_race": "terran"})
    assert policy.to_cfg()["race"] == "terran"
    assert "bc_clone" not in policy.to_cfg()


def test_a_warm_started_lstm_champion_has_the_runs_reset_on_episode(tmp_path):
    _write_clone(tmp_path / "bc", "sc2_lstm")
    policy, _ = _warm_run(tmp_path, "a", "sc2_lstm", {"reset_on_episode": False})
    assert policy._champion.to_cfg()["reset_on_episode"] is False


def _launch_on_own_folder(folder: Path, wanted: dict):
    """One grid launch with ``--bc-warmstart-dir`` naming the run's own folder."""
    weights = str(folder / "policy_weights.yaml")
    with _warm_started(_Spec(weights), str(folder), False) as spec:
        assert spec.warm_start is None  # resumed, nothing staged or marked
        return _make("sc2_lstm", weights, wanted), weights


def test_relaunching_on_the_runs_own_folder_keeps_the_adapted_step_size(tmp_path):
    run = tmp_path / "run"
    _write_clone(run, "sc2_lstm")  # the clone's own sigma is 0.03
    first, weights = _launch_on_own_folder(run, {"initial_sigma": 0.123})
    assert first.sigma == 0.123
    first.update_distribution([float(i) for i in range(len(first.sample_population()))])
    first.save(weights)
    first.save_trainer_state(str(run / "trainer_state.npz"))
    assert first.sigma not in (0.03, 0.123)
    second, _ = _launch_on_own_folder(run, {"initial_sigma": 0.123})
    assert second.sigma == pytest.approx(first.sigma)


def test_an_older_clone_in_the_runs_own_folder_keeps_its_sigma_and_says_so(tmp_path, caplog):
    """The documented exception: nothing tells it from a run's own files."""
    _write_clone(tmp_path / "run", "sc2_lstm", marked=False)
    policy, _ = _launch_on_own_folder(tmp_path / "run", {"initial_sigma": 0.123})
    assert policy.sigma == 0.03
    assert "run --bc again to use the configured value" in caplog.text


def test_the_other_clones_carry_no_setting(tmp_path):
    _write_clone(tmp_path / "bc", "ucb_q")
    policy, _ = _warm_run(tmp_path, "a", "ucb_q", {"c": 0.2, "alpha": 0.3})
    assert (policy.to_cfg()["c"], policy.to_cfg()["alpha"]) == (0.2, 0.3)
    shutil.rmtree(tmp_path / "bc")
    _write_clone(tmp_path / "bc", "sc2_genetic")
    genetic, _ = _warm_run(tmp_path, "b", "sc2_genetic", {"mutation_scale": 0.7})
    assert genetic.to_cfg()["mutation_scale"] == 0.7
    assert _warm_run(tmp_path, "c", "sc2_cmaes", {"initial_sigma": 0.123})[0].sigma == 0.123


# -- a clone has one observation (#722) --------------------------------------

_ARRAY_CLONES = ["sc2_reinforce", "sc2_neural_net", "sc2_neural_dqn", "sc2_lstm", "sc2_cmaes", "sc2_cnn"]


def _belief_grid(target: str, **changes) -> dict:
    training = {"policy_type": target, "bc_target": target, "screen_layers": ["a"], "enable_belief": [False, True]}
    if target == "sc2_cmaes":  # with the default fn_subset an sc2_cmaes combo loads the champion by name
        training["policy_params"] = {"fn_subset": "minigame_move"}
    return {**training, **changes}


@pytest.mark.parametrize("target", _ARRAY_CLONES)
def test_an_inline_bc_grid_over_enable_belief_is_refused_before_anything_is_written(tmp_path, monkeypatch, target):
    with pytest.raises(ValueError, match="another observation.*enable_belief=False"):
        _inline_bc(tmp_path, monkeypatch, _belief_grid(target))
    assert list(tmp_path.iterdir()) == []


def test_an_inline_sc2_genetic_clone_serves_both_values_of_enable_belief(tmp_path, monkeypatch):
    """Its weights are matched by feature name."""
    built = _inline_bc(tmp_path, monkeypatch, _belief_grid("sc2_genetic"))
    assert built["agent_race"] == "random"


@pytest.mark.parametrize(("value", "belief"), [([False], False), ([True], True), (False, False)])
def test_the_inline_clone_has_the_grids_enable_belief(tmp_path, monkeypatch, value, belief):
    monkeypatch.chdir(tmp_path)
    training = _belief_grid("sc2_reinforce", enable_belief=value, map_name="MoveToBeacon")
    with patch("games.sc2.replay_bc.run") as run:
        _run_inline_bc({"replay_dir": "replays"}, SC2Adapter(), "g", training, None, "sc2")
    assert run.call_args.args[2].dim == _get_obs_spec("MoveToBeacon", None, belief).dim


@pytest.mark.parametrize("target", _ARRAY_CLONES)
def test_a_grid_over_enable_belief_with_a_saved_clone_is_refused_before_anything_is_written(
    tmp_path, monkeypatch, target
):
    _write_clone(tmp_path / "bc", target)  # built without the belief features
    training = _belief_grid(
        target, map_name="MoveToBeacon", enable_belief=[True, False], n_sims=1, in_game_episode_s=1.0
    )
    training["policy_params"] = {"fn_subset": "minigame_move", "hidden_size": 4, "population_size": 4}
    (tmp_path / "grid.yaml").write_text(yaml.safe_dump({"base_name": "g", "game": "sc2", "training_params": training}))
    (tmp_path / "games").symlink_to(Path(__file__).resolve().parents[1] / "games")
    monkeypatch.chdir(tmp_path)
    argv = ["grid_search.py", "grid.yaml", "--no-interrupt", "--bc-warmstart-dir", str(tmp_path / "bc")]
    monkeypatch.setattr(sys, "argv", argv)

    def load_the_policy(game, config, **_):
        """What a run does with the clone before its first episode."""
        POLICY_REGISTRY[config.policy_type]._construct_or_resume(
            obs_spec=game.obs_spec,
            head_names=game.head_names,
            discrete_actions=game.discrete_actions,
            weights_file=game.warm_start.weights_file,
            policy_params={**config.policy_params, "_n_channels": 1},
            re_initialize=False,
        )
        raise AssertionError("the clone loaded")

    monkeypatch.setattr(grid_search, "train_rl", load_the_policy)
    before = sorted(tmp_path.rglob("*"))
    with pytest.raises(ValueError, match=f"built over {SPEC.dim} features.*\n.*enable_belief=True"):
        grid_search.main()
    assert sorted(tmp_path.rglob("*")) == before


@pytest.mark.parametrize(
    ("clone", "policy_type", "sweep"),
    [
        ("sc2_cmaes", "sc2_genetic", {"enable_belief": [False, True]}),
        ("sc2_cmaes", "sc2_genetic", {"map_name": ["MoveToBeacon", "Simple64"]}),
        ("sc2_cmaes", "sc2_cmaes", {"map_name": ["MoveToBeacon", "Simple64"]}),
        ("sc2_genetic", "sc2_cmaes", {"map_name": ["MoveToBeacon", "Simple64"]}),
    ],
)
def test_a_linear_clone_serves_the_combos_that_load_it_by_name(tmp_path, monkeypatch, clone, policy_type, sweep):
    _write_clone(tmp_path / "bc", clone, fn_subset=None)
    training = {"policy_type": policy_type, "map_name": "MoveToBeacon", "n_sims": 1, "in_game_episode_s": 1.0, **sweep}
    (tmp_path / "grid.yaml").write_text(yaml.safe_dump({"base_name": "g", "game": "sc2", "training_params": training}))
    (tmp_path / "games").symlink_to(Path(__file__).resolve().parents[1] / "games")
    monkeypatch.chdir(tmp_path)
    argv = ["grid_search.py", "grid.yaml", "--no-interrupt", "--bc-warmstart-dir", str(tmp_path / "bc")]
    monkeypatch.setattr(sys, "argv", argv)

    class Accepted(Exception):
        pass

    def reached_the_runs(*args, **kwargs):
        raise Accepted

    monkeypatch.setattr(grid_search, "_run_local", reached_the_runs)
    with pytest.raises(Accepted):
        grid_search.main()

    # The inline check allows the same grid, and every combo loads the clone.
    _check_bc_observations(SPEC, clone, [{**training, **{k: v}} for k in sweep for v in sweep[k]], None)
    for value in next(iter(sweep.values())):
        combo = {**training, **{next(iter(sweep)): value}}
        spec = _get_obs_spec(combo["map_name"], None, combo.get("enable_belief", False) is True)
        if spec.dim > 100 and policy_type == "sc2_cmaes":
            continue  # full covariance over the belief features does not fit in memory
        policy = _BY_TYPE[policy_type]._construct_or_resume(
            obs_spec=spec,
            head_names=_HEADS,
            discrete_actions=DISCRETE_ACTIONS,
            weights_file=str(tmp_path / "bc" / "policy_weights.yaml"),
            policy_params={"population_size": 4},
            re_initialize=False,
        )
        weights = policy._champion._fn_weights
        assert weights.shape[1] == spec.dim and weights[:, : SPEC.dim].any()


def test_an_sc2_cmaes_clone_with_an_fn_subset_cannot_serve_sc2_cmaes_on_another_map(tmp_path):
    _write_clone(tmp_path / "bc", "sc2_cmaes")
    training = {"policy_type": "sc2_cmaes", "map_name": "Simple64", "policy_params": {"fn_subset": "minigame_move"}}
    with pytest.raises(ValueError, match="built over"):
        _check_bc_clone_observations(str(tmp_path / "bc"), [("a", training)], None)
    with pytest.raises(ValueError, match="does not fit the configured fn_subset"):
        _BY_TYPE["sc2_cmaes"]._construct_or_resume(
            obs_spec=_get_obs_spec("Simple64", None, False),
            head_names=_HEADS,
            discrete_actions=DISCRETE_ACTIONS,
            weights_file=str(tmp_path / "bc" / "policy_weights.yaml"),
            policy_params={"fn_subset": "minigame_move", "population_size": 4},
            re_initialize=False,
        )


@pytest.mark.parametrize(
    ("target", "key"),
    [
        ("sc2_cmaes", "initial_sigma"),
        ("sc2_lstm", "initial_sigma"),
        ("sc2_cnn", "initial_sigma"),
        ("epsilon_greedy", "epsilon"),
    ],
)
def test_main_py_warns_when_an_older_clones_setting_is_used(tmp_path, caplog, target, key):
    _write_clone(tmp_path / "old", target, marked=False)
    _write_clone(tmp_path / "new", target)
    warning = "run --bc again to use the configured value"
    _make(target, str(tmp_path / "new" / "policy_weights.yaml"), {key: 0.123})
    built_with = {"sc2_cmaes": 0.5, "sc2_lstm": 0.03, "sc2_cnn": 0.01, "epsilon_greedy": 1.0}[target]
    _make(target, str(tmp_path / "old" / "policy_weights.yaml"), {key: built_with})  # nothing is ignored
    assert warning not in caplog.text
    _make(target, str(tmp_path / "old" / "policy_weights.yaml"), {key: 0.123})
    assert warning in caplog.text


def test_the_observation_check_allows_what_loads(tmp_path):
    combos = [("a", {"policy_type": "sc2_reinforce"}), ("b", {"policy_type": "sc2_reinforce", "enable_belief": False})]
    _write_clone(tmp_path / "bc", "sc2_reinforce")
    _check_bc_clone_observations(str(tmp_path / "bc"), combos, None)
    shutil.rmtree(tmp_path / "bc")
    _write_clone(tmp_path / "bc", "sc2_genetic")
    both = [("a", {"policy_type": "sc2_genetic", "enable_belief": True})]
    _check_bc_clone_observations(str(tmp_path / "bc"), both, None)


# -- a grid folder with an sc2_cnn champion ----------------------------------


def test_a_grid_leaves_a_cnn_folder_it_refuses_as_it_was(tmp_path):
    adapter = SC2Adapter()
    adapter.experiment_dir = lambda *_: str(tmp_path / "run")
    training = {
        "policy_type": "sc2_cnn",
        "map_name": "MoveToBeacon",
        "screen_layers": ["a", "b"],
        "in_game_episode_s": 1.0,  # the setup builds the game spec once a model is saved
    }
    folder, weights, _ = _setup_experiment_dir(adapter, "g", training, {}, None)
    policy = SC2CNNEvolutionPolicy(2, SPEC, population_size=4, seed=0)
    policy.update_distribution([float(i) for i in range(len(policy.sample_population()))])
    policy.save(weights)
    policy.save_trainer_state(str(Path(folder) / "trainer_state.npz"))

    def contents() -> dict:
        return {path.name: path.read_bytes() for path in Path(folder).iterdir()}

    before = contents()
    for change in ({"screen_layers": ["a", "b", "c"]}, {"obs_spec_preset": "ladder"}):
        with pytest.raises(ValueError, match="--re-initialize"):
            _setup_experiment_dir(adapter, "g", {**training, **change}, {"score_weight": 2.0}, None)
        assert contents() == before
    _setup_experiment_dir(adapter, "g", training, {}, None)


# -- the spatial head --------------------------------------------------------


def test_the_screen_points_keep_their_order():
    """Saved 65-output champions name a click by its index."""
    grid = [((x + 0.5) / 8, (y + 0.5) / 8) for y in range(8) for x in range(8)]
    assert [(0.5, 0.5), *grid] == _GRID_XY


def test_a_champion_with_the_old_head_keeps_the_race_mask(tmp_path):
    flat = SC2CNNModel(1, SPEC, seed=0, grid_xy=_ROW_XY).to_flat()
    np.savez(tmp_path / "policy_weights.npz", flat=flat, n_channels=1, obs_dim=SPEC.dim, flat_dim=len(flat))
    policy = SC2CNNEvolutionPolicy._construct_or_resume(
        obs_spec=SPEC,
        head_names=_HEADS,
        discrete_actions=DISCRETE_ACTIONS,
        weights_file=str(tmp_path / "policy_weights.yaml"),
        policy_params={"_n_channels": 1, "population_size": 4, "_agent_race": "terran"},
        re_initialize=False,
    )
    assert policy._champion._race_fn_ids == fn_ids_for_race("terran")
