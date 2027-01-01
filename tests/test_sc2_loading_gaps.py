"""SC2 --play and behaviour-cloning gaps (issue #694).  Neither PySC2 nor StarCraft II is needed."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import yaml

from games.sc2.actions import DISCRETE_ACTIONS, fn_ids_for_race
from games.sc2.adapter import SC2Adapter
from games.sc2.bc_adapter import SC2BCAdapter, spatial_channels
from games.sc2.cnn_policy import _GRID_XY, _ROW_XY, SC2CNNEvolutionPolicy, SC2CNNModel
from games.sc2.obs_spec import SC2_MINIGAME_OBS_SPEC as SPEC
from games.sc2.play import _run_episode
from games.sc2.sc2_policies import (
    N_FUNCTION_IDS,
    SC2LSTMEvolutionPolicy,
    SC2LSTMPolicy,
    SC2MultiHeadLinearPolicy,
    SC2NeuralDQNPolicy,
    SC2REINFORCEPolicy,
)
from grid_search import (
    _copy_bc_weights,
    _inline_clone_settings,
    _load_grid_config,
    _run_inline_bc,
    _setup_experiment_dir,
    _validate_bc_warmstart_combos,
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


@pytest.mark.parametrize("target", sorted(_RUNS))
@pytest.mark.parametrize("marked", [True, False], ids=["new clone", "clone without the mark"])
def test_a_warm_started_run_has_its_own_hyperparameters(tmp_path, target, marked):
    cls, wanted = _RUNS[target]
    params = {"hidden_sizes": [4], "bc_epochs": 1, "seed": 0}
    clone, _ = SC2BCAdapter().fit_bc(_demos(), SPEC, target=target, training_params=params)
    if not marked:
        clone.bc_clone = False
    bc_dir, run_dir = tmp_path / "bc", tmp_path / "run"
    bc_dir.mkdir()
    run_dir.mkdir()
    clone.save(str(bc_dir / "policy_weights.yaml"))
    clone.save_trainer_state(str(bc_dir / "trainer_state.npz"))
    (bc_dir / "bc_summary.json").write_text(f'{{"bc_target": "{target}"}}')
    _copy_bc_weights(str(bc_dir), str(run_dir))

    def resume() -> object:
        return cls._construct_or_resume(
            obs_spec=SPEC,
            head_names=_HEADS,
            discrete_actions=DISCRETE_ACTIONS,
            weights_file=str(run_dir / "policy_weights.yaml"),
            policy_params={**wanted, "hidden_sizes": [64], "_agent_race": "terran"},
            re_initialize=False,
        )

    policy = resume()
    cfg, cloned = policy.to_cfg(), clone.to_cfg()
    assert {key: cfg[key] for key in wanted} == wanted
    assert cfg["race"] == "terran"
    assert "bc_clone" not in cfg
    weights = "online_weights" if target == "sc2_neural_dqn" else "trunk_weights"
    assert cfg["hidden_sizes"] == [4]
    assert cfg[weights] == cloned[weights]
    if target == "sc2_neural_dqn":
        assert cfg["epsilon"] == pytest.approx(0.7)
        assert len(policy._replay) == 7  # the newest demonstrations that fit
    # Once the run has saved its own file, that file is resumed as before.
    policy.save(str(run_dir / "policy_weights.yaml"))
    assert resume().to_cfg()["learning_rate"] == 0.05


def test_the_dqn_clone_fills_the_runs_replay_buffer():
    params = {"policy_params": {"replay_buffer_size": 5, "hidden_sizes": [4]}}
    policy, fill = SC2BCAdapter().fit_bc(_demos(), SPEC, target="sc2_neural_dqn", training_params=params)
    assert (len(policy._replay), fill) == (5, 1.0)


# -- a grid folder with an sc2_cnn champion ----------------------------------


def test_a_grid_leaves_a_cnn_folder_it_refuses_as_it_was(tmp_path):
    adapter = SC2Adapter()
    adapter.experiment_dir = lambda *_: str(tmp_path / "run")
    training = {"policy_type": "sc2_cnn", "map_name": "MoveToBeacon", "screen_layers": ["a", "b"]}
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
