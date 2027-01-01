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
from games.sc2.bc_adapter import SC2BCAdapter
from games.sc2.cnn_policy import _GRID_XY, _ROW_XY, SC2CNNEvolutionPolicy, SC2CNNModel
from games.sc2.obs_spec import SC2_MINIGAME_OBS_SPEC as SPEC
from games.sc2.play import _run_episode
from games.sc2.sc2_policies import (
    N_FUNCTION_IDS,
    SC2LSTMEvolutionPolicy,
    SC2LSTMPolicy,
    SC2MultiHeadLinearPolicy,
)
from grid_search import (
    _inline_clone_settings,
    _load_grid_config,
    _run_inline_bc,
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
