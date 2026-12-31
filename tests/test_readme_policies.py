"""Every policy a game README lists as supported can be constructed for that game."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import yaml

from framework.game_adapter import GAME_ADAPTERS
from framework.training import _make_policy
from grid_search import _build_policy_params, _expand_grid, _load_grid_config

_ROOT = Path(__file__).resolve().parents[1]

# README directory -> --game name, where they differ.
_GAME_NAMES = {"assetto_corsa": "assetto"}


def listed_policies(game_dir: str) -> list[str]:
    """``policy_type`` values in the first table under ``## Supported policies``.

    Rows that say the policy does not work ("gated off", "n/a", "✗") are left out.
    """
    text = (_ROOT / "games" / game_dir / "README.md").read_text(encoding="utf-8")
    section = re.search(r"^## Supported policies\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    assert section, f"games/{game_dir}/README.md has no '## Supported policies' section"
    table = re.search(r"(?:^\|.*\n)+", section.group(1), re.MULTILINE)
    assert table, f"games/{game_dir}/README.md lists no policy table"
    found: list[str] = []
    for row in table.group(0).splitlines()[2:]:
        if any(mark in row for mark in ("gated off", "n/a", "✗")):
            continue
        found += re.findall(r"`([a-z0-9_]+)`", row.split("|")[1])
    assert found, f"games/{game_dir}/README.md: no policy_type read from the table"
    return found


def build_game_spec(game: str, tmp_path: Path, policy_type: str):
    """The adapter's GameSpec for the master config with *policy_type*; no env is built."""
    adapter = GAME_ADAPTERS[game]()
    with open(_ROOT / adapter.config_dir / "training_params.yaml") as f:
        params = yaml.safe_load(f)
    params["policy_type"] = policy_type
    params["policy_params"] = {}
    if policy_type == "sc2_cnn":
        params["screen_layers"] = ["player_relative"]
    # Two adapters ask their engine package for something while building the
    # spec: gym_mujoco checks that it is installed, vizdoom reads the scenario's
    # buttons and variables (stubbed with those of ``basic``).  Neither starts it.
    basic = (["move_left", "move_right", "attack"], ["ammo2"])
    with (
        mock.patch("games.gym_mujoco.env.check_dependencies"),
        mock.patch("games.vizdoom.adapter.scenario_info", return_value=basic),
    ):
        spec = adapter.build_game_spec(
            "readme_check",
            str(tmp_path),
            str(tmp_path / "policy_weights.yaml"),
            str(tmp_path / "reward_config.yaml"),
            params,
            None,
        )
    return spec, params


def construct(spec, params: dict, policy_type: str):
    return _make_policy(
        policy_type,
        obs_spec=spec.obs_spec,
        head_names=spec.head_names,
        discrete_actions=spec.discrete_actions,
        weights_file=spec.weights_file,
        policy_params=params["policy_params"],
        re_initialize=False,
        game_name=spec.game_name,
    )


_GAME_DIRS = sorted({d.parent.name for d in (_ROOT / "games").glob("*/adapter.py")} - {"_template"})
_SB3_POLICIES = frozenset({"ppo", "a2c", "sac", "td3", "qr_dqn", "recurrent_ppo"})
_CNN_POLICIES = frozenset({"cnn", "cnn_discrete", "sc2_cnn"})


def test_every_game_is_covered():
    assert sorted(_GAME_NAMES.get(d, d) for d in _GAME_DIRS) == sorted(GAME_ADAPTERS)


@pytest.mark.parametrize(("game_dir", "policy_type"), [(g, p) for g in _GAME_DIRS for p in listed_policies(g)])
def test_listed_policy_can_be_constructed(game_dir, policy_type, tmp_path):
    """Construct the policy, and where it can act untrained, take one action.

    The action must have at least one value per head of the game's action spec.
    """
    if policy_type in _SB3_POLICIES:
        pytest.importorskip("stable_baselines3")
        pytest.importorskip("sb3_contrib")
    game = _GAME_NAMES.get(game_dir, game_dir)
    spec, params = build_game_spec(game, tmp_path, policy_type)
    policy = construct(spec, params, policy_type)
    if policy_type in _SB3_POLICIES:
        return  # an SB3 policy has no model until the SB3 loop builds it from the env
    obs = np.zeros(spec.obs_spec.dim, dtype=np.float32)
    if policy_type in _CNN_POLICIES:
        channels = params["policy_params"]["_n_channels"]
        obs = {"flat": obs, "spatial": np.zeros((channels, 64, 64), dtype=np.float32)}
    individual = policy.sample_population()[0] if hasattr(policy, "sample_population") else policy
    assert np.asarray(individual(obs)).size >= len(spec.head_names)


@pytest.mark.parametrize("game_dir", _GAME_DIRS)
def test_adapter_alone_registers_the_listed_policies(game_dir, tmp_path):
    """In a fresh interpreter, so that no other test's import can register them."""
    code = (
        "import sys, pathlib; sys.path[:0] = ['tests', '.']\n"
        "import test_readme_policies as t\n"
        "from framework.policies import POLICY_REGISTRY\n"
        "listed = t.listed_policies(sys.argv[3])\n"
        "t.build_game_spec(sys.argv[1], pathlib.Path(sys.argv[2]), listed[0])\n"
        "print(*sorted(set(listed) - set(POLICY_REGISTRY)))"
    )
    game = _GAME_NAMES.get(game_dir, game_dir)
    result = subprocess.run(
        [sys.executable, "-c", code, game, str(tmp_path), game_dir],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.split() == []


@pytest.mark.parametrize("module", ["policies", "cmaes", "dqn", "lstm", "reinforce", "training"])
def test_shared_policies_register_whichever_module_is_imported_first(module):
    """framework.policies and the algorithm modules import each other."""
    code = (
        f"import framework.{module}\n"
        "from framework.policies import POLICY_REGISTRY as R\n"
        "print(*sorted({'cmaes', 'neural_dqn', 'reinforce', 'lstm'} - set(R)))"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=_ROOT, capture_output=True, text=True, check=True)
    assert result.stdout.split() == []


def test_rocket_league_rejects_the_three_output_lstm(tmp_path):
    spec, params = build_game_spec("rocket_league", tmp_path, "lstm")
    with pytest.raises(ValueError, match="not compatible with game='rocket_league'"):
        construct(spec, params, "lstm")


def test_car_racing_cmaes_grid_config_builds_its_policy(tmp_path):
    combos, _ = _expand_grid(*_load_grid_config(str(_ROOT / "games/car_racing/config/gs_cmaes.yaml"))[3:5])
    assert len(combos) == 1
    training = combos[0]["training_params"]
    spec, _ = build_game_spec("car_racing", tmp_path, "cmaes")
    policy = _make_policy(
        "cmaes",
        obs_spec=spec.obs_spec,
        head_names=spec.head_names,
        discrete_actions=spec.discrete_actions,
        weights_file=spec.weights_file,
        policy_params=_build_policy_params(training),
        re_initialize=False,
        game_name=spec.game_name,
    )
    assert len(policy._mean) == 3 * (18 + 1)
    assert policy.population_size == 32
