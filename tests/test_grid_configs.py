"""Every shipped grid-search config builds its policy for every combination, without starting a game.

Each combination goes through ``grid_search._run_local`` and ``train_rl`` as a real
run would; only the environment is replaced, and the run stops once the policy exists.
Populations are capped at ``_MAX_POPULATION``: the members are alike, and building
a hundred of the largest SC2 ones takes minutes.  So whether a config fits in
memory at its real population size is not checked here.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from unittest import mock

import pytest
import yaml

from framework.game_adapter import GAME_ADAPTERS
from framework.training import _make_policy
from grid_search import (
    _expand_grid,
    _extract_map_axis,
    _load_grid_config,
    _make_experiment_name,
    _run_local,
    _split_grid_run_name,
)

_ROOT = Path(__file__).resolve().parents[1]
_MAX_POPULATION = 6
_SB3_POLICIES = frozenset({"ppo", "a2c", "sac", "td3", "qr_dqn", "recurrent_ppo"})


def _is_grid_config(path: Path) -> bool:
    if path.parts[-3] == "_template":  # placeholders such as ``game: <name>``
        return False
    if path.name.startswith(("gs", "grid_search")):
        return True
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    return isinstance(cfg, dict) and "base_name" in cfg


_CONFIGS = sorted(
    p.relative_to(_ROOT).as_posix() for p in (_ROOT / "games").glob("*/config/*.yaml") if _is_grid_config(p)
)


class _Built(Exception):
    """The policy exists: stop before anything is trained."""


class _ColdStart(Exception):
    """A first hill_climbing run, which probes the game before it builds a policy."""


def _build_then_stop(*args, **kwargs):
    _make_policy(*args, **kwargs)
    raise _Built


def _cap_population(combo: dict) -> None:
    training = combo["training_params"]
    for params in (training, training.get("policy_params") or {}):
        if "population_size" in params:
            params["population_size"] = min(params["population_size"], _MAX_POPULATION)


def _run_until_policy_is_built(adapter, combo: dict, name: str, track: str | None) -> None:
    def run() -> None:
        _run_local(adapter, [combo], [name], track, no_interrupt=True, re_initialize=False)

    try:
        run()
    except _Built:
        return
    except _ColdStart:
        # Run again as a resumed experiment, which builds the policy through the factory.
        base_name, suffix = _split_grid_run_name(name)
        (Path(adapter.experiment_dir(base_name), suffix or "") / "policy_weights.yaml").write_text("{}\n")
        with pytest.raises(_Built):
            run()
        return
    pytest.fail(f"{name}: the run ended without building a policy")


def test_grid_configs_are_found():
    assert {Path(c).parts[1] for c in _CONFIGS} >= {"car_racing", "rocket_league", "sc2", "tmnf"}


@pytest.mark.parametrize("config", _CONFIGS)
def test_every_combination_builds_its_policy(config, tmp_path, monkeypatch):
    monkeypatch.chdir(_ROOT)  # adapter.config_dir is relative to the repository root
    base_name, game, track, training_spec, reward_spec, _, _ = _load_grid_config(config)
    adapter = GAME_ADAPTERS[game]()
    assert adapter.config_dir == Path(config).parent.as_posix(), f"{config}: 'game:' names another game"
    adapter.experiment_dir = lambda base, *_: str(tmp_path / base)
    build_game_spec = adapter.build_game_spec
    adapter.build_game_spec = lambda *args: dataclasses.replace(build_game_spec(*args), make_env_fn=lambda: None)

    map_key, map_values = _extract_map_axis(training_spec)
    specs = [training_spec] if map_key is None else [{**training_spec, map_key: v} for v in map_values]
    # Two adapters ask their engine package for something while building the spec.
    basic = (["move_left", "move_right", "attack"], ["ammo2"])
    with (
        mock.patch("games.gym_mujoco.env.check_dependencies"),
        mock.patch("games.vizdoom.adapter.scenario_info", return_value=basic),
        mock.patch("framework.training._make_policy", _build_then_stop),
        mock.patch("framework.training._run_probes", side_effect=_ColdStart),
    ):
        for spec in specs:
            combos, varied_keys = _expand_grid(spec, reward_spec)
            if any(c["training_params"].get("policy_type") in _SB3_POLICIES for c in combos):
                pytest.importorskip("stable_baselines3")
                pytest.importorskip("sb3_contrib")
            for i, combo in enumerate(combos):
                name = _make_experiment_name(base_name, combo.get("_flat", {}), varied_keys)
                if map_key is not None:
                    name = f"{name}__{spec[map_key]}"
                _cap_population(combo)
                _run_until_policy_is_built(adapter, combo, name, track)
