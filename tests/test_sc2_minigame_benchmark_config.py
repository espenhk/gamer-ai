"""Static checks for games/sc2/config/gs_minigame_benchmark.yaml (issue #486).

No SC2 binary is needed: the grid is only expanded, never run.
"""

import dataclasses
import os

import yaml

import grid_search
from games.sc2.reward import SC2RewardConfig

_CONFIG_DIR = os.path.join(os.path.dirname(__file__), "..", "games", "sc2", "config")
_GRID = os.path.join(_CONFIG_DIR, "gs_minigame_benchmark.yaml")
_NON_WEIGHT_SUFFIXES = ("threshold", "steps", "size")


def _load():
    return grid_search._load_grid_config(_GRID)


def _expanded():
    _, _, _, training, reward, _, _ = _load()
    key, maps = grid_search._extract_map_axis(training)
    assert key == "map_name"
    out = []
    for m in maps:
        t = dict(training)
        t[key] = m
        combos, _ = grid_search._expand_grid(t, reward)
        out.extend(combos)
    return maps, out


def test_expands_to_16_combos_per_map():
    maps, combos = _expanded()
    assert maps == ["MoveToBeacon", "CollectMineralShards"]
    assert len(combos) == 32


def test_elite_k_always_below_population_size():
    _, combos = _expanded()
    for c in combos:
        pp = grid_search._build_policy_params(c["training_params"])
        assert pp["elite_k"] < pp["population_size"]


def test_every_run_has_thousands_of_episodes():
    _, combos = _expanded()
    budgets = []
    for c in combos:
        t = c["training_params"]
        pp = grid_search._build_policy_params(t)
        budgets.append(t["n_sims"] * pp["population_size"] * pp["eval_episodes"])
    assert min(budgets) >= 2000
    assert sum(budgets) == 144_000


def test_merged_reward_is_raw_score_only():
    _, combos = _expanded()
    with open(os.path.join(_CONFIG_DIR, "reward_config.yaml")) as f:
        master = yaml.safe_load(f)
    for c in combos:
        merged = dict(master)
        merged.update(c["reward_params"])
        cfg = SC2RewardConfig(**merged)
        nonzero = {
            f.name: getattr(cfg, f.name)
            for f in dataclasses.fields(cfg)
            if isinstance(getattr(cfg, f.name), float)
            and getattr(cfg, f.name) != 0.0
            and not f.name.endswith(_NON_WEIGHT_SUFFIXES)
        }
        assert nonzero == {"score_weight": 1.0}
