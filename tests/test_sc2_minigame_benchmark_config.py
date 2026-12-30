"""Static checks for games/sc2/config/gs_minigame_benchmark.yaml (issue #486).

No SC2 binary is needed: the grid is only expanded, never run.
"""

import dataclasses
import os

import pytest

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


class _Adapter:
    """Minimal stand-in so the real grid_search._setup_experiment_dir can run."""

    config_dir = _CONFIG_DIR

    def __init__(self, root):
        self._root = root

    def experiment_dir(self, name, t, track_override):
        return os.path.join(self._root, name)

    def decorate_reward_cfg(self, reward_cfg, t, track_override):
        pass


def test_merged_reward_is_raw_score_only(tmp_path):
    _, combos = _expanded()
    adapter = _Adapter(str(tmp_path))
    for i, c in enumerate(combos):
        _, _, reward_file = grid_search._setup_experiment_dir(
            adapter, f"bench__{i}", c["training_params"], c["reward_params"], None
        )
        cfg = SC2RewardConfig.from_yaml(reward_file)
        nonzero = {
            f.name: getattr(cfg, f.name)
            for f in dataclasses.fields(cfg)
            if isinstance(getattr(cfg, f.name), float)
            and getattr(cfg, f.name) != 0.0
            and not f.name.endswith(_NON_WEIGHT_SUFFIXES)
        }
        assert nonzero == {"score_weight": 1.0}


def test_cmaes_grid_matches_genetic_reward_and_cap():
    cmaes = os.path.join(_CONFIG_DIR, "gs_minigame_benchmark_cmaes.yaml")
    _, _, _, training, reward, _, _ = grid_search._load_grid_config(cmaes)
    _, _, _, _, genetic_reward, _, _ = _load()
    assert reward == genetic_reward
    assert training["map_name"] == ["MoveToBeacon", "CollectMineralShards"]
    assert training["policy_type"] == "sc2_cmaes"
    assert training["in_game_episode_s"] * 0.25 >= 120.0
    budgets = [training["n_sims"] * p * training["eval_episodes"] for p in training["population_size"]]
    assert min(budgets) >= 2000


@pytest.mark.parametrize("name", ["genetic_mtb", "genetic_cms", "cmaes_mtb", "cmaes_cms"])
def test_long_run_configs_are_single_combo(name):
    path = os.path.join(_CONFIG_DIR, f"long_{name}.yaml")
    base_name, _, _, training, reward, _, _ = grid_search._load_grid_config(path)
    _, _, _, _, grid_reward, _, _ = _load()
    combos, _ = grid_search._expand_grid(training, reward)
    assert len(combos) == 1
    assert base_name == f"long_{name}"
    mtb = name.endswith("_mtb")
    # MoveToBeacon runs add the distance term and shared episode seeds (issue #583).
    assert reward == ({**grid_reward, "beacon_distance_weight": 1.0} if mtb else grid_reward)
    assert training.get("common_episode_seeds", False) is mtb
    assert training["policy_type"] == f"sc2_{name.split('_')[0]}"
    assert training["map_name"] == {"mtb": "MoveToBeacon", "cms": "CollectMineralShards"}[name.split("_")[1]]


def test_episode_cap_is_a_loose_wall_clock_cap():
    _, _, _, training, _, _, _ = _load()
    # SC2Env truncates on wall-clock; 25% of the cap must stay >= 120 s.
    assert training["in_game_episode_s"] * 0.25 >= 120.0
