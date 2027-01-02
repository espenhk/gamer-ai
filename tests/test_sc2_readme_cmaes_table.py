"""The weight counts and memory figures of games/sc2/README.md match the code (issues #695, #692).

Nothing here builds a full-covariance CMA-ES distribution above 3,000 weights: its
memory is computed from the weight count and the framework's estimate.
"""

from __future__ import annotations

import re
import tracemalloc
from pathlib import Path

import pytest

from framework.cmaes import _full_covariance_bytes
from framework.experiment import build_policy_params
from games.sc2.actions import DISCRETE_ACTIONS, FN_SUBSET_PRESETS, resolve_fn_subset
from games.sc2.adapter import _get_obs_spec
from games.sc2.cnn_policy import _N_SPATIAL_CELLS, SC2CNNModel
from games.sc2.obs_spec import _PRESETS
from games.sc2.per_unit import POLICY_ORDERS, SC2PerUnitPolicy, is_per_unit_spec
from games.sc2.sc2_policies import (
    SC2CMAESPolicy,
    SC2LSTMPolicy,
    SC2MultiHeadLinearPolicy,
    SC2NeuralDQNPolicy,
    SC2NeuralNetPolicy,
    SC2REINFORCEPolicy,
)
from grid_search import _expand_grid, _extract_map_axis, _load_grid_config

_SC2 = Path(__file__).resolve().parents[1] / "games" / "sc2"
_README = _SC2 / "README.md"
_CONFIG_DIR = _SC2 / "config"
_SUBSETS = ["all", *FN_SUBSET_PRESETS]
# The tables' columns are function subsets and the other policy types; per_unit
# takes neither, and its figures are a sentence of their own.
_TABLE_PRESETS = [name for name, spec in _PRESETS.items() if not is_per_unit_spec(spec)]


def _size(n_bytes: int) -> str:
    for unit, scale in (("TiB", 2**40), ("GiB", 2**30), ("MiB", 2**20)):
        if n_bytes >= scale:
            value = n_bytes / scale
            return f"{value:,.0f} {unit}" if value >= 10 else f"{value:.1f} {unit}"
    return "<1 MiB"


def _cell(preset: str, belief: bool, subset: str) -> str:
    spec = _get_obs_spec("DefeatRoaches", preset, belief)
    try:
        n = len(SC2MultiHeadLinearPolicy(spec, fn_ids=resolve_fn_subset(subset)).to_flat())
    except ValueError:  # the subset needs inputs this preset does not have
        return "—"
    return f"{n:,} / {_size(_full_covariance_bytes(n))}"


def _table() -> str:
    header = ["`obs_spec_preset`", "Belief", "Inputs", *(f"`{s}`" for s in _SUBSETS)]
    rows = [header, ["---", "---", "---:", *["---:"] * len(_SUBSETS)]]
    for belief in (False, True):
        for preset in _TABLE_PRESETS:
            dim = _get_obs_spec("DefeatRoaches", preset, belief).dim
            rows.append(
                [f"`{preset}`", "on" if belief else "off", f"{dim:,}", *(_cell(preset, belief, s) for s in _SUBSETS)]
            )
    return "".join(f"| {' | '.join(row)} |\n" for row in rows)


def _weights(*arrays) -> int:
    return sum(a.size for a in arrays)


def _reinforce(spec) -> int:
    p = SC2REINFORCEPolicy(spec, hidden_sizes=[128, 64], seed=0)
    return _weights(*p._trunk_w, *p._trunk_b, p._fn_w, p._fn_b, p._sp_w, p._sp_b)


def _neural_net(spec) -> int:
    p = SC2NeuralNetPolicy(spec, hidden_sizes=[16, 16])
    return _weights(*p._weights, *p._biases)


def _neural_dqn(spec) -> int:
    # One replay slot: the default buffer of the largest preset is over 1 GB.
    p = SC2NeuralDQNPolicy(spec, replay_buffer_size=1)
    return _weights(*p._online["weights"], *p._online["biases"])


def _lstm(hidden_size):
    return lambda spec: SC2LSTMPolicy(spec, hidden_size=hidden_size, seed=0).flat_dim


def _cnn(spec, channels: int = 2) -> int:
    return SC2CNNModel(channels, spec, seed=0).flat_dim


_POLICIES = {
    "`sc2_reinforce`": _reinforce,
    "`sc2_neural_net`": _neural_net,
    "`sc2_neural_dqn`": _neural_dqn,
    "`sc2_lstm` 16": _lstm(16),
    "`sc2_lstm` 64": _lstm(64),
    "`sc2_lstm` 128": _lstm(128),
    "`sc2_cnn`": _cnn,
}


def _spec(preset: str, belief: bool = False):
    return _get_obs_spec("DefeatRoaches", preset, belief)


def _policy_table() -> str:
    header = ["`obs_spec_preset`", "Belief", "Inputs", *_POLICIES]
    rows = [header, ["---", "---", "---:", *["---:"] * len(_POLICIES)]]
    for belief in (False, True):
        for preset in _TABLE_PRESETS:
            spec = _spec(preset, belief)
            counts = [f"{count(spec):,}" for count in _POLICIES.values()]
            rows.append([f"`{preset}`", "on" if belief else "off", f"{spec.dim:,}", *counts])
    return "".join(f"| {' | '.join(row)} |\n" for row in rows)


def _linear(preset: str, subset, belief: bool = False) -> int:
    policy = SC2MultiHeadLinearPolicy(_spec(preset, belief), fn_ids=resolve_fn_subset(subset))
    return len(policy.to_flat())


def _rows(subset) -> int:
    """Weight rows of a linear policy: one per function plus the x and y heads."""
    return len(resolve_fn_subset(subset)) + 2


def _per_unit_figure() -> str:
    spec = _spec("per_unit")
    n = len(SC2PerUnitPolicy(spec).to_flat())
    return (
        f"`per_unit` is in neither table: it has {len(POLICY_ORDERS)} orders instead of functions, so "
        f"{len(POLICY_ORDERS)} x {spec.dim} = {n} weights\n"
        f"(full covariance {_size(_full_covariance_bytes(n))}), with `sc2_genetic` and `sc2_cmaes` only."
    )


def _figures() -> list[str]:
    """Every sentence or table row of the README that quotes a weight count or a memory figure."""
    minigame = _spec("minigame").dim
    move, move_all = _linear("move_attack", "minigame_move"), _linear("move_attack", "all")
    split = _linear("move_attack_split", "minigame_split")
    targets = _linear("move_attack_targets", "minigame_targets")
    spread = _linear("move_attack_spread", "minigame_spread")
    linear, linear_move = _linear("minigame", "all"), _linear("minigame", "minigame_move")
    marines = _linear("move_attack_split", ["no_op", "select_army", "Move_screen", "select_slot_0", "select_slot_1"])
    # trainer_state.npz holds the upper triangle of the float64 covariance.
    state_mib = linear * (linear + 1) // 2 * 8 / 2**20
    cnn_head = _N_SPATIAL_CELLS * 257
    split_on_split = _rows("minigame_split") * _spec("move_attack_split").dim
    targets_on_split = _rows("minigame_targets") * _spec("move_attack_split").dim
    return [
        _per_unit_figure(),
        f"needs about {_size(_full_covariance_bytes(move))} at {move:,} weights and "
        f"{_size(_full_covariance_bytes(move_all))} at {move_all:,}",
        f"= {split:,} weights, against {move:,} for `move_attack`",
        f"a {split:,}² covariance matrix (about {_size(_full_covariance_bytes(split))} at its peak)",
        f"select_slot_1]` = {marines}.",
        f"| `minigame_split` (slots only) | {_rows('minigame_split') - 2} | {split_on_split:,} | "
        f"{_linear('move_attack_targets', 'minigame_split'):,} |",
        f"| `minigame_targets` | {_rows('minigame_targets') - 2} | {targets_on_split:,} | {targets:,} |",
        f"3 functions and {spread} weights under\n`sc2_cmaes`, against {targets:,} for `minigame_targets`",
        f"| unset or `all` (default) | all {_rows('all') - 2} | {linear:,} |",
        f"on `CollectMineralShards`) | {linear_move} |",
        f"| (k + 2) × {minigame} |",
        f"{linear:,} for minigames; with `fn_subset: minigame_move`, {linear_move}.",
        f"about {state_mib:.0f} MiB on a minigame with all functions",
        f"CONV2 (weights + biases) : 64 × 32 × 9 + 64    = {64 * 32 * 9 + 64:,}",
        f"fn_head                  : 116 × 256 + 116       = {116 * 256 + 116:,}",
        f"spatial_head             : {_N_SPATIAL_CELLS} × 256 + {_N_SPATIAL_CELLS}           = {cnn_head:,}",
        f"| 2 | {minigame} (minigame) | {_cnn(_spec('minigame')):,} |",
        f"| 2 | {_spec('rich').dim} (rich) | {_cnn(_spec('rich')):,} |",
        f"| 4 | {minigame} (minigame) | {_cnn(_spec('minigame'), 4):,} |",
        f"Adds {_spec('minigame', True).dim - minigame:,} dims",
    ]


def _readme() -> str:
    return _README.read_text(encoding="utf-8")


def test_readme_table_matches_the_code():
    expected = _table()
    assert expected in _README.read_text(encoding="utf-8"), f"games/sc2/README.md needs this table:\n{expected}"


def test_readme_policy_table_matches_the_code():
    expected = _policy_table()
    assert expected in _readme(), f"games/sc2/README.md needs this table:\n{expected}"


def test_readme_figures_match_the_code():
    readme = _readme()
    missing = [f for f in _figures() if f not in readme]
    assert not missing, "games/sc2/README.md no longer says:\n" + "\n".join(missing)


def test_readme_preset_dims_match_the_code():
    readme = _readme()
    for preset, spec in _PRESETS.items():
        quoted = re.findall(rf'`"?{preset}"?` \((\d+) dims', readme)
        quoted += re.findall(rf"obs_spec_preset: {preset} +# (\d+) dims", readme)
        quoted += re.findall(rf"^\| `{preset}` +\| (\d+) \|", readme, re.MULTILINE)
        assert quoted and set(quoted) == {str(spec.dim)}, f"{preset}: README says {quoted}, code {spec.dim}"


@pytest.mark.parametrize("preset", ["minigame", "ladder", "rich"])
def test_readme_index_table_matches_the_preset(preset):
    names = _PRESETS[preset].names
    section = _readme().split(f"### Preset: `{preset}`")[1].split("\n### ")[0]
    listed = []
    for first, last, name in re.findall(r"^\| (\d+)(?:–(\d+))? \| ([^|]+?) +\|", section, re.MULTILINE):
        start, end = int(first), int(last or first)
        if name.startswith("*("):  # "the N features of the smaller preset, above"
            listed.extend(range(start, end + 1))
            continue
        name = name.strip("`")
        block = re.fullmatch(r"(\w+)_\{(\d+)\.\.(\d+)\}", name)
        expected = [f"{block[1]}_{i}" for i in range(int(block[2]), int(block[3]) + 1)] if block else [name]
        assert names[start : end + 1] == expected, f"{preset} row {first}"
        listed.extend(range(start, end + 1))
    assert listed == list(range(len(names)))


def test_diagonal_covariance_stays_under_the_readmes_figure():
    """0.4 GiB at the largest SC2 search space, from the peak of a 1/20 size one."""
    assert "under 0.4 GiB at 400,610 weights and λ = 30" in _readme()
    largest = _linear("rich", "all", belief=True)
    assert f"{largest:,}" == "400,610"
    spec = _spec("minigame", True)
    tracemalloc.start()
    policy = SC2CMAESPolicy(spec, fn_subset="minigame_move", population_size=30, covariance="diagonal")
    policy.initialize_random()
    population = policy.sample_population()
    policy.update_distribution([float(i) for i in range(len(population))])
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert 0.3 * 2**30 < peak / policy._n * largest < 0.4 * 2**30


# ---------------------------------------------------------------------------
# Shipped grid configs (tests/test_grid_configs.py builds each of them)
# ---------------------------------------------------------------------------

#: What the trainer process may need for its policies, on the machines the README names.
_TRAINER_BUDGET = 4 * 2**30


def _config_weights(t: dict) -> int:
    """Weights of one candidate of combo *t*, without building a full-covariance distribution."""
    params = build_policy_params(t)
    spec = _get_obs_spec(t["map_name"], t.get("obs_spec_preset"), t.get("enable_belief", False))
    kind = t.get("policy_type", "sc2_genetic")
    if is_per_unit_spec(spec):
        return len(SC2PerUnitPolicy(spec).to_flat())
    if kind in ("sc2_genetic", "sc2_cmaes"):
        return len(SC2MultiHeadLinearPolicy(spec, fn_ids=resolve_fn_subset(params.get("fn_subset"))).to_flat())
    if kind == "sc2_lstm":
        return _lstm(params.get("hidden_size", 64))(spec)
    if kind == "sc2_cnn":
        return _cnn(spec, len(t["screen_layers"]) + len(t.get("minimap_layers") or []))
    if kind in ("sc2_neural_net", "sc2_reinforce", "sc2_neural_dqn"):
        default = {"sc2_neural_net": [16, 16], "sc2_reinforce": [128, 64], "sc2_neural_dqn": [64, 64]}[kind]
        outputs = {"sc2_neural_net": 4, "sc2_reinforce": 118, "sc2_neural_dqn": len(DISCRETE_ACTIONS)}[kind]
        sizes = [spec.dim, *params.get("hidden_sizes", default), outputs]
        return sum((fan_in + 1) * fan_out for fan_in, fan_out in zip(sizes, sizes[1:]))
    return 0  # Q-tables are bounded by max_states, not by a weight count


@pytest.mark.parametrize(
    "config", sorted(p.name for pattern in ("gs*", "grid_search*", "long_*") for p in _CONFIG_DIR.glob(pattern))
)
def test_shipped_grid_config_fits_in_memory(config):
    _, _, _, training, reward, _, _ = _load_grid_config(str(_CONFIG_DIR / config))
    key, values = _extract_map_axis(training)
    for spec in [training] if key is None else [{**training, key: v} for v in values]:
        for combo in _expand_grid(spec, reward)[0]:
            t = combo["training_params"]
            n = _config_weights(t)
            params = build_policy_params(t)
            if t.get("policy_type") == "sc2_cmaes" and params.get("covariance") != "diagonal":
                needed = _full_covariance_bytes(n)
            else:
                needed = params.get("population_size", 2) * n * 8
            assert needed <= _TRAINER_BUDGET, f"{config}: {n:,} weights need {_size(needed)}"


def test_genetic_template_is_a_run_someone_can_make():
    _, _, _, training, reward, _, _ = _load_grid_config(str(_CONFIG_DIR / "gs_genetic_template.yaml"))
    header = (_CONFIG_DIR / "gs_genetic_template.yaml").read_text(encoding="utf-8")
    readme = _readme()
    # The README's recommended preset, action set and starting prior for the map.
    row = re.search(rf"^\| `{training['map_name']}` \| `(\w+)` \| `(\w+)`.*$", readme, re.MULTILINE)
    assert (training["obs_spec_preset"], training["policy_params"]["fn_subset"]) == (row[1], row[2])
    bias = ", ".join(f"{k}: {v}" for k, v in training["policy_params"]["initial_fn_bias"].items())
    assert f"initial_fn_bias: {{{bias}}}" in row[0]
    combos, _ = _expand_grid(training, reward)
    weights = _config_weights(combos[0]["training_params"])
    assert f"{weights} weights" in header
    for combo in combos:
        t = combo["training_params"]
        episodes = t["n_sims"] * t["population_size"] * t["eval_episodes"]
        assert f"{episodes:,} episodes per combination" in header
        assert f"{episodes * len(combos):,} for all {len(combos)}" in header
        assert episodes <= 5_000
