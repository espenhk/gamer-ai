"""Own units drawn under another unit (issue #758)."""

import argparse
import json
import os
import shutil
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml

from framework import evaluate
from framework import obs_fingerprint as fp
from framework.run_config import GameSpec, RunConfig
from framework.training import train_rl
from games.sc2 import benchmark
from games.sc2.adapter import SC2Adapter
from games.sc2.client import SC2Client, _ObsExtractState, extract_flat_obs
from games.sc2.eval import eval_sc2
from games.sc2.obs_spec import _PRESETS, get_spec
from games.sc2.own_units import OWN_UNITS_ON_TOP, find_hidden_own
from games.sc2.play import champion_own_units_on_top, play_sc2
from games.sc2.sc2_policies import SC2MultiHeadLinearPolicy
from games.sc2.tools import record_episodes

SELF, ALLY, NEUTRAL, ENEMY = 1, 2, 3, 4
MARINE, BEACON = 48, 317
LAYERS = (
    "player_relative",
    "unit_density",
    "unit_hit_points",
    "unit_hit_points_ratio",
    "unit_shields",
    "unit_energy",
    "unit_type",
    "visibility_map",
    "unit_density_aa",
)


def unit(x, y, alliance=SELF, unit_type=MARINE, radius=1, hp=45, shield=0, energy=0):
    row = np.zeros(30, dtype=np.int64)
    row[[0, 1, 2, 3, 4, 7, 12, 13, 15]] = unit_type, alliance, hp, shield, energy, 255, x, y, radius
    return row


def pixels(row):
    """A radius-1 unit covers 2x2 pixels; a larger one its circle."""
    x, y, radius = row[12], row[13], row[15]
    ys, xs = np.mgrid[0:64, 0:64]
    if radius <= 1:
        return (xs - x >= 0) & (xs - x <= 1) & (ys - y >= 0) & (ys - y <= 1)
    return (xs - x) ** 2 + (ys - y) ** 2 <= radius**2


class Layers(np.ndarray):
    """(C, H, W) indexed by layer name, as PySC2's NamedNumpyArray is."""

    def __getitem__(self, key):
        if isinstance(key, str):
            return np.asarray(self)[LAYERS.index(key)]
        return super().__getitem__(key)


def timestep(units):
    """Draw *units* as SC2 does: a later unit is on top, ``unit_density`` counts all."""
    screen = {name: np.zeros((64, 64), dtype=np.int32) for name in LAYERS}
    for row in units:
        at = pixels(row)
        screen["unit_density"][at] += 1
        for name, column in (("player_relative", 1), ("unit_type", 0), ("unit_hit_points", 2)):
            screen[name][at] = row[column]
        screen["unit_shields"][at], screen["unit_energy"][at] = row[3], row[4]
    observation = {
        "feature_screen": np.stack([screen[name] for name in LAYERS]).view(Layers),
        "feature_units": np.array(units),
        "multi_select": np.zeros((0, 7), dtype=np.int32),
    }
    return SimpleNamespace(observation=observation, reward=0.0, last=lambda: False)


def observe(units, preset="minigame", map_name="MoveToBeacon", on_top=True):
    client = SC2Client(map_name=map_name, obs_spec_preset=preset, own_units_on_top=on_top)
    flat, info = client._timestep_to_obs_info(timestep(units))
    return dict(zip(get_spec(map_name, preset=preset).names, flat.tolist(), strict=True)), info


# The beacon is drawn after (so over) the marine.
UNDER_BEACON = [unit(30, 30, hp=40, shield=7, energy=9), unit(30, 30, NEUTRAL, BEACON, radius=5, hp=1)]
ENEMY_UNIT = unit(50, 50, ENEMY, 105)


def test_marine_under_the_beacon_is_seen_only_with_the_behaviour():
    old, old_info = observe(UNDER_BEACON, on_top=False)
    new, new_info = observe(UNDER_BEACON)
    assert (old["screen_self_count"], old["screen_self_cx"], old["screen_self_cy"]) == (0.0, 0.0, 0.0)
    assert (new["screen_self_count"], new["screen_self_cx"], new["screen_self_cy"]) == (4.0, 30.5, 30.5)
    assert (old_info["screen_self_count"], new_info["screen_self_count"]) == (0.0, 4.0)  # what rewards use
    assert new["screen_enemy_count"] == old["screen_enemy_count"]  # the beacon loses nothing


@pytest.mark.parametrize("alliance", [ALLY, NEUTRAL, ENEMY])
def test_any_unit_on_top_and_partial_cover(alliance):
    units = [unit(30, 30), unit(31, 30, alliance, 1680, hp=1)]
    assert observe(units, on_top=False)[0]["screen_self_count"] == 2.0
    new = observe(units)[0]
    assert (new["screen_self_count"], new["screen_self_cx"]) == (4.0, 30.5)


def test_ladder_and_rich_features_of_a_hidden_marine():
    units = [ENEMY_UNIT, *UNDER_BEACON]
    old = observe(units, "rich", "Simple64", on_top=False)[0]
    new = observe(units, "rich", "Simple64")[0]
    for name in ("screen_self_hp_mean", "screen_self_shield_mean", "screen_self_energy_mean"):
        assert old[name] == 0.0, name
    assert (new["screen_self_hp_mean"], new["screen_self_shield_mean"], new["screen_self_energy_mean"]) == (40, 7, 9)
    # Marine at 30.5, enemy pixels at 50.5: 28 px away, so outside both radii but now listed.
    assert old["topk_enemy_0_rel_x"] == 0.0
    assert new["topk_enemy_0_rel_x"] == pytest.approx(19.5)
    assert new["screen_self_NW_count"] == 4.0 and old["screen_self_NW_count"] == 0.0
    ladder = observe(units, "ladder", "Simple64")[0]
    assert ladder["screen_self_count"] == 4.0 and ladder["screen_self_hp_mean"] == 40


def test_enemy_features_keep_the_pixels_an_own_unit_is_under():
    units = [unit(30, 30), unit(30, 30, ENEMY, 105, hp=35)]
    old = observe(units, "rich", "Simple64", on_top=False)[0]
    new = observe(units, "rich", "Simple64")[0]
    for name in ("screen_enemy_count", "screen_enemy_cx", "screen_enemy_hp_mean", "screen_enemy_NW_count"):
        assert new[name] == old[name], name
    assert new["screen_self_hp_mean"] == 45


# per_unit reads raw_units only, which the fake screen here does not have.
@pytest.mark.parametrize("preset", sorted(set(_PRESETS) - {"per_unit"}))
def test_identical_when_no_own_unit_is_covered(preset):
    # Own marines overlapping each other, and two other units overlapping away from them.
    units = [unit(10, 10), unit(11, 10), ENEMY_UNIT, unit(51, 50, ENEMY, 9)]
    units.append(unit(30, 30, NEUTRAL, BEACON, radius=5))
    old, new = (observe(units, preset, "Simple64", on_top)[0] for on_top in (False, True))
    assert old == new
    assert find_hidden_own(*_layers(units)) is None


def _layers(units):
    ob = timestep(units).observation
    return ob["feature_screen"]["player_relative"], ob["feature_screen"]["unit_density"], ob["feature_units"]


@pytest.mark.parametrize("preset", [p for p in sorted(_PRESETS) if p.startswith("move_attack")])
def test_move_attack_inputs_do_not_come_from_the_layers(preset):
    old = observe(UNDER_BEACON, preset, on_top=False)[0]
    assert observe(UNDER_BEACON, preset)[0] == old
    assert old["own_0_count"] == 1.0


@pytest.mark.parametrize("on_top", [False, True])
def test_replay_extraction_matches_the_client(on_top):
    names = get_spec("Simple64", preset="rich").names
    ts = timestep([ENEMY_UNIT, *UNDER_BEACON])
    flat, _ = extract_flat_obs(ts, names, state=_ObsExtractState(own_units_on_top=on_top))
    live, _ = SC2Client(map_name="Simple64", obs_spec_preset="rich", own_units_on_top=on_top)._timestep_to_obs_info(ts)
    assert dict(zip(names, flat))["screen_self_count"] == dict(zip(names, live))["screen_self_count"]
    assert dict(zip(names, flat))["screen_self_count"] == (4.0 if on_top else 0.0)


def test_cnn_spatial_layers():
    layers = ["player_relative", "unit_hit_points", "unit_type", "unit_density"]
    got = {}
    for on_top in (False, True):
        client = SC2Client(map_name="MoveToBeacon", screen_layers=layers, own_units_on_top=on_top)
        got[on_top] = client._timestep_to_obs_info(timestep(UNDER_BEACON))[1]["spatial_obs"]
    at = pixels(UNDER_BEACON[0])
    np.testing.assert_array_equal(got[False][:, ~at], got[True][:, ~at])
    np.testing.assert_array_equal(got[False][3], got[True][3])
    assert (got[True][0][at] == SELF / 4.0).all() and (got[False][0][at] == NEUTRAL / 4.0).all()
    assert got[True][1][at].max() > got[False][1][at].max()


# ---------------------------------------------------------------------------
# What a saved policy sees
# ---------------------------------------------------------------------------


def _saved(tmp_path, *, behaviours):
    """A saved policy recorded with *behaviours*; None writes no record."""
    weights = str(tmp_path / "policy_weights.yaml")
    spec = get_spec("MoveToBeacon")
    SC2MultiHeadLinearPolicy(spec).save(weights)
    if behaviours is not None:
        fp.write_obs_fingerprint(weights, spec.with_behaviours(behaviours))
    return weights


def test_record_of_a_fresh_run_names_the_behaviour(tmp_path):
    weights = str(tmp_path / "policy_weights.yaml")
    fp.check_or_record_obs_fingerprint(weights, get_spec("MoveToBeacon"))
    with open(fp.fingerprint_path(weights)) as fh:
        assert json.load(fh)["behaviours"] == [OWN_UNITS_ON_TOP]


@pytest.mark.parametrize("behaviours,expected", [(None, False), ((), False), ((OWN_UNITS_ON_TOP,), True)])
def test_the_record_decides_for_a_saved_policy(tmp_path, behaviours, expected):
    weights = _saved(tmp_path, behaviours=behaviours)
    spec = fp.obs_spec_as_trained(weights, get_spec("MoveToBeacon"), None)
    assert (OWN_UNITS_ON_TOP in spec.behaviours) is expected
    assert champion_own_units_on_top(weights) is expected
    assert not fp.obs_fingerprint_diffs(weights, spec)


def test_without_a_saved_policy_the_current_behaviour_applies(tmp_path):
    spec = get_spec("MoveToBeacon")
    assert fp.obs_spec_as_trained(str(tmp_path / "policy_weights.yaml"), spec, None) is spec


@pytest.mark.parametrize(
    "content,message", [("{", "unreadable"), (json.dumps({"behaviours": ["own_units_on_top_v9"]}), "cannot compute")]
)
def test_a_record_that_cannot_be_followed_is_refused(tmp_path, content, message):
    weights = _saved(tmp_path, behaviours=None)
    with open(fp.fingerprint_path(weights), "w") as fh:
        fh.write(content)
    with pytest.raises(ValueError, match=message):
        fp.obs_spec_as_trained(weights, get_spec("MoveToBeacon"), None)


def test_a_source_of_the_other_behaviour_differs(tmp_path):
    # What refuses warm_start_from and a Q-table of the other behaviour.
    weights = _saved(tmp_path, behaviours=())
    assert fp.obs_fingerprint_diffs(weights, get_spec("MoveToBeacon")) == [f"{OWN_UNITS_ON_TOP}: added"]


def test_the_adapter_builds_the_env_for_the_spec():
    spec = SC2Adapter().build_game_spec(
        "x", "unused", "unused/policy_weights.yaml", "unused/reward_config.yaml", {"in_game_episode_s": 1.0}, None
    )
    assert spec.env_factory_for(spec.obs_spec)._kwargs["own_units_on_top"] is True
    assert spec.env_factory_for(spec.obs_spec.with_behaviours(()))._kwargs["own_units_on_top"] is False


class _Stop(Exception):
    pass


# ---------------------------------------------------------------------------
# Every tool that builds an env for a saved policy follows its record
# ---------------------------------------------------------------------------


class _Built(Exception):
    """Carries the observation mode a client was built with."""


def _spy_client(self, *args, own_units_on_top=True, **kwargs):
    raise _Built(own_units_on_top)


def _experiment(tmp_path, behaviours):
    _saved(tmp_path, behaviours=behaviours)
    params = {
        "map_name": "MoveToBeacon",
        "policy_type": "sc2_genetic",
        "agent_race": "terran",
        "in_game_episode_s": 60.0,
        "n_sims": 1,
    }
    (tmp_path / "training_params.yaml").write_text(yaml.safe_dump(params))
    return tmp_path


def _args(directory):
    return argparse.Namespace(
        experiment=str(directory), track=None, num_episodes=1, eval_model=None, eval_output=None, eval_speed=None
    )


def _mean_file(directory):
    mean = directory / "policy_weights_mean.yaml"
    shutil.copyfile(directory / "policy_weights.yaml", mean)
    return mean


def _evaluate(directory, monkeypatch):
    policy = MagicMock(LOOP_TYPE="genetic")
    monkeypatch.setattr(evaluate, "load_saved_policy", lambda *a: (policy, {"model": "champion"}))
    evaluate.eval_saved_policy(SC2Adapter(), _args(directory))


LOADERS = {
    "eval": lambda d, mp: eval_sc2(str(d), _args(d)),
    "play": lambda d, mp: play_sc2(str(d), _args(d)),
    "score": lambda d, mp: benchmark.score_experiment(d, 1),
    "score_seeds": lambda d, mp: benchmark.score_seeded(d, range(1), d / "rows.jsonl"),
    "recorder": lambda d, mp: record_episodes.record(str(d), d / "a.json.gz"),
    "recorder_mean_file": lambda d, mp: record_episodes.record(str(_mean_file(d)), d / "a.json.gz"),
    "framework_evaluate": _evaluate,
}


@pytest.mark.parametrize("behaviours,expected", [(None, False), ((OWN_UNITS_ON_TOP,), True)])
@pytest.mark.parametrize("loader", sorted(LOADERS))
def test_every_loader_follows_the_record(tmp_path, monkeypatch, loader, behaviours, expected):
    directory = _experiment(tmp_path, behaviours)
    monkeypatch.setattr(SC2Client, "__init__", _spy_client)
    with pytest.raises(_Built) as built:
        LOADERS[loader](directory, monkeypatch)
    assert built.value.args == (expected,)


def test_a_hidden_unit_gets_its_own_values_not_another_own_units():
    units = [unit(10, 10, hp=45, shield=3), unit(30, 30, hp=20, shield=9), unit(30, 30, NEUTRAL, BEACON, 5, hp=1)]
    new = observe(units, "rich", "Simple64")[0]
    assert new["screen_self_count"] == 8.0
    assert new["screen_self_hp_mean"] == pytest.approx((45 + 20) / 2)
    assert new["screen_self_shield_mean"] == pytest.approx((3 + 9) / 2)


def _trained_with(tmp_path, weights, *, re_initialize=False):
    """The behaviours of the env train_rl builds."""
    seen = []  # of the other behaviour's factory; empty: make_env_fn, the current one

    def factory_for(obs_spec):
        seen.append(obs_spec.behaviours)
        return MagicMock(side_effect=_Stop)

    game = GameSpec(
        experiment_name="x",
        track="t",
        make_env_fn=MagicMock(side_effect=_Stop),
        obs_spec=get_spec("MoveToBeacon"),
        head_names=["fn_idx", "x", "y", "queue"],
        discrete_actions=np.zeros((1, 4), dtype=np.float32),
        weights_file=weights,
        reward_config_file=str(tmp_path / "reward_config.yaml"),
        game_name="sc2",
        env_factory_for=factory_for,
    )
    config = RunConfig(n_sims=1, in_game_episode_s=1.0, policy_type="sc2_genetic")
    with pytest.raises(_Stop):
        train_rl(game=game, config=config, no_interrupt=True, re_initialize=re_initialize)
    return seen[0] if seen else game.obs_spec.behaviours


def test_train_rl_keeps_a_saved_runs_observation_until_it_starts_over(tmp_path):
    weights = _saved(tmp_path, behaviours=None)
    assert _trained_with(tmp_path, weights) == ()
    assert not os.path.exists(fp.fingerprint_path(weights))  # still not stamped
    assert _trained_with(tmp_path, weights, re_initialize=True) == (OWN_UNITS_ON_TOP,)


def test_train_rl_fresh_run(tmp_path):
    assert _trained_with(tmp_path, str(tmp_path / "policy_weights.yaml")) == (OWN_UNITS_ON_TOP,)
