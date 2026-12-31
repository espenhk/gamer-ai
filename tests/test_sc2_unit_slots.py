"""Tests for the ``move_attack`` preset: own-unit slots and nearest targets (issue #637).

Most tests build ``feature_units`` rows with PySC2's column layout so they run
without PySC2.  ``TestRealPySC2Layout`` runs PySC2's own feature transform on a
protobuf observation and is skipped when PySC2 is not installed.
"""

from __future__ import annotations

import argparse
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from games.sc2 import play
from games.sc2.client import SC2Client, _ObsExtractState, extract_flat_obs
from games.sc2.obs_spec import MINIGAME_NAMES, get_spec
from games.sc2.replay_bc import _has_neutral_targets
from games.sc2.unit_slots import N_OWN_SLOTS, UnitSlots, cluster_units, unit_slot_features

SELF, NEUTRAL, ENEMY = 1, 3, 4
MARINE, BANELING, ZERGLING, SHARD = 48, 9, 105, 1680
LOOKUP = {MARINE: "Marine", BANELING: "Baneling", ZERGLING: "Zergling"}


def unit(x, y, alliance=SELF, unit_type=MARINE, hp_ratio=255):
    row = np.zeros(46, dtype=np.int64)
    row[[0, 1, 7, 12, 13]] = unit_type, alliance, hp_ratio, x, y
    return row


def feats(units, slots=None, neutral=False):
    rows = np.array(units) if units else np.zeros((0, 46), dtype=np.int64)
    return unit_slot_features(
        rows, slots or UnitSlots(), screen_size=64, unit_type_lookup=LOOKUP, neutral_targets=neutral
    )


def pixel(v):
    """Undo the [-1, 1] mapping on a 64 px screen."""
    return (v + 1.0) / 2.0 * 63.0


def occupied(out):
    return {
        i: (pixel(out[f"own_{i}_x"]), pixel(out[f"own_{i}_y"])) for i in range(N_OWN_SLOTS) if out[f"own_{i}_count"] > 0
    }


class TestPreset(unittest.TestCase):
    def test_dimensions_and_selection(self):
        spec = get_spec("DefeatRoaches", preset="move_attack")
        self.assertEqual(spec.dim, 74)
        self.assertEqual(len(set(spec.names)), 74)
        for map_name in (*MINIGAME_NAMES, "Simple64"):
            self.assertIsNot(get_spec(map_name), spec)

    def test_no_economy_inputs(self):
        names = get_spec("MoveToBeacon", preset="move_attack").names
        for absent in ("minerals", "food_used", "upgrade_count", "build_queue_size", "screen_self_cx"):
            self.assertNotIn(absent, names)


class TestOwnSlots(unittest.TestCase):
    def test_no_units(self):
        out = feats([])
        self.assertEqual(set(out.values()), {0.0})
        self.assertEqual(len(out), 65)

    def test_one_unit_is_exact_and_other_slots_empty(self):
        out = feats([unit(10, 50, hp_ratio=51)])
        self.assertEqual(out["own_0_count"], 1.0)
        self.assertAlmostEqual(pixel(out["own_0_x"]), 10)
        self.assertAlmostEqual(pixel(out["own_0_y"]), 50)
        self.assertAlmostEqual(out["own_0_hp"], 0.2)
        for i in range(1, N_OWN_SLOTS):
            self.assertEqual([out[f"own_{i}_{f}"] for f in ("count", "x", "y", "hp")], [0.0] * 4)

    def test_unit_at_origin_differs_from_empty_slot(self):
        out = feats([unit(0, 0)])
        self.assertEqual((out["own_0_count"], out["own_0_x"], out["own_0_y"]), (1.0, -1.0, -1.0))
        self.assertEqual(out["own_1_count"], 0.0)

    def test_ten_units_each_get_their_own_slot(self):
        positions = [(3 + 6 * i, 60 - 5 * i) for i in range(10)]
        out = feats([unit(x, y) for x, y in positions])
        self.assertEqual([out[f"own_{i}_count"] for i in range(10)], [1.0] * 10)
        got = sorted((round(x), round(y)) for x, y in occupied(out).values())
        self.assertEqual(got, sorted(positions))

    def test_25_units_become_10_clusters_by_closeness(self):
        # Ten well-separated groups: five of 3 units and five of 2.
        centres = [(x, y) for y in (10, 50) for x in (6, 19, 32, 45, 58)]
        units = []
        for k, (x, y) in enumerate(centres):
            units += [unit(x - 1, y), unit(x + 1, y)] + ([unit(x, y)] if k < 5 else [])
        self.assertEqual(len(units), 25)
        out = feats(units)
        self.assertEqual(sum(out[f"own_{i}_count"] for i in range(10)), 25.0)
        got = sorted((round(x), round(y)) for x, y in occupied(out).values())
        self.assertEqual(got, sorted(centres))

    def test_clustering_ignores_input_order_and_weights_health(self):
        rng = np.random.default_rng(3)
        rows = np.column_stack([rng.integers(0, 64, 25), rng.integers(0, 64, 25), rng.random(25)])
        first = cluster_units(rows)
        self.assertEqual(first.shape, (10, 4))
        np.testing.assert_array_equal(first, cluster_units(rows[rng.permutation(25)]))
        self.assertAlmostEqual(float((first[:, 2] * first[:, 3]).sum()), float(rows[:, 2].sum()))

    def test_coincident_units_still_fill_ten_slots(self):
        out = feats([unit(20, 20) for _ in range(12)])
        self.assertEqual(sum(out[f"own_{i}_count"] > 0 for i in range(10)), 10)


class TestSlotStability(unittest.TestCase):
    def test_slot_follows_its_unit_when_order_changes(self):
        slots = UnitSlots()
        first = occupied(feats([unit(20, 20), unit(24, 40)], slots))
        second = occupied(feats([unit(25, 21), unit(22, 39)], slots))  # x order swapped
        self.assertAlmostEqual(first[0][0], 20)
        self.assertAlmostEqual(second[0][0], 25)
        self.assertAlmostEqual(second[1][0], 22)

    def test_death_leaves_the_others_in_place_and_new_unit_takes_free_slot(self):
        slots = UnitSlots()
        feats([unit(5, 5), unit(30, 30), unit(55, 55)], slots)
        after_death = occupied(feats([unit(6, 5), unit(55, 54)], slots))
        self.assertEqual(sorted(after_death), [0, 2])
        after_spawn = occupied(feats([unit(6, 5), unit(55, 54), unit(2, 60)], slots))
        self.assertAlmostEqual(after_spawn[1][1], 60)
        self.assertAlmostEqual(after_spawn[0][0], 6)

    def test_clusters_keep_their_slots(self):
        slots = UnitSlots()
        centres = [(x, y) for y in (10, 50) for x in (6, 19, 32, 45, 58)]
        first = occupied(feats([unit(x + d, y) for x, y in centres for d in (-1, 1)], slots))
        moved = occupied(feats([unit(x + d, y + 3) for x, y in centres for d in (-1, 1)], slots))
        for i, (x, y) in first.items():
            self.assertAlmostEqual(moved[i][0], x)
            self.assertAlmostEqual(moved[i][1], y + 3)

    def test_reset_forgets_positions(self):
        slots = UnitSlots()
        feats([unit(50, 50), unit(10, 10)], slots)
        slots.reset()
        self.assertAlmostEqual(occupied(feats([unit(50, 10)], slots))[0][0], 50)


class TestTargets(unittest.TestCase):
    def test_banelings_and_zerglings_nearest_first(self):
        out = feats(
            [
                unit(10, 10),
                unit(40, 10, ENEMY, ZERGLING, hp_ratio=255),
                unit(14, 10, ENEMY, BANELING, hp_ratio=51),
            ]
        )
        self.assertEqual((out["target_0_present"], out["target_0_baneling"]), (1.0, 1.0))
        self.assertAlmostEqual(pixel(out["target_0_x"]), 14)
        self.assertAlmostEqual(out["target_0_hp"], 0.2)
        self.assertEqual((out["target_1_present"], out["target_1_baneling"]), (1.0, 0.0))
        self.assertAlmostEqual(pixel(out["target_1_x"]), 40)
        self.assertEqual(out["target_2_present"], 0.0)

    def test_nearest_is_to_any_own_unit_not_to_their_centre(self):
        out = feats(
            [unit(0, 32), unit(63, 32), unit(32, 32, ENEMY, ZERGLING), unit(2, 32, ENEMY, ZERGLING)],
        )
        self.assertAlmostEqual(pixel(out["target_0_x"]), 2)

    def test_shards_are_individual_and_capped_at_five(self):
        shards = [unit(x, 30, NEUTRAL, SHARD, hp_ratio=0) for x in (50, 14, 22, 38, 60, 30, 44)]
        out = feats([unit(10, 30), *shards], neutral=True)
        self.assertEqual([round(pixel(out[f"target_{i}_x"])) for i in range(5)], [14, 22, 30, 38, 44])
        self.assertEqual([out[f"target_{i}_present"] for i in range(5)], [1.0] * 5)

    def test_neutral_units_are_not_targets_on_combat_maps(self):
        units = [unit(10, 10), unit(12, 10, NEUTRAL, SHARD)]
        self.assertEqual(feats(units)["target_0_present"], 0.0)
        self.assertEqual(feats(units, neutral=True)["target_0_present"], 1.0)

    def test_without_own_units_distance_is_from_screen_centre(self):
        out = feats([unit(2, 2, ENEMY, ZERGLING), unit(30, 33, ENEMY, ZERGLING)])
        self.assertAlmostEqual(pixel(out["target_0_x"]), 30)


def timestep(units, minimap=None):
    screen = np.zeros((17, 64, 64), dtype=np.int32)
    observation = {
        "feature_screen": screen,
        "feature_units": np.array(units),
        "multi_select": np.zeros((2, 7), dtype=np.int32),
    }
    if minimap is not None:
        observation["feature_minimap"] = minimap
    return SimpleNamespace(observation=observation, reward=0.0, last=lambda: False)


class TestClientWiring(unittest.TestCase):
    def test_beacon_reaches_the_observation_and_matches_replay_extraction(self):
        client = SC2Client(map_name="MoveToBeacon", obs_spec_preset="move_attack")
        minimap = np.zeros((11, 64, 64), dtype=np.int32)
        minimap[5, 20, 40] = NEUTRAL
        ts = timestep([unit(10, 10), unit(40, 20, NEUTRAL, 317)], minimap)
        flat, _ = client._timestep_to_obs_info(ts)
        names = get_spec("MoveToBeacon", preset="move_attack").names
        obs = dict(zip(names, flat))
        self.assertAlmostEqual(pixel(obs["own_0_x"]), 10, places=4)
        self.assertAlmostEqual(pixel(obs["target_0_x"]), 40, places=4)
        self.assertEqual(obs["selected_count"], 2.0)
        self.assertEqual((obs["minimap_enemy_cx"], obs["minimap_enemy_cy"]), (40.0, 20.0))
        replay_flat, _ = extract_flat_obs(ts, names, state=_ObsExtractState(neutral_targets=True))
        np.testing.assert_array_equal(flat, replay_flat)

    def test_reset_clears_the_slots(self):
        client = SC2Client(map_name="DefeatRoaches", obs_spec_preset="move_attack")
        client._timestep_to_obs_info(timestep([unit(50, 50), unit(10, 10)]))
        client._sc2_env = mock.Mock()
        client._sc2_env.reset.return_value = [timestep([unit(50, 10)])]
        flat, _ = client.reset()
        obs = dict(zip(get_spec("DefeatRoaches", preset="move_attack").names, flat))
        self.assertEqual(obs["own_0_count"], 1.0)
        self.assertEqual(obs["own_1_count"], 0.0)

    def test_replay_neutral_maps_come_from_the_replay_info(self):
        self.assertTrue(_has_neutral_targets(SimpleNamespace(local_map_path="mini_games\\MoveToBeacon.SC2Map")))
        self.assertFalse(_has_neutral_targets(SimpleNamespace(local_map_path="mini_games/DefeatRoaches.SC2Map")))
        self.assertFalse(_has_neutral_targets(SimpleNamespace()))


class TestPlayUsesPreset(unittest.TestCase):
    def test_play_loads_and_observes_with_the_experiment_preset(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(f"{tmp}/training_params.yaml", "w") as f:
                f.write("map_name: DefeatRoaches\nobs_spec_preset: move_attack\n")
            with (
                mock.patch("games.sc2.adapter.SC2Adapter.experiment_dir", return_value=tmp),
                mock.patch.object(play, "_load_champion_policy") as load,
                mock.patch.object(play, "SC2Client") as client,
                mock.patch.object(play, "_run_episode"),
            ):
                play.play_sc2("x", argparse.Namespace(track=None))
        self.assertEqual(load.call_args.kwargs["obs_spec_preset"], "move_attack")
        self.assertEqual(client.call_args.kwargs["obs_spec_preset"], "move_attack")


class TestRealPySC2Layout(unittest.TestCase):
    def setUp(self):
        try:
            from pysc2.lib import features, point, units
            from s2clientprotocol import sc2api_pb2 as sc_pb

            self.FeatureUnit = features.FeatureUnit
        except (ImportError, AttributeError):
            self.skipTest("pysc2 not installed")
        self.features, self.point, self.units, self.sc_pb = features, point, units, sc_pb

    def test_pysc2_feature_units_fill_slots_and_targets(self):
        interface = self.features.AgentInterfaceFormat(
            feature_dimensions=self.features.Dimensions(screen=64, minimap=64),
            use_feature_units=True,
            camera_width_world_units=24,
        )
        transform = self.features.Features(interface, map_size=self.point.Point(64, 64))
        response = self.sc_pb.ResponseObservation()
        raw = response.observation.raw_data
        raw.player.camera.x = raw.player.camera.y = 32
        zerg = self.units.Zerg
        for unit_type, alliance, x, y, health, health_max in (
            (self.units.Terran.Marine, SELF, 26, 32, 45, 45),
            (zerg.Baneling, ENEMY, 32, 35, 15, 30),
            (zerg.Zergling, ENEMY, 38, 32, 35, 35),
        ):
            u = raw.units.add(
                unit_type=unit_type, alliance=alliance, health=health, health_max=health_max, is_on_screen=True
            )
            u.pos.x, u.pos.y = x, y
        feature_units = transform.transform_obs(response)["feature_units"]
        out = unit_slot_features(
            feature_units,
            UnitSlots(),
            screen_size=64,
            unit_type_lookup=SC2Client._build_unit_type_lookup(),
            neutral_targets=False,
        )
        self.assertEqual(out["own_0_count"], 1.0)
        self.assertLess(out["own_0_x"], 0.0)
        self.assertEqual(out["own_0_hp"], 1.0)
        self.assertEqual((out["target_0_baneling"], out["target_1_baneling"]), (1.0, 0.0))
        self.assertLess(out["target_0_y"], 0.0)  # higher world y is higher on screen
        self.assertAlmostEqual(out["target_0_hp"], 127 / 255)


if __name__ == "__main__":
    unittest.main()
