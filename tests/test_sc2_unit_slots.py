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
from games.sc2.unit_slots import N_OWN_SLOTS, UnitSlots, cluster_units, unit_slot_features, unit_tags

SELF, NEUTRAL, ENEMY = 1, 3, 4
MARINE, BANELING, ZERGLING, SHARD = 48, 9, 105, 1680
LOOKUP = {MARINE: "Marine", BANELING: "Baneling", ZERGLING: "Zergling"}


def unit(x, y, alliance=SELF, unit_type=MARINE, hp_ratio=255):
    row = np.zeros(46, dtype=np.int64)
    row[[0, 1, 7, 12, 13]] = unit_type, alliance, hp_ratio, x, y
    return row


def raw_rows(units, tags):
    """``raw_units`` for *units*: same rows with tags, plus one off-screen unit first."""
    hidden = unit(0, 0)
    hidden[29] = 999
    rows = [hidden]
    for row, tag in zip(units, tags):
        raw = row.copy()
        raw[[12, 13, 29, 35]] = 0, 0, tag, 1  # raw x / y are not screen positions
        rows.append(raw)
    return np.array(rows)


def feats(units, slots=None, neutral=False, tags=None):
    rows = np.array(units) if units else np.zeros((0, 46), dtype=np.int64)
    return unit_slot_features(
        rows,
        slots or UnitSlots(),
        screen_size=64,
        unit_type_lookup=LOOKUP,
        neutral_targets=neutral,
        raw_units=None if tags is None else raw_rows(units, tags),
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
        self.assertEqual(len(out), 75)  # 65 move_attack values and 10 selected flags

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
        first, _ = cluster_units(rows)
        self.assertEqual(first.shape, (10, 4))
        np.testing.assert_array_equal(first, cluster_units(rows[rng.permutation(25)])[0])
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
        feats([unit(50, 50), unit(10, 10)], slots)  # (50, 50) takes slot 1
        slots.reset()
        self.assertEqual(list(occupied(feats([unit(50, 48)], slots))), [0])

    def _walk(self, positions, tags, steps=8, dx=3):
        """Walk a group right; return each step's {slot: unit index}."""
        slots = UnitSlots()
        history = []
        for step in range(steps):
            moved = [(x + step * dx, y) for x, y in positions]
            out = occupied(feats([unit(x, y) for x, y in moved], slots, tags=tags))
            history.append({i: moved.index((round(x), round(y))) for i, (x, y) in out.items()})
        return history

    def test_tight_group_walking_keeps_its_slots(self):
        block = [(10 + 3 * col, 20 + 3 * row) for row in range(3) for col in range(3)]
        history = self._walk(block, tags=range(101, 110))
        self.assertEqual(len(history[0]), 9)
        for step in history[1:]:
            self.assertEqual(step, history[0])

    def test_tight_clusters_walking_keep_their_slots(self):
        block = [(5 + 3 * col, 20 + 3 * row) for row in range(3) for col in range(5)]
        slots = UnitSlots()
        first = None
        for step in range(8):
            units = [unit(x + 3 * step, y) for x, y in block]
            _, members = cluster_units(np.array([[u[12], u[13], 1.0] for u in units]), np.arange(1, 16))
            self.assertEqual(len(members), 10)
            out = occupied(feats(units, slots, tags=range(1, 16)))
            offsets = np.array([(i, x - 3 * step, y) for i, (x, y) in sorted(out.items())])
            first = offsets if first is None else first
            np.testing.assert_allclose(offsets, first, atol=1e-6)

    def test_slot_follows_tag_when_units_swap_places(self):
        slots = UnitSlots()
        first = occupied(feats([unit(10, 10), unit(40, 10)], slots, tags=[1, 2]))
        second = occupied(feats([unit(40, 10), unit(10, 10)], slots, tags=[1, 2]))
        self.assertAlmostEqual(second[0][0], first[1][0])
        self.assertAlmostEqual(second[1][0], first[0][0])

    def test_crossing_ten_units_and_back(self):
        positions = [(4 + 6 * i, 30) for i in range(10)]
        for tags in (None, list(range(1, 12))):
            slots = UnitSlots()
            ten = [unit(x, y) for x, y in positions]
            before = occupied(feats(ten, slots, tags=tags and tags[:10]))
            merged = occupied(feats([*ten, unit(30, 34)], slots, tags=tags))
            self.assertEqual(len(merged), 10)
            changed = [i for i in before if not np.allclose(before[i], merged[i])]
            self.assertLessEqual(len(changed), 2)
            self.assertEqual(occupied(feats(ten, slots, tags=tags and tags[:10])), before)


class TestUnitTags(unittest.TestCase):
    def test_off_screen_and_cargo_rows_get_no_tag(self):
        units = [unit(1, 1), unit(2, 2)]
        cargo = unit(2, 2, hp_ratio=7)
        tags = unit_tags(np.array([*units, cargo]), raw_rows(units, [11, 12]))
        self.assertEqual(tags.tolist(), [11, 12, 0])

    def test_lists_that_do_not_line_up_give_no_tags(self):
        units = np.array([unit(1, 1), unit(2, 2, ENEMY, ZERGLING)])
        self.assertEqual(unit_tags(units, raw_rows(units[::-1], [11, 12])).tolist(), [0, 0])
        self.assertEqual(unit_tags(units, np.zeros(0)).tolist(), [0, 0])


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


def timestep(units, minimap=None, tags=None):
    screen = np.zeros((17, 64, 64), dtype=np.int32)
    observation = {
        "feature_screen": screen,
        "feature_units": np.array(units),
        "multi_select": np.zeros((2, 7), dtype=np.int32),
    }
    if tags is not None:
        observation["raw_units"] = raw_rows(units, tags)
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

    def test_client_and_replay_extraction_match_slots_by_raw_unit_tags(self):
        client = SC2Client(map_name="DefeatRoaches", obs_spec_preset="move_attack")
        names = get_spec("DefeatRoaches", preset="move_attack").names
        state = _ObsExtractState()
        for units in ([unit(10, 10), unit(40, 10)], [unit(40, 10), unit(10, 10)]):
            ts = timestep(units, tags=[1, 2])
            flat, _ = client._timestep_to_obs_info(ts)
            replay_flat, _ = extract_flat_obs(ts, names, state=state)
            np.testing.assert_array_equal(flat, replay_flat)
        obs = dict(zip(names, flat))
        self.assertAlmostEqual(pixel(obs["own_0_x"]), 40, places=4)

    def test_reset_clears_the_slots(self):
        client = SC2Client(map_name="DefeatRoaches", obs_spec_preset="move_attack")
        client._timestep_to_obs_info(timestep([unit(50, 50), unit(10, 10)]))
        client._sc2_env = mock.Mock()
        client._sc2_env.reset.return_value = [timestep([unit(50, 48)])]
        flat, _ = client.reset()
        obs = dict(zip(get_spec("DefeatRoaches", preset="move_attack").names, flat))
        self.assertEqual(obs["own_0_count"], 1.0)
        self.assertEqual(obs["own_1_count"], 0.0)

    def test_only_move_attack_asks_pysc2_for_raw_units(self):
        try:
            from pysc2.env import sc2_env
            from pysc2.lib import features

            features.FeatureUnit  # noqa: B018 - absent from a stubbed pysc2
        except (ImportError, AttributeError):
            self.skipTest("pysc2 not installed")
        for preset, expected in (("move_attack", True), ("minigame", False), ("rich", False)):
            with (
                mock.patch.object(sc2_env, "SC2Env") as env,
                mock.patch("games.sc2.map_access_gate.acquire_map_access_slot"),
            ):
                SC2Client(map_name="DefeatRoaches", obs_spec_preset=preset)._make_sc2_env()
            interface = env.call_args.kwargs["agent_interface_format"]
            self.assertEqual(interface.use_raw_units, expected, preset)
            self.assertFalse(interface.use_raw_actions)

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
        self.assertEqual(load.call_args.args[2]["obs_spec_preset"], "move_attack")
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
            use_raw_units=True,
            camera_width_world_units=24,
        )
        transform = self.features.Features(interface, map_size=self.point.Point(64, 64))
        response = self.sc_pb.ResponseObservation()
        raw = response.observation.raw_data
        raw.player.camera.x = raw.player.camera.y = 32
        zerg = self.units.Zerg
        hidden = raw.units.add(unit_type=self.units.Terran.Marine, alliance=SELF, is_on_screen=False, tag=1)
        hidden.pos.x = hidden.pos.y = 5
        for unit_type, alliance, x, y, health, health_max in (
            (self.units.Terran.Marine, SELF, 26, 32, 45, 45),
            (zerg.Baneling, ENEMY, 32, 35, 15, 30),
            (zerg.Zergling, ENEMY, 38, 32, 35, 35),
        ):
            u = raw.units.add(
                unit_type=unit_type,
                alliance=alliance,
                health=health,
                health_max=health_max,
                is_on_screen=True,
                tag=100 + x,
            )
            u.pos.x, u.pos.y = x, y
        observed = transform.transform_obs(response)
        feature_units = observed["feature_units"]
        tags = unit_tags(np.asarray(feature_units), observed["raw_units"])
        self.assertEqual(tags.tolist(), [126, 132, 138])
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
