"""Tests for the ``select_slot_*`` actions (issue #641).

Most tests use a stand-in ``pysc2.lib.actions`` so they run without PySC2.
``TestRealPySC2`` drives PySC2's own feature transform, in both directions,
and is skipped when PySC2 is not installed.
"""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import games.sc2.client as sc2_client
from games.sc2 import play
from games.sc2.actions import (
    FIRST_SLOT_FN_IDX,
    FUNCTION_IDS,
    SLOT_FUNCTION_IDS,
    function_call_to_action,
    resolve_fn_subset,
)
from games.sc2.env import SC2Env
from games.sc2.obs_spec import get_spec
from games.sc2.sc2_policies import SC2CMAESPolicy, SC2GeneticPolicy, SC2MultiHeadLinearPolicy

SELF = 1
MARINE = 48
SPLIT = "move_attack_split"
SLOT = [FIRST_SLOT_FN_IDX + i for i in range(10)]
#: PySC2's ids for the functions used here.
NO_OP, SELECT_POINT, SELECT_RECT, SELECT_ARMY, MOVE, ATTACK = 0, 2, 3, 7, 331, 12


def fake_pysc2():
    """Stand-in ``pysc2`` modules with the functions these tests reach."""
    mods = {name: types.ModuleType(name) for name in ("pysc2", "pysc2.lib", "pysc2.lib.actions")}
    actions = mods["pysc2.lib.actions"]
    ids = {
        "no_op": NO_OP,
        "select_point": SELECT_POINT,
        "select_rect": SELECT_RECT,
        "select_army": SELECT_ARMY,
        "Move_screen": MOVE,
        "Attack_screen": ATTACK,
    }
    actions.FUNCTIONS = SimpleNamespace(**{name: SimpleNamespace(id=i, name=name) for name, i in ids.items()})
    actions.FunctionCall = lambda function, arguments: SimpleNamespace(function=function, arguments=arguments)
    mods["pysc2"].lib = mods["pysc2.lib"]
    mods["pysc2.lib"].actions = actions
    return mods


def unit(x, y, selected=False):
    row = np.zeros(46, dtype=np.int64)
    row[[0, 1, 7, 12, 13, 17]] = MARINE, SELF, 255, x, y, int(selected)
    return row


def timestep(units, available=(NO_OP, SELECT_POINT, SELECT_RECT, SELECT_ARMY, MOVE)):
    rows = np.array(units) if units else np.zeros((0, 46), dtype=np.int64)
    observation = {"feature_units": rows, "available_actions": np.array(available)}
    return SimpleNamespace(observation=observation, reward=0.0, last=lambda: False)


#: Ten lone marines far apart, then two more next to the first: slot of three.
CLUSTERED = [unit(2 + 6 * i, 2 + 6 * i) for i in range(10)] + [unit(4, 2), unit(2, 5)]


class _FakePySC2Case(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(sys.modules, fake_pysc2())
        patcher.start()
        self.addCleanup(patcher.stop)
        cache = mock.patch.object(sc2_client, "_pysc2_id_to_fn_idx", None)
        cache.start()
        self.addCleanup(cache.stop)
        self.client = sc2_client.SC2Client(map_name="DefeatZerglingsAndBanelings", obs_spec_preset=SPLIT)

    def observe(self, units, **kwargs):
        flat, info = self.client._timestep_to_obs_info(timestep(units, **kwargs))
        return dict(zip(get_spec("MoveToBeacon", preset=SPLIT).names, flat)), info

    def call(self, fn_idx):
        return self.client._action_to_call(np.array([fn_idx, 0.5, 0.5, 0], dtype=np.float32))


class TestFunctionTable(unittest.TestCase):
    def test_slot_actions_are_opt_in_and_leave_the_base_table_alone(self):
        self.assertEqual([SLOT_FUNCTION_IDS[i] for i in SLOT], [f"select_slot_{i}" for i in range(10)])
        self.assertEqual(len(FUNCTION_IDS), FIRST_SLOT_FN_IDX)
        self.assertEqual(resolve_fn_subset("all"), tuple(range(FIRST_SLOT_FN_IDX)))
        self.assertEqual(resolve_fn_subset("minigame_move"), (0, 1, 2, 3))
        self.assertEqual(resolve_fn_subset("minigame_split"), (0, 1, 2, 3, *SLOT))
        self.assertEqual(resolve_fn_subset(["select_slot_1", "Move_screen"]), (2, SLOT[1]))

    def test_split_preset_appends_selected_flags_to_move_attack(self):
        base = get_spec("MoveToBeacon", preset="move_attack").names
        split = get_spec("MoveToBeacon", preset=SPLIT).names
        self.assertEqual((len(base), len(split)), (74, 84))
        self.assertEqual(split[:74], base)
        self.assertEqual(split[74:], [f"own_{i}_selected" for i in range(10)])


class TestMask(_FakePySC2Case):
    def test_only_occupied_slots_are_available(self):
        _, info = self.observe([unit(10, 10), unit(40, 10)])
        self.assertEqual(info["available_slot_fn_ids"], set(SLOT[:2]))
        self.assertFalse(set(SLOT) & info["available_fn_ids"])
        _, info = self.observe(CLUSTERED)
        self.assertEqual(info["available_slot_fn_ids"], set(SLOT))
        _, info = self.observe([])
        self.assertEqual(info["available_slot_fn_ids"], set())

    def test_slot_needs_its_selection_function_to_be_available(self):
        _, info = self.observe(CLUSTERED, available=(NO_OP, SELECT_POINT))
        self.assertEqual(len(info["available_slot_fn_ids"]), 9)  # the cluster needs select_rect

    def test_policy_never_picks_an_empty_slot(self):
        spec = get_spec("MoveToBeacon", preset=SPLIT)
        fn_ids = resolve_fn_subset("minigame_split")
        weights = np.zeros((len(fn_ids), spec.dim), dtype=np.float32)
        constant = spec.names.index("available_fn_0")
        weights[fn_ids.index(SLOT[5]), constant] = 10.0
        weights[fn_ids.index(SLOT[1]), constant] = 5.0
        policy = SC2MultiHeadLinearPolicy(spec, weights, np.zeros((2, spec.dim)), fn_ids=fn_ids)
        obs = np.zeros(spec.dim, dtype=np.float32)
        obs[constant] = 1.0
        _, info = self.observe([unit(10, 10), unit(40, 10)])
        policy.on_episode_start(info=info)
        self.assertEqual(policy(obs)[0], SLOT[1])
        _, info = self.observe(CLUSTERED)
        policy.update(obs, None, 0.0, obs, False, info=info)
        self.assertEqual(policy(obs)[0], SLOT[5])


class TestTranslation(_FakePySC2Case):
    def test_single_unit_slot_is_clicked_on_the_unit(self):
        self.observe([unit(40, 20), unit(10, 30)])
        call = self.call(SLOT[1])  # slots fill left to right
        self.assertEqual((call.function, call.arguments), (SELECT_POINT, [[0], [40, 20]]))
        self.assertEqual(self.client.last_fn_idx, SLOT[1])

    def test_cluster_slot_boxes_its_members(self):
        self.observe(CLUSTERED)
        call = self.call(SLOT[0])
        self.assertEqual((call.function, call.arguments), (SELECT_RECT, [[0], [2, 2], [4, 5]]))

    def test_cluster_on_one_pixel_is_still_a_box(self):
        self.observe(CLUSTERED[:10] + [unit(2, 2)])
        self.assertEqual(self.call(SLOT[0]).arguments, [[0], [1, 1], [3, 3]])

    def test_empty_slot_is_no_op(self):
        self.observe([unit(10, 10)])
        call = self.call(SLOT[3])
        self.assertEqual((call.function, call.arguments), (NO_OP, []))
        self.assertEqual(self.client.last_fn_idx, 0)

    def test_self_play_opponent_selects_from_its_own_slots(self):
        client = sc2_client.SC2Client(
            map_name="DefeatZerglingsAndBanelings",  # a mock env: no ladder leave-game
            obs_spec_preset=SPLIT,
            self_play=True,
            opponent_policy=lambda obs: np.array([SLOT[0], 0.5, 0.5, 0], dtype=np.float32),
        )
        client._sc2_env = mock.Mock()
        both = [timestep([unit(10, 10)]), timestep([unit(50, 40)])]
        client._sc2_env.reset.return_value = both
        client._sc2_env.step.return_value = both
        client.reset()
        client.step(np.array([SLOT[0], 0.5, 0.5, 0], dtype=np.float32))
        own, opponent = client._sc2_env.step.call_args.args[0]
        self.assertEqual(own.arguments, [[0], [10, 10]])
        self.assertEqual(opponent.arguments, [[0], [50, 40]])

    def test_selected_share_per_slot(self):
        obs, _ = self.observe([unit(10, 10, selected=True), unit(40, 10)])
        self.assertEqual((obs["own_0_selected"], obs["own_1_selected"]), (1.0, 0.0))
        self.client._unit_slots.reset()  # or the next army keeps these two slots
        obs, _ = self.observe([unit(2, 2, selected=True), *CLUSTERED[1:]])
        self.assertAlmostEqual(obs["own_0_selected"], 1 / 3)


class TestPolicyRoundTrip(_FakePySC2Case):
    def test_cmaes_and_genetic_build_save_and_reload(self):
        spec = get_spec("MoveToBeacon", preset=SPLIT)
        for cls in (SC2CMAESPolicy, SC2GeneticPolicy):
            policy = cls(obs_spec=spec, population_size=4, fn_subset="minigame_split")
            if cls is SC2CMAESPolicy:
                champion = SC2MultiHeadLinearPolicy(spec, fn_ids="minigame_split")
            else:
                policy.initialize_random()
                champion = policy._make_member(
                    SC2MultiHeadLinearPolicy(spec, fn_ids="minigame_split").to_cfg(),
                )
            with tempfile.TemporaryDirectory() as tmp:
                path = f"{tmp}/policy_weights.yaml"
                champion.save(path)
                loaded = SC2MultiHeadLinearPolicy.load(path, spec, fn_ids="minigame_split")
                np.testing.assert_array_equal(loaded.to_flat(), champion.to_flat())
                self.assertEqual(len(loaded.to_flat()), (14 + 2) * 84)
                with self.assertRaises(ValueError):
                    SC2MultiHeadLinearPolicy.load(path, spec)

    def test_all_base_functions_plus_a_slot_is_recorded_in_the_file(self):
        spec = get_spec("MoveToBeacon", preset=SPLIT)
        subset = [*FUNCTION_IDS, SLOT[0]]
        cfg = SC2MultiHeadLinearPolicy(spec, fn_ids=subset).to_cfg()
        self.assertEqual(cfg["fn_subset"], subset)
        with self.assertRaises(ValueError):
            SC2MultiHeadLinearPolicy.from_cfg(cfg, spec)

    def test_old_all_weights_load_with_no_slot_rows(self):
        spec = get_spec("MoveToBeacon", preset="move_attack")
        cfg = SC2MultiHeadLinearPolicy(spec).to_cfg()
        self.assertNotIn("fn_subset", cfg)
        loaded = SC2MultiHeadLinearPolicy.from_cfg(cfg, spec)
        self.assertFalse(loaded.uses_slot_actions)
        self.assertEqual(len(loaded.to_flat()), (len(FUNCTION_IDS) + 2) * 74)
        self.assertNotIn(f"fn_idx_{SLOT[0]}_weights", cfg)

    def test_slot_actions_need_slots_in_the_observation(self):
        spec = get_spec("MoveToBeacon", preset="minigame")
        for build in (
            lambda: SC2CMAESPolicy(obs_spec=spec, fn_subset="minigame_split"),
            lambda: SC2GeneticPolicy(obs_spec=spec, fn_subset="minigame_split"),
        ):
            with self.assertRaisesRegex(ValueError, "move_attack_split"):
                build()

    def test_env_steps_a_slot_action(self):
        env = SC2Env(map_name="CollectMineralShards", obs_spec_preset=SPLIT)
        sc2 = mock.Mock()
        sc2.reset.return_value = [timestep([unit(10, 10), unit(40, 10)])]
        sc2.step.return_value = [timestep([unit(10, 10, selected=True), unit(40, 10)])]
        env._client._sc2_env = sc2
        obs, info = env.reset()
        policy = SC2MultiHeadLinearPolicy(env._client._spec, fn_ids=["select_slot_0"])
        policy.on_episode_start(info=info)
        action = policy(obs)
        obs, _, _, _, info = env.step(action)
        sent = sc2.step.call_args.args[0][0]
        self.assertEqual((sent.function, sent.arguments), (SELECT_POINT, [[0], [10, 10]]))
        self.assertEqual(info["action_fn_idx"], SLOT[0])
        self.assertEqual(env._ep_action_counts, {SLOT[0]: 1})

    def test_play_refreshes_the_slot_mask_each_step(self):
        policy = mock.Mock(uses_slot_actions=True)
        client = mock.Mock()
        client.reset.return_value = ("obs", {"step": 0})
        client.step.return_value = ("obs", 0.0, True, {"step": 1})
        with mock.patch.object(play, "_print_summary"):
            play._run_episode(client, policy)
        self.assertEqual(policy.on_episode_start.call_args.kwargs["info"], {"step": 1})


class TestRealPySC2(unittest.TestCase):
    def setUp(self):
        try:
            from pysc2.lib import actions, features, point, units
            from s2clientprotocol import sc2api_pb2 as sc_pb

            features.FeatureUnit  # noqa: B018 - absent from a stubbed pysc2
        except (ImportError, AttributeError):
            self.skipTest("pysc2 not installed")
        self.actions, self.features, self.point, self.units, self.sc_pb = actions, features, point, units, sc_pb

    def observe(self, positions, selected=()):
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
        for i, (x, y) in enumerate(positions):
            u = raw.units.add(
                unit_type=self.units.Terran.Marine,
                alliance=SELF,
                health=45,
                health_max=45,
                is_on_screen=True,
                is_selected=i in selected,
                tag=100 + i,
            )
            u.pos.x, u.pos.y = x, y
        return transform, response, transform.transform_obs(response)

    def run_slot(self, positions, slot, selected=()):
        transform, response, observed = self.observe(positions, selected)
        client = sc2_client.SC2Client(map_name="DefeatZerglingsAndBanelings", obs_spec_preset=SPLIT)
        ts = SimpleNamespace(observation=observed, reward=0.0, last=lambda: False)
        flat, info = client._timestep_to_obs_info(ts)
        call = client._action_to_call(np.array([SLOT[slot], 0.5, 0.5, 0], dtype=np.float32))
        proto = transform.transform_action(response.observation, call)
        obs = dict(zip(get_spec("MoveToBeacon", preset=SPLIT).names, flat))
        return obs, info, np.asarray(observed["feature_units"]), call, proto

    def test_single_unit_slot_clicks_the_unit(self):
        obs, info, rows, call, proto = self.run_slot([(26, 32), (38, 32)], 1, selected={1})
        self.assertEqual(call.function, self.actions.FUNCTIONS.select_point.id)
        click = proto.action_feature_layer.unit_selection_point.selection_screen_coord
        self.assertEqual((click.x, click.y), (rows[1, 12], rows[1, 13]))
        self.assertEqual((obs["own_0_selected"], obs["own_1_selected"]), (0.0, 1.0))
        self.assertEqual(info["available_slot_fn_ids"], set(SLOT[:2]))

    def test_cluster_slot_boxes_its_members(self):
        positions = [(22 + 2 * i, 40 - 2 * i) for i in range(10)] + [(22.5, 39.5), (23, 40)]
        _, _, rows, call, proto = self.run_slot(positions, 0)
        self.assertEqual(call.function, self.actions.FUNCTIONS.select_rect.id)
        box = proto.action_feature_layer.unit_selection_rect.selection_screen_coord[0]
        members = rows[[0, 10, 11]][:, [12, 13]]
        self.assertEqual((box.p0.x, box.p0.y), tuple(members.min(axis=0)))
        self.assertEqual((box.p1.x, box.p1.y), tuple(members.max(axis=0)))
        self.assertFalse(proto.action_feature_layer.unit_selection_rect.selection_add)

    def test_a_recorded_click_still_clones_as_select_point(self):
        call = self.actions.FUNCTIONS.select_point("select", [20, 30])
        with mock.patch.object(sc2_client, "_pysc2_id_to_fn_idx", None):
            action = function_call_to_action(call, screen_size=64)
        self.assertEqual(int(action[0]), 6)


if __name__ == "__main__":
    unittest.main()
