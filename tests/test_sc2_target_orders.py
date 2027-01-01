"""Tests for the ``move_target_*`` / ``attack_target_*`` actions (issue #649).

Most tests use a stand-in ``pysc2.lib.actions`` so they run without PySC2.
``TestRealPySC2`` drives PySC2's own feature transform, in both directions,
and is skipped when PySC2 is not installed.

Ids and names are looked up at run time, so the module imports without them.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import games.sc2.client as sc2_client
from framework.policies import trainer_state_path
from games.sc2 import play
from games.sc2.actions import ALL_FUNCTION_NAMES, FUNCTION_IDS, resolve_fn_subset
from games.sc2.env import SC2Env
from games.sc2.obs_spec import get_spec
from games.sc2.sc2_policies import SC2CMAESPolicy, SC2GeneticPolicy, SC2MultiHeadLinearPolicy
from tests.test_sc2_slot_select import ATTACK, MOVE, NO_OP, SELECT_ARMY, SELECT_POINT, SELECT_RECT, fake_pysc2

SELF, NEUTRAL, ENEMY = 1, 3, 4
MARINE, SHARD, BANELING = 48, 1680, 9
TARGETS = "move_attack_targets"
MAP = "CollectMineralShards"
#: Attack orders are masked on MAP (issue #667), so they are tested on this one.
COMBAT_MAP = "DefeatZerglingsAndBanelings"
AVAILABLE = (NO_OP, SELECT_POINT, SELECT_RECT, SELECT_ARMY, MOVE, ATTACK)
TWO_MARINES = ["no_op", "select_army", "select_slot_0", "select_slot_1", "move_target_0", "move_target_1"]


def fn(name):
    return {v: k for k, v in ALL_FUNCTION_NAMES.items()}[name]


def unit(x, y, alliance=SELF, selected=False, orders=0, unit_type=MARINE):
    row = np.zeros(46, dtype=np.int64)
    row[[0, 1, 7, 12, 13, 17, 26]] = unit_type, alliance, 255, x, y, int(selected), orders
    return row


def marine(x, y, **kwargs):
    return unit(x, y, **kwargs)


def shard(x, y):
    return unit(x, y, alliance=NEUTRAL, unit_type=SHARD)


def enemy(x, y):
    return unit(x, y, alliance=ENEMY, unit_type=BANELING)


def timestep(units, available=AVAILABLE):
    rows = np.array(units) if units else np.zeros((0, 46), dtype=np.int64)
    observation = {"feature_units": rows, "available_actions": np.array(available)}
    return SimpleNamespace(observation=observation, reward=0.0, last=lambda: False)


class ShardGame:
    """Stand-in ``SC2Env`` of PySC2: selection and orders, no movement."""

    def __init__(self, marines, shards):
        self.marines = [list(xy) for xy in marines]
        self.shards = list(shards)
        self.selected = [False] * len(marines)
        self.ordered = [None] * len(marines)
        self.calls = []

    def reset(self):
        return [self._timestep()]

    def step(self, calls):
        call = calls[0]
        self.calls.append(call)
        if call.function == SELECT_ARMY:
            self.selected = [True] * len(self.marines)
        elif call.function == SELECT_POINT:
            self.selected = [xy == list(call.arguments[1]) for xy in self.marines]
        elif call.function == MOVE:
            for i, chosen in enumerate(self.selected):
                if chosen:
                    self.ordered[i] = tuple(call.arguments[1])
        return [self._timestep()]

    def arrive(self, i):
        """Marine *i* reaches its shard: the shard is gone and the marine idle."""
        self.marines[i] = list(self.ordered[i])
        self.shards.remove(self.ordered[i])
        self.ordered[i] = None

    def _timestep(self):
        units = [
            marine(x, y, selected=s, orders=int(o is not None))
            for (x, y), s, o in zip(self.marines, self.selected, self.ordered)
        ]
        available = AVAILABLE if any(self.selected) else (NO_OP, SELECT_POINT, SELECT_RECT, SELECT_ARMY)
        return timestep(units + [shard(*xy) for xy in self.shards], available)

    def clicks(self):
        return [tuple(c.arguments[1]) for c in self.calls if c.function == MOVE]


class _FakePySC2Case(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(sys.modules, fake_pysc2())
        patcher.start()
        self.addCleanup(patcher.stop)
        cache = mock.patch.object(sc2_client, "_pysc2_id_to_fn_idx", None)
        cache.start()
        self.addCleanup(cache.stop)

    def make_client(self, preset=TARGETS, map_name=MAP):
        self.client = sc2_client.SC2Client(map_name=map_name, obs_spec_preset=preset)
        return self.client

    def observe(self, units, preset=TARGETS, **kwargs):
        if getattr(self, "client", None) is None:
            self.make_client(preset)
        flat, info = self.client._timestep_to_obs_info(timestep(units, **kwargs))
        return dict(zip(get_spec(MAP, preset=preset).names, flat)), info

    def call(self, name, x=0.5, y=0.5):
        return self.client._action_to_call(np.array([fn(name), x, y, 0], dtype=np.float32))

    def target_pixel(self, obs, rank=0):
        return tuple(int(round((obs[f"target_{rank}_{a}"] + 1) / 2 * 63)) for a in "xy")


class TestFunctionTable(unittest.TestCase):
    def test_target_actions_are_opt_in(self):
        names = [f"{kind}_target_{j}" for kind in ("move", "attack") for j in range(5)]
        ids = [fn(n) for n in names]
        self.assertEqual(ids, list(range(len(FUNCTION_IDS) + 10, len(FUNCTION_IDS) + 20)))
        self.assertEqual(resolve_fn_subset("minigame_targets"), (*resolve_fn_subset("minigame_split"), *ids))
        self.assertEqual(resolve_fn_subset("all"), tuple(range(len(FUNCTION_IDS))))

    def test_preset_extends_move_attack_split(self):
        split = get_spec(MAP, preset="move_attack_split").names
        targets = get_spec(MAP, preset=TARGETS).names
        self.assertEqual((len(split), len(targets)), (84, 94))
        self.assertEqual(targets[:84], split)
        self.assertEqual(targets[84:], [f"own_{i}_busy" for i in range(10)])

    def test_target_actions_need_the_preset(self):
        for preset in ("move_attack", "move_attack_split"):
            for cls in (SC2CMAESPolicy, SC2GeneticPolicy):
                with self.assertRaisesRegex(ValueError, "move_attack_targets"):
                    cls(obs_spec=get_spec(MAP, preset=preset), fn_subset="minigame_targets")


class TestRanking(_FakePySC2Case):
    #: Two marines, one shard beside each, the left one closer to its marine.
    UNITS = staticmethod(
        lambda **sel: [
            marine(10, 30, selected=sel.get("left", False)),
            marine(50, 30, selected=sel.get("right", False)),
            shard(13, 30),
            shard(45, 30),
        ]
    )

    def test_targets_are_ranked_from_the_selected_units(self):
        obs, _ = self.observe(self.UNITS(right=True))
        self.assertEqual(self.target_pixel(obs, 0), (45, 30))
        self.assertEqual(self.target_pixel(obs, 1), (13, 30))
        obs, _ = self.observe(self.UNITS(left=True))
        self.assertEqual(self.target_pixel(obs, 0), (13, 30))

    def test_with_all_or_none_selected_any_own_unit_counts(self):
        for selection in ({}, {"left": True, "right": True}):
            obs, _ = self.observe(self.UNITS(**selection))
            self.assertEqual(self.target_pixel(obs, 0), (13, 30))

    def test_move_attack_split_ranking_is_unchanged(self):
        obs, info = self.observe(self.UNITS(right=True), preset="move_attack_split")
        self.assertEqual(self.target_pixel(obs, 0), (13, 30))
        self.assertNotIn("available_target_fn_ids", info)

    def test_busy_share_per_slot(self):
        obs, _ = self.observe([marine(10, 10, orders=1), marine(40, 10)])
        self.assertEqual((obs["own_0_busy"], obs["own_1_busy"]), (1.0, 0.0))

    def test_a_cluster_reports_the_share_that_is_busy(self):
        # Ten lone marines far apart plus two next to the first: slot 0 holds three.
        lone = [marine(2 + 6 * i, 2 + 6 * i) for i in range(1, 10)]
        cluster = [marine(2, 2, orders=1), marine(4, 2), marine(2, 5)]
        obs, _ = self.observe(cluster + lone)
        self.assertEqual(obs["own_0_count"], 3.0)
        self.assertAlmostEqual(float(obs["own_0_busy"]), 1 / 3, places=6)

    def test_replay_extraction_ranks_the_same_way(self):
        units = self.UNITS(right=True)
        live, _ = self.observe(units)
        state = sc2_client._ObsExtractState(neutral_targets=True)
        state.unit_type_lookup = {}
        _, feats = sc2_client.extract_flat_obs(timestep(units), get_spec(MAP, preset=TARGETS).names, state=state)
        for name in ("target_0_x", "target_1_x", "own_1_selected", "own_1_busy"):
            self.assertAlmostEqual(feats[name], float(live[name]), places=6)


class TestMask(_FakePySC2Case):
    def targets(self, info):
        return {ALL_FUNCTION_NAMES[i] for i in info["available_target_fn_ids"]}

    def test_only_present_targets_are_available(self):
        self.make_client(map_name=COMBAT_MAP)
        _, info = self.observe([marine(10, 10, selected=True), enemy(20, 20), enemy(30, 30)])
        self.assertEqual(self.targets(info), {f"{k}_target_{j}" for k in ("move", "attack") for j in range(2)})
        self.assertFalse(info["available_target_fn_ids"] & info["available_fn_ids"])
        _, info = self.observe([marine(10, 10, selected=True)])
        self.assertEqual(info["available_target_fn_ids"], set())

    def test_orders_follow_pysc2_availability(self):
        units = [marine(10, 10), shard(20, 20)]
        _, info = self.observe(units, available=(NO_OP, SELECT_ARMY))
        self.assertEqual(info["available_target_fn_ids"], set())
        _, info = self.observe(units, available=(NO_OP, MOVE))
        self.assertEqual(self.targets(info), {"move_target_0"})

    def test_policy_never_picks_an_absent_target(self):
        spec = get_spec(MAP, preset=TARGETS)
        ids = resolve_fn_subset("minigame_targets")
        constant = spec.names.index("available_fn_0")
        weights = np.zeros((len(ids), spec.dim), dtype=np.float32)
        weights[ids.index(fn("move_target_3")), constant] = 10.0
        weights[ids.index(fn("move_target_0")), constant] = 5.0
        policy = SC2MultiHeadLinearPolicy(spec, weights, np.zeros((2, spec.dim)), fn_ids=ids)
        obs = np.zeros(spec.dim, dtype=np.float32)
        obs[constant] = 1.0
        _, info = self.observe([marine(10, 10, selected=True), shard(20, 20)])
        policy.on_episode_start(info=info)
        self.assertEqual(policy(obs)[0], fn("move_target_0"))
        _, info = self.observe([marine(10, 10, selected=True)] + [shard(20 + i, 20) for i in range(4)])
        policy.update(obs, None, 0.0, obs, False, info=info)
        self.assertEqual(policy(obs)[0], fn("move_target_3"))


class TestTranslation(_FakePySC2Case):
    def test_move_and_attack_click_the_target_and_ignore_xy(self):
        self.make_client(map_name=COMBAT_MAP)
        self.observe([marine(10, 10, selected=True), unit(40, 21, alliance=ENEMY, unit_type=BANELING)])
        for name, sent, fn_idx in (("move_target_0", MOVE, 2), ("attack_target_0", ATTACK, 3)):
            call = self.call(name, x=0.9, y=0.9)
            self.assertEqual((call.function, call.arguments), (sent, [[0], [40, 21]]))
            self.assertEqual(self.client.last_fn_idx, fn_idx)
            self.assertEqual(self.client.last_target_xy, (40 / 63, 21 / 63))
        self.call("select_army")
        self.assertIsNone(self.client.last_target_xy)

    def test_absent_target_is_no_op(self):
        self.observe([marine(10, 10, selected=True), shard(20, 20)])
        call = self.call("move_target_1")
        self.assertEqual((call.function, call.arguments), (NO_OP, []))
        self.assertEqual(self.client.last_fn_idx, 0)

    def test_unavailable_order_is_no_op(self):
        self.make_client(map_name=COMBAT_MAP)
        # PySC2 raises ValueError for an unavailable function, so none may be sent.
        self.observe([marine(10, 10, selected=True), enemy(20, 20)], available=(NO_OP, SELECT_ARMY))
        for name in ("move_target_0", "attack_target_0"):
            call = self.call(name)
            self.assertEqual((call.function, call.arguments), (NO_OP, []))
            self.assertEqual(self.client.last_fn_idx, 0)
            self.assertIsNone(self.client.last_target_xy)

    def test_targets_are_forgotten_when_no_unit_is_on_screen(self):
        self.observe([marine(10, 10, selected=True), shard(20, 20)])
        _, info = self.observe([])
        self.assertEqual(info["available_target_fn_ids"], set())
        self.assertEqual(self.call("move_target_0").function, NO_OP)

    def test_targets_are_forgotten_with_the_episode(self):
        client = self.make_client()
        client._sc2_env = ShardGame([(10, 10)], [(20, 20)])
        client.reset()
        client._sc2_env = ShardGame([(10, 10)], [])
        client.reset()
        self.assertEqual(self.call("move_target_0").function, NO_OP)

    def test_self_play_opponent_uses_its_own_targets(self):
        client = sc2_client.SC2Client(
            map_name="DefeatZerglingsAndBanelings",
            obs_spec_preset=TARGETS,
            self_play=True,
            opponent_policy=lambda obs: np.array([fn("move_target_0"), 0.5, 0.5, 0], dtype=np.float32),
        )
        client._sc2_env = mock.Mock()
        both = [
            timestep([marine(10, 10), unit(20, 10, alliance=ENEMY)]),
            timestep([marine(50, 40), unit(40, 40, alliance=ENEMY)]),
        ]
        client._sc2_env.reset.return_value = both
        client._sc2_env.step.return_value = both
        client.reset()
        client.step(np.array([fn("move_target_0"), 0.5, 0.5, 0], dtype=np.float32))
        own, opponent = client._sc2_env.step.call_args.args[0]
        self.assertEqual(own.arguments, [[0], [20, 10]])
        self.assertEqual(opponent.arguments, [[0], [40, 40]])
        self.assertEqual(client.last_target_xy, (20 / 63, 10 / 63))


class TestSplitting(_FakePySC2Case):
    def start(self, shards=((14, 32), (46, 32), (30, 5))):
        env = SC2Env(map_name=MAP, obs_spec_preset=TARGETS)
        game = ShardGame([(10, 32), (50, 32)], shards)
        env._client._sc2_env = game
        obs, info = env.reset()
        obs, _, _, _, info = env.step(np.array([fn("select_army"), 0.5, 0.5, 0], dtype=np.float32))
        return env, game, obs, info

    def test_two_marines_are_sent_to_different_shards(self):
        env, game, _, _ = self.start()
        for name in ("select_slot_0", "move_target_0", "select_slot_1", "move_target_0"):
            _, _, _, _, info = env.step(np.array([fn(name), 0.5, 0.5, 0], dtype=np.float32))
        self.assertEqual(game.clicks(), [(14, 32), (46, 32)])
        self.assertEqual(game.ordered, [(14, 32), (46, 32)])
        # Reward shaping sees the order and the click that were sent.
        self.assertEqual(info["action_fn_idx"], 2)
        self.assertEqual((info["action_target_x"], info["action_target_y"]), (46 / 63, 32 / 63))
        self.assertEqual(env._ep_action_counts[fn("move_target_0")], 2)

    def test_a_linear_policy_can_express_the_split(self):
        """Hand-set weights: pick an idle marine, send it to its nearest shard."""
        env, game, obs, info = self.start()
        spec = env._client._spec
        ids = resolve_fn_subset(TWO_MARINES)
        weights = np.zeros((len(ids), spec.dim), dtype=np.float32)

        def put(row, name, value):
            weights[ids.index(fn(row)), spec.names.index(name)] = value

        put("move_target_0", "available_fn_0", 16.0)
        for i in range(2):
            put("move_target_0", f"own_{i}_selected", -5.0)
            put("move_target_0", f"own_{i}_busy", -2.0)
            put(f"select_slot_{i}", "available_fn_0", 10.0)
            put(f"select_slot_{i}", f"own_{i}_busy", -10.0)
            put(f"select_slot_{i}", f"own_{i}_selected", -2.0)
        policy = SC2MultiHeadLinearPolicy(spec, weights, np.zeros((2, spec.dim)), fn_ids=ids)

        def run(steps):
            nonlocal obs, info
            chosen = []
            for _ in range(steps):
                policy.update(obs, None, 0.0, obs, False, info=info)
                action = policy(obs)
                chosen.append(ALL_FUNCTION_NAMES[int(action[0])])
                obs, _, _, _, info = env.step(action)
            return chosen

        self.assertEqual(run(4), ["select_slot_0", "move_target_0", "select_slot_1", "move_target_0"])
        self.assertEqual(game.ordered, [(14, 32), (46, 32)])
        game.arrive(0)
        obs, _, _, _, info = env.step(np.array([0, 0.5, 0.5, 0], dtype=np.float32))
        self.assertEqual(run(2), ["select_slot_0", "move_target_0"])
        self.assertEqual(game.clicks(), [(14, 32), (46, 32), (30, 5)])

    def test_episode_names_and_categories(self):
        env, _, _, _ = self.start()
        env._max_episode_time_s = -1.0
        _, _, _, truncated, info = env.step(np.array([fn("attack_target_0"), 0.5, 0.5, 0], dtype=np.float32))
        self.assertTrue(truncated)
        key = fn("attack_target_0")
        self.assertEqual(info["episode_action_name_map"][key], "attack_target_0")
        self.assertEqual(info["episode_action_category_map"][key], "attack")


class TestPolicyFiles(_FakePySC2Case):
    def test_cmaes_saves_and_resumes(self):
        spec = get_spec(MAP, preset=TARGETS)
        params = {"fn_subset": TWO_MARINES, "population_size": 4, "seed": 1}
        build = dict(obs_spec=spec, head_names=None, discrete_actions=None, policy_params=params)
        with tempfile.TemporaryDirectory() as tmp:
            path = f"{tmp}/policy_weights.yaml"
            policy = SC2CMAESPolicy._construct_or_resume(weights_file=path, re_initialize=False, **build)
            offspring = policy.sample_population()
            policy.update_distribution([float(i) for i in range(len(offspring))])
            policy.save(path)
            policy.save_trainer_state(trainer_state_path(path))
            resumed = SC2CMAESPolicy._construct_or_resume(weights_file=path, re_initialize=False, **build)
            np.testing.assert_array_equal(resumed._champion.to_flat(), policy._champion.to_flat())
            np.testing.assert_array_equal(resumed._mean, policy._mean)
            self.assertEqual(len(resumed._mean), (6 + 2) * 94)
            build["policy_params"] = {**params, "fn_subset": "minigame_targets"}
            with self.assertRaises(ValueError):
                SC2CMAESPolicy._construct_or_resume(weights_file=path, re_initialize=False, **build)

    def test_genetic_saves_and_resumes(self):
        spec = get_spec(MAP, preset=TARGETS)
        champion = SC2MultiHeadLinearPolicy(spec, fn_ids="minigame_targets")
        with tempfile.TemporaryDirectory() as tmp:
            path = f"{tmp}/policy_weights.yaml"
            champion.save(path)
            policy = SC2GeneticPolicy._construct_or_resume(
                obs_spec=spec,
                head_names=None,
                discrete_actions=None,
                weights_file=path,
                policy_params={"fn_subset": "minigame_targets", "population_size": 4},
                re_initialize=False,
            )
        self.assertEqual(len(policy._champion.to_flat()), (24 + 2) * 94)
        np.testing.assert_array_equal(policy._champion.to_flat(), champion.to_flat())

    def test_play_refreshes_the_target_mask(self):
        spec = get_spec(MAP, preset=TARGETS)
        policy = SC2MultiHeadLinearPolicy(spec, fn_ids=["no_op", "move_target_0"])
        client = mock.Mock()
        client.reset.return_value = (np.zeros(spec.dim), {})
        client.step.return_value = (np.zeros(spec.dim), 0.0, True, {"step": 1})
        with mock.patch.object(play, "_print_summary"), mock.patch.object(policy, "on_episode_start") as start:
            play._run_episode(client, policy)
        self.assertEqual(start.call_args.kwargs["info"], {"step": 1})


class TestRealPySC2(unittest.TestCase):
    def setUp(self):
        try:
            from pysc2.lib import actions, features, point, units
            from s2clientprotocol import sc2api_pb2 as sc_pb

            features.FeatureUnit  # noqa: B018 - absent from a stubbed pysc2
        except (ImportError, AttributeError):
            self.skipTest("pysc2 not installed")
        self.actions, self.features, self.point, self.units, self.sc_pb = actions, features, point, units, sc_pb

    def test_two_marines_click_two_shards(self):
        interface = self.features.AgentInterfaceFormat(
            feature_dimensions=self.features.Dimensions(screen=64, minimap=64),
            use_feature_units=True,
            use_raw_units=True,
            camera_width_world_units=24,
        )
        transform = self.features.Features(interface, map_size=self.point.Point(64, 64))
        client = sc2_client.SC2Client(map_name=MAP, obs_spec_preset=TARGETS)
        names = get_spec(MAP, preset=TARGETS).names
        clicks, shard_pixels = [], set()
        for chosen in (0, 1):
            response = self.sc_pb.ResponseObservation()
            raw = response.observation.raw_data
            raw.player.camera.x = raw.player.camera.y = 32
            for i, x in enumerate((24, 40)):
                u = raw.units.add(unit_type=self.units.Terran.Marine, alliance=SELF, health=45, health_max=45)
                u.pos.x, u.pos.y = x, 32
                u.tag, u.is_on_screen, u.is_selected = 100 + i, True, i == chosen
                if i == 0 and chosen == 1:
                    u.orders.add(ability_id=16)  # the left marine is on its way
            for i, x in enumerate((26, 38)):
                u = raw.units.add(unit_type=SHARD, alliance=NEUTRAL)
                u.pos.x, u.pos.y = x, 32
                u.tag, u.is_on_screen = 200 + i, True
            observed = transform.transform_obs(response)
            ts = SimpleNamespace(observation=observed, reward=0.0, last=lambda: False)
            flat, info = client._timestep_to_obs_info(ts)
            obs = dict(zip(names, flat))
            rows = np.asarray(observed["feature_units"])
            shard_pixels = {(int(r[12]), int(r[13])) for r in rows if r[1] == NEUTRAL}
            self.assertEqual((obs["own_0_busy"], obs["own_1_busy"]), (float(chosen), 0.0))
            action = np.array([fn("move_target_0"), 0.5, 0.5, 0], dtype=np.float32)
            with mock.patch.object(client, "_available_actions", None):
                call = client._action_to_call(action)
            self.assertEqual(call.function, self.actions.FUNCTIONS.Move_screen.id)
            proto = transform.transform_action(response.observation, call, skip_available=True)
            where = proto.action_feature_layer.unit_command.target_screen_coord
            clicks.append((where.x, where.y))
        self.assertEqual(clicks, sorted(shard_pixels))
        self.assertNotEqual(clicks[0], clicks[1])


if __name__ == "__main__":
    unittest.main()
