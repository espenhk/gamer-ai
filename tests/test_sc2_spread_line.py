"""Tests for the ``spread_line`` action (issue #691).

Uses the stand-in ``pysc2.lib.actions`` of the slot-selection tests.
"""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
import yaml

import games.sc2.adapter as sc2_adapter
import games.sc2.client as sc2_client
import games.sc2.spread as spread_module
import grid_search
from framework.policies import trainer_state_path
from games.sc2.actions import ALL_FUNCTION_NAMES, FUNCTION_IDS, resolve_fn_subset
from games.sc2.env import SC2Env
from games.sc2.obs_spec import get_spec
from games.sc2.sc2_policies import SC2CMAESPolicy, SC2GeneticPolicy, SC2MultiHeadLinearPolicy
from games.sc2.spread import STALL_STEPS, SpreadLine, SpreadLineParams
from tests.test_sc2_slot_select import ATTACK, MOVE, NO_OP, SELECT_ARMY, SELECT_POINT, SELECT_RECT
from tests.test_sc2_target_orders import _FakePySC2Case, enemy, fn, marine, timestep

SPREAD = "move_attack_spread"
MAP = "DefeatZerglingsAndBanelings"
GRID_CONFIG = os.path.join("games", "sc2", "config", "long_cmaes_dzb_spread.yaml")

#: Marines on the left, enemies on the right; the enemy centroid is (50, 30).
MARINES = [(10, 40), (10, 20), (10, 30)]
WAVE = [(50, 10), (50, 30), (50, 50), (50, 20), (50, 40)]
#: The line stands 18 px short of the enemies, 9 px apart, in the marines' own order.
POINTS = {(10, 20): (32, 21), (10, 30): (32, 30), (10, 40): (32, 39)}


class BattleGame:
    """Stand-in ``SC2Env`` of PySC2: selection and orders; movement on request."""

    def __init__(self, marines=MARINES, enemies=WAVE):
        self.marines = [list(xy) for xy in marines]
        self.enemies = list(enemies)
        self.selected = [False] * len(marines)
        self.ordered = [None] * len(marines)
        self.tags = [100 + i for i in range(len(marines))]
        self.cooldown = 0
        #: Ordered marines advance a pixel per step, as walking units do.
        self.march = False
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
        elif call.function in (MOVE, ATTACK):
            for i, chosen in enumerate(self.selected):
                if chosen:
                    self.ordered[i] = tuple(call.arguments[1])
        if self.march:
            for xy, order in zip(self.marines, self.ordered):
                xy[0] += order is not None
        return [self._timestep()]

    def arrive(self):
        """Every ordered marine reaches its point and is idle again."""
        for i, point in enumerate(self.ordered):
            if point is not None:
                self.marines[i] = list(point)
                self.ordered[i] = None

    def kill(self, i):
        for seq in (self.marines, self.selected, self.ordered, self.tags):
            del seq[i]

    def units(self):
        own = [
            marine(x, y, selected=s, orders=int(o is not None))
            for (x, y), s, o in zip(self.marines, self.selected, self.ordered)
        ]
        return own + [enemy(x, y) for x, y in self.enemies]

    def _timestep(self):
        available = (NO_OP, SELECT_POINT, SELECT_RECT, SELECT_ARMY)
        if any(self.selected):
            available += (MOVE, ATTACK)
        ts = timestep(self.units(), available)
        ts.observation["feature_units"][: len(self.marines), 25] = self.cooldown
        # raw_units carries the unit tags.
        raw = ts.observation["feature_units"].copy()
        raw[:, 29] = self.tags + [500 + i for i in range(len(self.enemies))]
        raw[:, 35] = 1
        ts.observation["raw_units"] = raw
        return ts


class _SpreadCase(_FakePySC2Case):
    def start(self, game=None, **kwargs):
        """An env on a fake game, army selected as by the warmup."""
        self.game = game or BattleGame()
        self.env = SC2Env(map_name=MAP, obs_spec_preset=SPREAD, **kwargs)
        self.env._client._sc2_env = self.game
        self.env.reset()
        self.act("select_army")

    def act(self, name, x=0.5, y=0.5):
        obs, _, _, _, self.info = self.env.step(np.array([fn(name), x, y, 0], dtype=np.float32))
        self.obs = dict(zip(get_spec(MAP, preset=SPREAD).names, obs))
        call = self.game.calls[-1]
        return call.function, [list(a) for a in call.arguments]

    @property
    def available(self):
        return bool(self.info["available_spread_fn_ids"])

    def place_all(self, n=3):
        """Select and move every marine; the ordered ones walk meanwhile, then stop."""
        self.game.march = True
        calls = [self.act("spread_line") for _ in range(2 * n)]
        self.game.march = False
        return calls


class TestFunctionTable(unittest.TestCase):
    def test_spread_line_is_opt_in(self):
        self.assertEqual(fn("spread_line"), len(FUNCTION_IDS) + 20)
        self.assertEqual(resolve_fn_subset("minigame_spread"), (fn("Move_screen"), fn("attack_target_0"), 136))
        self.assertEqual(resolve_fn_subset("all"), tuple(range(len(FUNCTION_IDS))))
        for preset in ("minigame_move", "minigame_split", "minigame_targets"):
            self.assertNotIn(fn("spread_line"), resolve_fn_subset(preset))

    def test_preset_extends_move_attack_targets(self):
        targets = get_spec(MAP, preset="move_attack_targets").names
        spread = get_spec(MAP, preset=SPREAD).names
        self.assertEqual((len(targets), len(spread)), (94, 96))
        self.assertEqual(spread, [*targets, "spread_unplaced", "spread_available"])

    def test_spread_line_needs_the_preset(self):
        for cls in (SC2CMAESPolicy, SC2GeneticPolicy):
            with self.assertRaisesRegex(ValueError, "move_attack_spread"):
                cls(obs_spec=get_spec(MAP, preset="move_attack_targets"), fn_subset="minigame_spread")


class TestSequence(_SpreadCase):
    def test_select_then_move_in_order_along_the_line(self):
        self.start()
        calls = self.place_all()
        expected = []
        for unit in ((10, 20), (10, 30), (10, 40)):
            expected += [(SELECT_POINT, [[0], list(unit)]), (MOVE, [[0], list(POINTS[unit])])]
        self.assertEqual(calls, expected)
        self.assertEqual(self.game.ordered, [POINTS[tuple(m)] for m in MARINES])

    def test_what_the_env_and_observation_report(self):
        self.start()
        self.assertTrue(self.available)
        self.assertEqual((self.obs["spread_unplaced"], self.obs["spread_available"]), (3.0, 1.0))
        self.act("spread_line")
        self.assertEqual(self.info["action_fn_idx"], fn("spread_line"))
        self.assertEqual(self.obs["spread_unplaced"], 3.0)
        self.act("spread_line")
        self.assertEqual(self.obs["spread_unplaced"], 2.0)
        # The move is reported as the order that was sent, with its click.
        self.assertEqual(self.info["action_fn_idx"], fn("Move_screen"))
        self.assertEqual((self.info["action_target_x"], self.info["action_target_y"]), (32 / 63, 21 / 63))
        self.assertEqual(self.env._ep_action_counts[fn("spread_line")], 2)

    def test_holds_while_units_move_then_reselects_the_army_and_is_masked(self):
        self.start()
        self.place_all()
        self.assertEqual(self.obs["spread_unplaced"], 0.0)
        self.assertTrue(self.available)
        self.game.march = True
        for _ in range(2 * STALL_STEPS):
            self.assertEqual(self.act("spread_line"), (NO_OP, []))
            self.assertTrue(self.available)
        self.game.march = False
        self.game.arrive()
        self.act("no_op")
        self.assertTrue(self.available)  # only the last marine is selected
        self.assertEqual(self.act("spread_line"), (SELECT_ARMY, [[0]]))
        self.assertFalse(self.available)
        self.assertEqual(self.obs["spread_available"], 0.0)
        self.act("attack_target_0")
        self.assertTrue(self.available)  # every marine now has an order: wait
        self.assertEqual(self.act("spread_line"), (NO_OP, []))

    def waits(self, steps):
        """Use ``spread_line`` *steps* times; return what was sent."""
        return [self.act("spread_line")[0] for _ in range(steps)]

    def test_orders_that_move_nothing_are_not_waited_for(self):
        self.start()
        self.place_all()
        self.assertEqual(self.waits(STALL_STEPS), [NO_OP] * STALL_STEPS)
        self.assertEqual(self.waits(1), [SELECT_ARMY])
        self.assertFalse(self.available)
        # Moving again counts as busy again.
        self.game.marines[0][0] += 1
        self.act("no_op")
        self.assertTrue(self.available)

    def test_a_unit_firing_in_place_is_waited_for(self):
        self.start()
        self.game.cooldown = 10
        self.place_all()
        self.assertEqual(self.waits(3 * STALL_STEPS), [NO_OP] * (3 * STALL_STEPS))
        self.assertTrue(self.available)
        self.game.cooldown = 0
        self.assertEqual(self.waits(STALL_STEPS), [NO_OP] * STALL_STEPS)
        self.assertEqual(self.waits(1), [SELECT_ARMY])

    def test_standing_idle_does_not_count_towards_a_stall(self):
        self.start()
        self.place_all()
        self.game.arrive()
        for _ in range(3 * STALL_STEPS):
            self.act("no_op")
        self.act("select_army")
        self.act("attack_target_0")
        self.assertTrue(self.available)

    def test_the_stall_count_is_cleared_by_a_new_wave_and_a_new_episode(self):
        self.start()
        self.place_all()
        self.waits(STALL_STEPS - 2)
        spread = self.env._client._unit_slots.spread
        self.assertGreater(spread._still, 0)
        self.game.enemies = []
        self.act("no_op")
        self.game.enemies = list(WAVE)
        self.act("no_op")
        self.assertEqual(spread._still, 0)
        self.act("no_op")
        self.env.reset()
        self.assertEqual(spread._still, 0)

    def test_the_cooldown_column_is_pysc2s(self):
        self.assertEqual(spread_module._WEAPON_COOLDOWN, sc2_client._FU.weapon_cooldown)

    def test_without_hold_the_army_is_reselected_at_once(self):
        self.start(spread_line_params={"hold": False})
        self.place_all()
        self.assertEqual(self.act("spread_line"), (SELECT_ARMY, [[0]]))
        self.assertFalse(self.available)

    def test_distances_are_configurable(self):
        self.start(spread_line_params={"standoff_px": 10, "gap_px": 4})
        self.place_all()
        self.assertEqual(self.game.ordered, [(40, 34), (40, 26), (40, 30)])

    def test_another_order_between_select_and_move_selects_the_unit_again(self):
        self.start()
        self.act("spread_line")
        self.act("select_army")
        self.assertEqual(self.obs["spread_unplaced"], 3.0)
        self.assertEqual(self.act("spread_line"), (SELECT_POINT, [[0], [10, 20]]))
        self.act("no_op")  # no_op keeps the selection, so the move still follows
        self.assertEqual(self.act("spread_line"), (MOVE, [[0], [32, 21]]))

    def test_a_unit_that_dies_is_skipped(self):
        self.start()
        self.act("spread_line")  # selects the marine at (10, 20), index 1
        self.game.kill(1)
        self.act("no_op")
        self.assertEqual(self.obs["spread_unplaced"], 2.0)
        self.assertEqual(self.act("spread_line"), (SELECT_POINT, [[0], [10, 30]]))

    def test_a_linear_policy_reproduces_the_scripted_spread(self):
        """A bias on spread_line over attack_target_0: spread when available, else attack."""
        self.start()
        self.game.march = True
        spec = get_spec(MAP, preset=SPREAD)
        ids = resolve_fn_subset("minigame_spread")
        weights = np.zeros((len(ids), spec.dim), dtype=np.float32)
        constant = spec.names.index("available_fn_0")
        weights[ids.index(fn("spread_line")), constant] = 2.0
        weights[ids.index(fn("attack_target_0")), constant] = 1.0
        policy = SC2MultiHeadLinearPolicy(spec, weights, np.zeros((2, spec.dim)), fn_ids=ids)
        chosen = []
        for step in range(10):
            policy.update(None, None, 0.0, None, False, info=self.info)
            name = ALL_FUNCTION_NAMES[int(policy(np.array(list(self.obs.values())))[0])]
            chosen.append(name)
            self.act(name)
            if step == 6:
                self.game.arrive()
                self.act("no_op")
        self.assertEqual(chosen, ["spread_line"] * 8 + ["attack_target_0", "spread_line"])
        self.assertEqual([c.function for c in self.game.calls[-3:]], [SELECT_ARMY, ATTACK, NO_OP])


class TestResets(_SpreadCase):
    def test_a_new_wave_plans_again(self):
        self.start()
        self.place_all()
        self.game.arrive()
        self.game.enemies = []
        self.act("no_op")
        self.assertTrue(self.available)  # between waves: wait
        self.assertEqual(self.act("spread_line"), (NO_OP, []))
        self.assertEqual(self.obs["spread_unplaced"], 0.0)
        self.game.enemies = [(5, y) for _, y in WAVE]
        self.act("no_op")
        self.assertEqual(self.obs["spread_unplaced"], 3.0)
        self.assertEqual(self.act("spread_line")[0], SELECT_POINT)
        self.assertEqual(self.act("spread_line")[1][1][0], 23)  # 18 px on the marines' side

    def test_kills_and_a_few_returning_enemies_are_not_a_new_wave(self):
        self.start()
        self.place_all()
        for enemies in (WAVE[:2], WAVE[:5]):  # 2 after 5, then a rise of exactly 3
            self.game.enemies = enemies
            self.act("no_op")
            self.assertEqual(self.obs["spread_unplaced"], 0.0)

    def test_state_is_cleared_between_episodes(self):
        self.start()
        self.act("spread_line")
        self.env.reset()
        spread = self.env._client._unit_slots.spread
        self.assertEqual((spread._queue, spread._pending), (None, None))
        self.assertEqual(spread.unplaced, 3)
        # The army is still selected in the fake game; no stale move is sent.
        self.assertEqual(self.act("spread_line")[0], SELECT_POINT)

    def test_the_queue_is_bounded_by_the_units_on_screen(self):
        self.start()
        for wave in range(20):
            self.game.enemies = []
            self.act("no_op")
            self.game.enemies = list(WAVE)
            self.act("no_op")
            self.act("spread_line")
            spread = self.env._client._unit_slots.spread
            self.assertLessEqual(len(spread._queue), len(MARINES), wave)
            self.assertEqual(len(spread._own), len(MARINES))

    def test_units_without_a_tag_are_not_planned(self):
        spread = SpreadLine()
        spread.observe(np.array(BattleGame().units()), np.zeros(8, dtype=np.int64))
        self.assertEqual(spread.next_order(), ("select_army", None))


class TestOtherPresetsUnchanged(_SpreadCase):
    def test_no_spread_state_or_info_without_the_preset(self):
        client = self.make_client("move_attack_targets", map_name=MAP)
        _, info = client._timestep_to_obs_info(timestep(BattleGame().units()))
        self.assertIsNone(client._unit_slots.spread)
        self.assertNotIn("available_spread_fn_ids", info)
        self.assertEqual(self.call("spread_line").function, NO_OP)

    def test_self_play_players_have_their_own_state(self):
        client = sc2_client.SC2Client(map_name=MAP, obs_spec_preset=SPREAD)
        self.assertIsNot(client._unit_slots.spread, client._opponent_unit_slots.spread)


class TestConfig(unittest.TestCase):
    def test_params_are_validated(self):
        self.assertEqual(SpreadLineParams.from_config(None), SpreadLineParams(18.0, 9.0, True))
        for bad in ({"gap": 3}, {"gap_px": 0}, {"standoff_px": "18"}, {"hold": 1}, [18]):
            with self.assertRaisesRegex(ValueError, "spread_line_params"):
                SpreadLineParams.from_config(bad)

    def _spec(self, map_name, **training):
        params = {
            "map_name": map_name,
            "policy_type": "sc2_cmaes",
            "obs_spec_preset": SPREAD,
            "in_game_episode_s": 60.0,
            "policy_params": {"fn_subset": "minigame_spread"},
            **training,
        }
        with tempfile.TemporaryDirectory() as tmp:
            return sc2_adapter.SC2Adapter().build_game_spec("x", tmp, f"{tmp}/w.yaml", f"{tmp}/r.yaml", params, None)

    def test_adapter_passes_the_params_to_the_env(self):
        spec = self._spec(MAP, spread_line_params={"gap_px": 7})
        self.assertEqual(spec.make_env_fn._kwargs["spread_line_params"], {"gap_px": 7})

    def test_adapter_rejects_bad_params_and_maps_without_enemies(self):
        with self.assertRaisesRegex(ValueError, "spread_line_params"):
            self._spec(MAP, spread_line_params={"gap_px": -1})
        for map_name in ("CollectMineralShards", "MoveToBeacon", "BuildMarines", "CollectMineralsAndGas"):
            with self.assertRaisesRegex(ValueError, "spread_line"):
                self._spec(map_name)

    def test_grid_config_builds_and_resumes(self):
        with open(GRID_CONFIG) as handle:
            raw = yaml.safe_load(handle)
        for section in ("training_params", "reward_params"):
            for key, value in raw[section].items():
                self.assertNotIsInstance(value, list, key)  # scripts/long_run.py needs one combination
        _, game, _, training, reward, _, _ = grid_search._load_grid_config(GRID_CONFIG)
        combos, _ = grid_search._expand_grid(training, reward)
        self.assertEqual((game, len(combos)), ("sc2", 1))
        params = combos[0]["training_params"]
        spec = get_spec(params["map_name"], preset=params["obs_spec_preset"])
        policy_params = {**params["policy_params"], "population_size": 4, "seed": 1}
        build = dict(obs_spec=spec, head_names=None, discrete_actions=None, policy_params=policy_params)
        with tempfile.TemporaryDirectory() as tmp:
            path = f"{tmp}/policy_weights.yaml"
            policy = SC2CMAESPolicy._construct_or_resume(weights_file=path, re_initialize=False, **build)
            self.assertEqual(len(policy._mean), (3 + 2) * 96)
            offspring = policy.sample_population()
            policy.update_distribution([float(i) for i in range(len(offspring))])
            policy.save(path)
            policy.save_trainer_state(trainer_state_path(path))
            resumed = SC2CMAESPolicy._construct_or_resume(weights_file=path, re_initialize=False, **build)
            np.testing.assert_array_equal(resumed._mean, policy._mean)


if __name__ == "__main__":
    unittest.main()
