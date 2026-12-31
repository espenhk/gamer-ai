"""Attack orders on neutral-target maps and the all-zero start (issue #667).

Uses the stand-in ``pysc2.lib.actions`` and game of the target-order tests.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

import numpy as np

import games.sc2.adapter as sc2_adapter
import games.sc2.client as sc2_client
from games.sc2.actions import ALL_FUNCTION_NAMES, resolve_fn_subset
from games.sc2.env import SC2Env
from games.sc2.obs_spec import get_spec
from games.sc2.sc2_policies import SC2CMAESPolicy, SC2MultiHeadLinearPolicy
from tests.test_sc2_slot_select import ATTACK, MOVE, NO_OP
from tests.test_sc2_target_orders import TARGETS, ShardGame, _FakePySC2Case, fn, marine, shard

CMS = "CollectMineralShards"
UNITS = [marine(10, 10, selected=True), shard(20, 20)]
ATTACKS = {"Attack_screen", "Attack_minimap", *(f"attack_target_{j}" for j in range(5))}


def names(ids):
    return {ALL_FUNCTION_NAMES[i] for i in ids}


class TestMaskedIds(unittest.TestCase):
    def test_only_neutral_target_maps_mask_the_attacks(self):
        for map_name in ("MoveToBeacon", CMS):
            self.assertEqual(names(sc2_client.masked_fn_ids(map_name)), ATTACKS)
        for map_name in ("DefeatRoaches", "DefeatZerglingsAndBanelings", "Simple64"):
            self.assertEqual(sc2_client.masked_fn_ids(map_name), frozenset())


class TestClientMask(_FakePySC2Case):
    def test_attacks_are_not_offered(self):
        _, info = self.observe(UNITS)
        self.assertFalse(names(info["available_fn_ids"] | info["available_target_fn_ids"]) & ATTACKS)
        self.assertIn(fn("Move_screen"), info["available_fn_ids"])
        self.assertIn(fn("move_target_0"), info["available_target_fn_ids"])

    def test_an_attack_that_arrives_anyway_is_no_op(self):
        self.observe(UNITS)
        for name in ("Attack_screen", "attack_target_0"):
            self.assertEqual(self.call(name).function, NO_OP, name)
            self.assertEqual(self.client.last_fn_idx, 0)
            self.assertIsNone(self.client.last_target_xy)
        self.assertEqual(self.call("move_target_0").function, MOVE)

    def test_a_blocked_attack_does_not_trigger_a_selection(self):
        self.observe([marine(10, 10), shard(20, 20)])
        action = np.array([fn("Attack_screen"), 0.5, 0.5, 0], dtype=np.float32)
        executed, deferred = self.client._resolve_action(action)
        self.assertEqual((int(executed[0]), deferred), (fn("Attack_screen"), None))

    def test_extreme_random_never_samples_an_attack(self):
        self.observe(UNITS)
        sampled = {ALL_FUNCTION_NAMES[int(self.client._sample_extreme_random_action()[0])] for _ in range(200)}
        self.assertFalse(sampled & ATTACKS)

    def test_attacks_stay_on_combat_maps(self):
        client = sc2_client.SC2Client(map_name="DefeatRoaches", obs_spec_preset=TARGETS)
        _, info = client._timestep_to_obs_info(self._combat_timestep())
        self.assertIn(fn("Attack_screen"), info["available_fn_ids"])
        self.assertIn(fn("attack_target_0"), info["available_target_fn_ids"])
        action = np.array([fn("Attack_screen"), 0.5, 0.5, 0], dtype=np.float32)
        self.assertEqual(client._action_to_call(action).function, ATTACK)

    @staticmethod
    def _combat_timestep():
        from tests.test_sc2_target_orders import ENEMY, timestep, unit

        return timestep([marine(10, 10, selected=True), unit(20, 20, alliance=ENEMY)])


class TestZeroWeights(_FakePySC2Case):
    def _policy(self, fn_subset, fn_weights=None):
        spec = get_spec(CMS, preset=TARGETS)
        ids = resolve_fn_subset(fn_subset)
        weights = np.zeros((len(ids), spec.dim), dtype=np.float32) if fn_weights is None else fn_weights
        return SC2MultiHeadLinearPolicy(spec, weights, np.zeros((2, spec.dim)), fn_ids=ids)

    def _act(self, policy, available=None):
        policy._available_fn_ids = available
        action = policy(np.zeros(policy._obs_spec.dim, dtype=np.float32))
        return ALL_FUNCTION_NAMES[int(action[0])]

    def test_tie_goes_to_a_movement_function(self):
        self.assertEqual(self._act(self._policy("minigame_move")), "Move_screen")
        self.assertEqual(self._act(self._policy("minigame_targets")), "move_target_0")
        self.assertEqual(self._act(self._policy("all")), "Move_screen")

    def test_tie_follows_the_mask(self):
        policy = self._policy("minigame_move")
        self.assertEqual(self._act(policy, {fn("no_op"), fn("select_army")}), "select_army")
        self.assertEqual(self._act(policy, {fn("no_op")}), "no_op")

    def test_a_higher_scoring_no_op_still_wins(self):
        spec = get_spec(CMS, preset=TARGETS)
        ids = resolve_fn_subset("minigame_move")
        weights = np.zeros((len(ids), spec.dim), dtype=np.float32)
        weights[0, spec.names.index("available_fn_0")] = 1.0
        policy = self._policy("minigame_move", weights)
        obs = np.zeros(spec.dim, dtype=np.float32)
        obs[spec.names.index("available_fn_0")] = 1.0
        self.assertEqual(policy(obs)[0], fn("no_op"))

    def test_cmaes_initial_mean_orders_both_marines_to_a_shard(self):
        spec = get_spec(CMS, preset=TARGETS)
        search = SC2CMAESPolicy(obs_spec=spec, population_size=4, fn_subset="minigame_targets", seed=0)
        search.initialize_random()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "mean.yaml")
            search.save_mean(path)
            mean = SC2MultiHeadLinearPolicy.load(path, spec, fn_ids="minigame_targets")
        game = ShardGame([(10, 30), (50, 30)], [(14, 32), (46, 32)])
        with mock.patch.object(sc2_client.SC2Client, "_make_sc2_env", return_value=game):
            env = SC2Env(map_name=CMS, obs_spec_preset=TARGETS)
            obs, info = env.reset()
        obs, _, _, _, info = env.step(np.array([fn("select_army"), 0.5, 0.5, 0], dtype=np.float32))
        mean.on_episode_start(info=info)
        obs, _, _, _, info = env.step(mean(obs))
        self.assertEqual([c.function for c in game.calls][-1], MOVE)
        self.assertEqual(len(set(game.ordered)), 1)
        self.assertIn(game.ordered[0], game.shards)

    def test_a_champion_that_prefers_attack_now_moves(self):
        spec = get_spec(CMS, preset=TARGETS)
        ids = resolve_fn_subset("minigame_move")
        weights = np.zeros((len(ids), spec.dim), dtype=np.float32)
        constant = spec.names.index("available_fn_0")
        weights[ids.index(fn("Attack_screen")), constant] = 2.0
        weights[ids.index(fn("Move_screen")), constant] = 1.0
        policy = self._policy("minigame_move", weights)
        _, info = self.observe(UNITS)
        policy.on_episode_start(info=info)
        obs = np.zeros(spec.dim, dtype=np.float32)
        obs[constant] = 1.0
        self.assertEqual(policy(obs)[0], fn("Move_screen"))


class TestAdapterCheck(unittest.TestCase):
    def check(self, map_name=CMS, policy_type="sc2_cmaes", fn_subset=None):
        sc2_adapter._check_neutral_map_actions(map_name, policy_type, fn_subset)

    def test_only_attack_actions_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "masked"):
            self.check(fn_subset=["no_op", "attack_target_0"])

    def test_listed_attack_actions_are_named_in_a_warning(self):
        with self.assertLogs(sc2_adapter.logger, "WARNING") as logs:
            self.check("MoveToBeacon", fn_subset="minigame_move")
        self.assertIn("Attack_screen", logs.output[0])

    def test_shards_without_target_orders_warns(self):
        with self.assertLogs(sc2_adapter.logger, "WARNING") as logs:
            self.check()
        self.assertEqual(len(logs.output), 1)
        self.assertIn("move_target", logs.output[0])

    def test_quiet_when_nothing_is_wrong(self):
        with self.assertNoLogs(sc2_adapter.logger, "WARNING"):
            self.check(fn_subset=["no_op", "select_army", "move_target_0"])
            self.check("MoveToBeacon")
            self.check("DefeatRoaches", fn_subset="minigame_move")
            self.check(policy_type="sc2_reinforce", fn_subset=["no_op", "Attack_screen"])


if __name__ == "__main__":
    unittest.main()
