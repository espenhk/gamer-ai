"""Attack orders on CollectMineralShards and the start of a search (issue #667).

Uses the stand-in ``pysc2.lib.actions`` and game of the target-order tests.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import yaml

import games.sc2.adapter as sc2_adapter
import games.sc2.client as sc2_client
from games.sc2.actions import ALL_FUNCTION_NAMES, resolve_fn_subset
from games.sc2.env import SC2Env
from games.sc2.obs_spec import get_spec
from games.sc2.sc2_policies import SC2CMAESPolicy, SC2GeneticPolicy, SC2MultiHeadLinearPolicy
from tests.test_sc2_slot_select import ATTACK, MOVE, NO_OP
from tests.test_sc2_target_orders import TARGETS, ShardGame, _FakePySC2Case, enemy, fn, marine, shard, timestep

CMS = "CollectMineralShards"
GRID_CONFIG = os.path.join("games", "sc2", "config", "gs_cmaes_shard_targets.yaml")
UNITS = [marine(10, 10, selected=True), shard(20, 20)]
ATTACKS = {"Attack_screen", "Attack_minimap", *(f"attack_target_{j}" for j in range(5))}


def names(ids):
    return {ALL_FUNCTION_NAMES[i] for i in ids}


class TestMaskedIds(unittest.TestCase):
    def test_only_the_shard_map_masks_the_attacks(self):
        self.assertEqual(names(sc2_client.masked_fn_ids(CMS)), ATTACKS)
        for map_name in ("MoveToBeacon", "DefeatRoaches", "DefeatZerglingsAndBanelings", "Simple64"):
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

    def test_move_to_beacon_still_offers_and_sends_attacks(self):
        client = sc2_client.SC2Client(map_name="MoveToBeacon", obs_spec_preset=TARGETS)
        _, info = client._timestep_to_obs_info(timestep(UNITS))
        self.assertIn(fn("Attack_screen"), info["available_fn_ids"])
        self.assertIn(fn("attack_target_0"), info["available_target_fn_ids"])
        for name in ("Attack_screen", "attack_target_0"):
            action = np.array([fn(name), 0.5, 0.5, 0], dtype=np.float32)
            self.assertEqual(client._action_to_call(action).function, ATTACK, name)

    def test_attacks_are_not_offered_with_unit_types_known(self):
        # The path a real game takes: the tech-tree filter runs, and caches.
        client = self.make_client()
        client._unit_type_id_to_name = {48: "Marine"}
        for observation in ("first", "cached"):
            _, info = client._timestep_to_obs_info(timestep(UNITS))
            self.assertIsNotNone(client._fn_ids_cache_keys)
            self.assertIn(fn("Move_screen"), info["available_fn_ids"], observation)
            self.assertFalse(names(info["available_fn_ids"]) & ATTACKS, observation)

    @staticmethod
    def _combat_timestep():
        return timestep([marine(10, 10, selected=True), enemy(20, 20)])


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


class TestInitialFnBias(_FakePySC2Case):
    """``policy_params.initial_fn_bias``.

    The shares asserted here hold for ``BIAS`` at ``SIGMA``, set here so that
    the shipped grid config can change without touching them.
    """

    SUBSET = ["no_op", "select_army", "select_slot_0", "select_slot_1", "move_target_0", "move_target_1"]
    BIAS = {"move_target_0": 5.0}
    SIGMA = 0.3

    def setUp(self):
        super().setUp()
        self.spec = get_spec(CMS, preset=TARGETS)

    def cmaes(self, **kwargs):
        kwargs = {"fn_subset": self.SUBSET, "seed": 0, **kwargs}
        return SC2CMAESPolicy(obs_spec=self.spec, population_size=24, initial_sigma=self.SIGMA, **kwargs)

    def states(self, n=60):
        """Seeded (obs, info) pairs: two marines, either or both selected, several shards."""
        rng = np.random.default_rng(1)
        client = self.make_client()
        out = []
        for _ in range(n):
            chosen = rng.integers(3)
            units = [marine(*rng.integers(2, 62, 2), selected=chosen in (0, i + 1)) for i in range(2)]
            units += [shard(*rng.integers(2, 62, 2)) for _ in range(rng.integers(5, 20))]
            out.append(client._timestep_to_obs_info(timestep(units)))
        return out

    def share_of_move_target_0(self, members):
        chosen = []
        for obs, info in self.states():
            for member in members:
                member.on_episode_start(info=info)
                chosen.append(member(obs)[0] == fn("move_target_0"))
        return float(np.mean(chosen))

    def test_off_by_default(self):
        for cls in (SC2CMAESPolicy, SC2GeneticPolicy):
            self.assertIsNone(cls(obs_spec=self.spec, fn_subset="minigame_targets")._prior)
        plain, unset = self.cmaes(), self.cmaes(initial_fn_bias={})
        for search in (plain, unset):
            search.initialize_random()
        self.assertFalse(plain._mean.any())
        for a, b in zip(plain.sample_population(), unset.sample_population()):
            np.testing.assert_array_equal(a.to_flat(), b.to_flat())

    def test_cmaes_candidates_mostly_play_the_biased_function(self):
        biased = self.cmaes(initial_fn_bias=self.BIAS)
        plain = self.cmaes()
        for search in (biased, plain):
            search.initialize_random()
        self.assertEqual(self.share_of_move_target_0([biased._policy_factory(biased._mean, self.spec)]), 1.0)
        self.assertGreater(self.share_of_move_target_0(biased.sample_population()), 0.9)
        self.assertLess(self.share_of_move_target_0(plain.sample_population()), 0.4)

    def test_genetic_population_is_the_prior_and_mutations_of_it(self):
        search = SC2GeneticPolicy(
            obs_spec=self.spec,
            population_size=8,
            elite_k=2,
            fn_subset=self.SUBSET,
            initial_fn_bias=self.BIAS,
        )
        search.initialize_random()
        prior = search._population[0]
        self.assertIs(search._champion, prior)
        self.assertIs(search._placeholder, prior)
        self.assertEqual(float(np.abs(prior.to_flat()).sum()), self.BIAS["move_target_0"])
        self.assertEqual(self.share_of_move_target_0([prior]), 1.0)
        self.assertGreater(self.share_of_move_target_0(search._population), 0.9)

    def test_resume_keeps_the_weights_and_does_not_reapply_the_bias(self):
        for cls in (SC2CMAESPolicy, SC2GeneticPolicy):
            params = {"fn_subset": self.SUBSET, "initial_fn_bias": self.BIAS}
            saved = SC2MultiHeadLinearPolicy(self.spec, fn_ids=self.SUBSET)
            build = {"obs_spec": self.spec, "head_names": [], "discrete_actions": np.zeros(0)}
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "weights.yaml")
                saved.save(path)
                resumed = cls._construct_or_resume(
                    weights_file=path, re_initialize=False, policy_params=params, **build
                )
            np.testing.assert_allclose(resumed._champion.to_flat(), saved.to_flat(), rtol=1e-6)
            if cls is SC2CMAESPolicy:
                np.testing.assert_allclose(resumed._mean, saved.to_flat(), rtol=1e-6)

    def test_shipped_grid_config_starts_from_its_prior(self):
        with open(GRID_CONFIG, encoding="utf-8") as f:
            training = yaml.safe_load(f)["training_params"]
        params = training["policy_params"]
        search = SC2CMAESPolicy(
            obs_spec=get_spec(CMS, preset=training["obs_spec_preset"]),
            fn_subset=params["fn_subset"],
            initial_fn_bias=params["initial_fn_bias"],
        )
        search.initialize_random()
        self.assertEqual(float(np.abs(search._mean).sum()), sum(params["initial_fn_bias"].values()))

    def test_bad_values_are_rejected(self):
        bad = {
            "not a function": {"move_target_9": 1.0},
            "outside the subset": {"move_target_1": 1.0},
            "not a number": {"move_target_0": "high"},
            "not finite": {"move_target_0": float("inf")},
            "not a mapping": ["move_target_0"],
        }
        for reason, value in bad.items():
            with self.subTest(reason), self.assertRaisesRegex(ValueError, "initial_fn_bias"):
                SC2CMAESPolicy(obs_spec=self.spec, fn_subset=["no_op", "move_target_0"], initial_fn_bias=value)

    def test_a_preset_without_a_constant_input_is_rejected(self):
        for cls in (SC2CMAESPolicy, SC2GeneticPolicy):
            with self.assertRaisesRegex(ValueError, "constant input"):
                cls(obs_spec=get_spec(CMS), fn_subset="minigame_move", initial_fn_bias={"Move_screen": 2.0})


class TestAdapterCheck(unittest.TestCase):
    def check(self, map_name=CMS, policy_type="sc2_cmaes", fn_subset=None, initial_fn_bias=None):
        sc2_adapter._check_masked_map_actions(map_name, policy_type, fn_subset, initial_fn_bias)

    def test_no_order_besides_attacks_is_an_error(self):
        for extra in ([], ["select_army", "select_slot_0"]):
            with self.assertRaisesRegex(ValueError, "masked"):
                self.check(fn_subset=["no_op", "attack_target_0", *extra])

    def test_a_bias_that_is_not_a_mapping_is_left_to_the_policy(self):
        self.check(fn_subset=["no_op", "move_target_0"], initial_fn_bias=5.0)
        with self.assertRaisesRegex(ValueError, "must map function names"):
            SC2CMAESPolicy(
                obs_spec=get_spec(CMS, preset=TARGETS), fn_subset=["no_op", "move_target_0"], initial_fn_bias=5.0
            )

    def test_biasing_a_masked_action_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "Attack_screen"):
            self.check(initial_fn_bias={"Attack_screen": 2.0})
        self.check("MoveToBeacon", initial_fn_bias={"Attack_screen": 2.0})

    def test_listed_attack_actions_are_named_in_a_warning(self):
        with self.assertLogs(sc2_adapter.logger, "WARNING") as logs:
            self.check(fn_subset="minigame_move")
        self.assertIn("Attack_screen", logs.output[0])

    def test_shards_without_target_orders_warns(self):
        with self.assertLogs(sc2_adapter.logger, "WARNING") as logs:
            self.check()
        self.assertEqual(len(logs.output), 1)
        self.assertIn("move_target", logs.output[0])

    def test_quiet_when_nothing_is_wrong(self):
        with self.assertNoLogs(sc2_adapter.logger, "WARNING"):
            self.check(fn_subset=["no_op", "select_army", "move_target_0"])
            self.check("MoveToBeacon", fn_subset="minigame_move")
            self.check("DefeatRoaches", fn_subset="minigame_move")
            self.check(policy_type="sc2_reinforce", fn_subset=["no_op", "Attack_screen"])


if __name__ == "__main__":
    unittest.main()
