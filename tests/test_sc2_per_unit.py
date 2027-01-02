"""Tests for per-unit control, ``obs_spec_preset: per_unit`` (issue #766).

A stand-in ``pysc2.lib.actions`` and a stand-in game, so they run without PySC2.
"""

from __future__ import annotations

import os
import pickle
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import yaml

import games.sc2.adapter as sc2_adapter
import games.sc2.analytics as sc2_analytics
import games.sc2.client as sc2_client
import games.sc2.eval as sc2_eval
import grid_search
from framework.policies import trainer_state_path
from framework.training import _run_episode
from games.sc2 import per_unit, play
from games.sc2.actions import WARMUP_ACTION
from games.sc2.env import SC2Env
from games.sc2.obs_spec import get_spec
from games.sc2.sc2_policies import SC2CMAESPolicy, SC2GeneticPolicy
from games.sc2.tools import record_episodes
from tests.test_sc2_slot_select import fake_pysc2

MAP = "DefeatZerglingsAndBanelings"
SPEC = get_spec(MAP, preset="per_unit")
SELF, ENEMY = 1, 4
MARINE, ZERGLING, BANELING = 48, 105, 9
#: Raw positions per game unit on a 64-wide map.
PX = per_unit.RAW_RESOLUTION / 64
#: Playable area (game units) of a 64 map with ``p0=(22, 20)``, ``p1=(44, 36)``, y flipped.
BOUNDS = (22.0, 28.0, 44.0, 44.0)
N_WEIGHTS = 7 * 21


def unit(x, y, tag, unit_type=MARINE, alliance=SELF, hp=45, cooldown=0):
    """A ``raw_units`` row; *x*, *y* in game units."""
    row = np.zeros(46, dtype=np.int64)
    row[[0, 1, 2, 12, 13, 25, 29]] = unit_type, alliance, hp, round(x * PX), round(y * PX), cooldown, tag
    return row


def marine(x, y, tag, **kwargs):
    return unit(x, y, tag, **kwargs)


def baneling(x, y, tag, hp=30):
    return unit(x, y, tag, unit_type=BANELING, alliance=ENEMY, hp=hp)


def zergling(x, y, tag, hp=35):
    return unit(x, y, tag, unit_type=ZERGLING, alliance=ENEMY, hp=hp)


def observe(units):
    obs, frame = per_unit.observe(np.array(units), PX, BOUNDS)
    return obs, frame


def column(obs, row, name):
    return float(obs[row, SPEC.names.index(f"unit_{name}")])


def only(order, **weights):
    """Weights under which *order* wins whenever it is allowed, else ``hold``."""
    return per_unit.reference_weights(
        {order: {"unit_present": 2.0, **weights}, "hold": {"unit_present": 1.0}},
    )


#: Marines near a baneling spread; the others shoot it.
MIXED = {
    "attack_baneling": {"unit_present": 1.0},
    "spread": {"unit_allies_in_blast": 100.0},
    "hold": {"unit_present": -9.0},
}


class Game:
    """Stand-in ``SC2Env`` of PySC2 in raw mode: records the calls, units stand still."""

    def __init__(self, units, steps=10**9):
        self.units = list(units)
        self.calls = []  # one list per step
        self._steps = steps
        area = SimpleNamespace(p0=SimpleNamespace(x=22, y=20), p1=SimpleNamespace(x=44, y=36))
        start = SimpleNamespace(map_size=SimpleNamespace(x=64, y=64), playable_area=area)
        self.game_info = [SimpleNamespace(start_raw=start)]

    def reset(self):
        self.calls = []
        return [self._timestep()]

    def step(self, calls):
        self.calls.append(calls[0])
        return [self._timestep()]

    def close(self):
        pass

    def _timestep(self):
        raw = np.array(self.units) if self.units else np.zeros((0, 46), dtype=np.int64)
        done = len(self.calls) >= self._steps
        return SimpleNamespace(observation={"raw_units": raw}, reward=0.0, last=lambda: done)


def raw_pysc2():
    """``fake_pysc2`` plus the raw functions, which record ``(name, args)``."""
    mods = fake_pysc2()
    names = ("Attack_unit", "Move_pt", "HoldPosition_quick")
    mods["pysc2.lib.actions"].RAW_FUNCTIONS = SimpleNamespace(
        **{name: (lambda *args, _name=name: (_name, *args)) for name in names}
    )
    return mods


class _FakeGameCase(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(sys.modules, raw_pysc2())
        patcher.start()
        self.addCleanup(patcher.stop)
        cache = mock.patch.object(sc2_client, "_pysc2_id_to_fn_idx", None)
        cache.start()
        self.addCleanup(cache.stop)

    def start(self, units=None, **kwargs):
        self.game = Game(units if units is not None else SQUAD, **kwargs)
        self.env = SC2Env(map_name=MAP, obs_spec_preset="per_unit")
        self.env._client._sc2_env = self.game
        obs, _ = self.env.reset()
        return obs

    def step(self, orders):
        action = np.zeros((per_unit.MAX_UNITS, 1), dtype=np.float32)
        action[: len(orders), 0] = [per_unit.ORDERS.index(o) for o in orders]
        return self.env.step(action)


#: Two marines side by side, a third far off, a baneling and a zergling.
SQUAD = [marine(30, 36, 11), marine(31, 36, 12), marine(30, 42, 13), baneling(34, 36, 21), zergling(35, 42, 22)]


class TestUnitView(unittest.TestCase):
    def test_rows_are_own_units_in_tag_order_padded_with_zeros(self):
        obs, frame = observe([marine(30, 40, 12, hp=20), baneling(34, 40, 5), marine(30, 30, 11, cooldown=3)])
        self.assertEqual(obs.shape, (per_unit.MAX_UNITS, SPEC.dim))
        self.assertEqual(list(frame.own_tags), [11, 12])
        self.assertEqual([column(obs, i, "hp") for i in range(2)], [45.0, 20.0])
        self.assertEqual([column(obs, i, "weapon_ready") for i in range(2)], [0.0, 1.0])
        self.assertFalse(obs[2:].any())

    def test_enemies_and_allies_relative_to_the_unit(self):
        obs, _ = observe(SQUAD)
        self.assertEqual(column(obs, 0, "baneling_dist"), 4.0)
        self.assertEqual((column(obs, 0, "baneling_dx"), column(obs, 0, "baneling_dy")), (4.0, 0.0))
        self.assertEqual(column(obs, 1, "baneling_dist"), 3.0)
        self.assertEqual(column(obs, 2, "zergling_dx"), 5.0)
        self.assertEqual(column(obs, 0, "banelings_in_range"), 1.0)
        self.assertEqual(column(obs, 2, "banelings_in_range"), 0.0)
        self.assertEqual(column(obs, 2, "zerglings_in_range"), 1.0)
        self.assertEqual(column(obs, 0, "allies_in_blast"), 1.0)
        self.assertEqual(column(obs, 2, "allies_in_blast"), 0.0)
        self.assertEqual(column(obs, 2, "ally_dist"), 6.0)
        # The baneling goes for the marine nearest to it.
        self.assertEqual([column(obs, i, "baneling_on_me") for i in range(3)], [0.0, 1.0, 0.0])
        self.assertEqual([column(obs, i, "threatened_crowded") for i in range(3)], [1.0, 1.0, 0.0])

    def test_absent_things_are_flagged_and_read_far(self):
        obs, _ = observe([marine(30, 36, 11)])
        for name in ("baneling_present", "zergling_present", "ally_present", "baneling_dx"):
            self.assertEqual(column(obs, 0, name), 0.0, name)
        for name in ("baneling_dist", "zergling_dist", "ally_dist"):
            self.assertEqual(column(obs, 0, name), per_unit.DISTANCE_CAP, name)

    def test_no_units_and_more_units_than_rows(self):
        obs, frame = per_unit.observe(None, PX, BOUNDS)
        self.assertFalse(obs.any())
        self.assertEqual(len(frame.own_tags), 0)
        obs, frame = observe([marine(23 + 0.5 * i, 30, 100 + i) for i in range(per_unit.MAX_UNITS + 3)])
        self.assertEqual(len(frame.own_tags), per_unit.MAX_UNITS)


class TestOrders(unittest.TestCase):
    def setUp(self):
        _, self.frame = observe(SQUAD)

    def target(self, row, order):
        return per_unit.resolve_order(self.frame, row, order)

    def test_attack_orders_name_their_target(self):
        self.assertEqual(self.target(0, "attack_nearest"), ("attack", 21))
        self.assertEqual(self.target(2, "attack_nearest"), ("attack", 22))
        self.assertEqual(self.target(2, "attack_baneling"), ("attack", 21))
        self.assertEqual(self.target(0, "attack_zergling"), ("attack", 22))
        self.assertEqual(self.target(0, "hold"), ("hold", None))
        self.assertIsNone(self.target(0, "none"))
        self.assertIsNone(self.target(3, "hold"))  # no such unit

    def test_focus_takes_the_weakest_in_range_then_a_baneling(self):
        _, frame = observe([marine(30, 36, 11), baneling(33, 36, 21), zergling(34, 36, 22, hp=5)])
        self.assertEqual(per_unit.resolve_order(frame, 0, "attack_focus"), ("attack", 22))
        _, frame = observe([marine(30, 36, 11), zergling(32, 36, 22, hp=30), baneling(34, 36, 21)])
        self.assertEqual(per_unit.resolve_order(frame, 0, "attack_focus"), ("attack", 21))
        _, frame = observe([marine(23, 36, 11), zergling(42, 36, 22), baneling(44, 36, 21)])
        self.assertEqual(per_unit.resolve_order(frame, 0, "attack_focus"), ("attack", 22))  # none in range

    def test_retreat_and_spread_point_away(self):
        kind, (x, y) = self.target(1, "retreat_baneling")
        self.assertEqual(kind, "move")
        self.assertAlmostEqual(x, 31 - per_unit.MOVE_DISTANCE)
        self.assertAlmostEqual(y, 36)
        kind, (x, y) = self.target(0, "spread")
        self.assertAlmostEqual(x, 30 - per_unit.MOVE_DISTANCE)
        # With no ally inside the blast radius, away from the nearest one.
        kind, (x, y) = self.target(2, "spread")
        self.assertAlmostEqual(y, 42 + 2)  # clamped to the playable area

    def test_a_wall_turns_the_retreat_sideways(self):
        _, frame = observe([marine(22, 32, 11), baneling(26, 32, 21)])
        _, (x, y) = per_unit.resolve_order(frame, 0, "retreat_baneling")
        self.assertAlmostEqual(x, 22)
        self.assertAlmostEqual(abs(y - 32), per_unit.MOVE_DISTANCE)

    def test_units_on_one_spot_separate(self):
        _, frame = observe([marine(30, 36, 11), marine(30, 36, 12)])
        a = per_unit.resolve_order(frame, 0, "spread")[1]
        b = per_unit.resolve_order(frame, 1, "spread")[1]
        self.assertGreater(np.hypot(a[0] - b[0], a[1] - b[1]), 1.0)


class TestPolicy(unittest.TestCase):
    def test_weight_count_does_not_depend_on_the_army(self):
        self.assertEqual(per_unit.SC2PerUnitPolicy().to_flat().size, N_WEIGHTS)
        self.assertLess(N_WEIGHTS, 150)

    def test_two_units_get_different_orders_from_the_same_weights(self):
        obs, _ = observe(SQUAD)
        policy = per_unit.SC2PerUnitPolicy(weights=per_unit.reference_weights(MIXED))
        orders = [per_unit.ORDERS[int(o)] for o in policy(obs)[:, 0]]
        self.assertEqual(orders[:4], ["spread", "spread", "attack_baneling", "none"])
        # One row at a time, as the training loop calls it.
        self.assertEqual([int(policy(row)[0]) for row in obs], [int(o) for o in policy(obs)[:, 0]])

    def test_an_order_with_nothing_to_act_on_is_not_picked(self):
        obs, _ = observe([marine(30, 36, 11)])
        for order in ("attack_nearest", "attack_baneling", "attack_focus", "retreat_baneling", "spread"):
            policy = per_unit.SC2PerUnitPolicy(weights=only(order))
            self.assertEqual(int(policy(obs)[0, 0]), per_unit.ORDERS.index("hold"), order)

    def test_save_load_and_flat_round_trip(self):
        policy = per_unit.SC2PerUnitPolicy()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "w.yaml")
            policy.save(path)
            again = per_unit.SC2PerUnitPolicy.load(path)
            np.testing.assert_array_equal(again.to_flat(), policy.to_flat())
        np.testing.assert_array_equal(policy.with_flat(policy.to_flat()).to_flat(), policy.to_flat())
        np.testing.assert_array_equal(pickle.loads(pickle.dumps(policy)).to_flat(), policy.to_flat())

    def test_foreign_weight_files_and_references_are_refused(self):
        with self.assertRaisesRegex(ValueError, "not a per-unit"):
            per_unit.SC2PerUnitPolicy.from_cfg({"fn_idx_0_weights": {}})
        with self.assertRaisesRegex(ValueError, "unknown orders"):
            per_unit.SC2PerUnitPolicy.from_cfg({"order_dance_weights": {}})
        for bad in ("nope", 3, {"dance": {}}, {"hold": {"unit_nope": 1}}):
            with self.assertRaises(ValueError):
                per_unit.reference_weights(bad)
        with self.assertRaisesRegex(ValueError, "per_unit"):
            per_unit.SC2PerUnitPolicy(get_spec(MAP, preset="move_attack"))

    def test_every_reference_builds(self):
        for name in per_unit.REFERENCES:
            self.assertEqual(per_unit.reference_weights(name).shape, (7, SPEC.dim))


class TestClientAndEnv(_FakeGameCase):
    def test_each_unit_gets_its_own_raw_order_in_one_step(self):
        obs = self.start()
        self.assertEqual(obs.shape, (per_unit.MAX_UNITS, SPEC.dim))
        self.assertEqual(self.env.observation_space.shape, obs.shape)
        self.step(["attack_baneling", "retreat_baneling", "hold"])
        self.assertEqual(len(self.game.calls), 1)
        self.assertEqual(
            self.game.calls[0],
            [
                ("Attack_unit", "now", 11, 21),
                ("Move_pt", "now", 12, [int(28 * PX), int(36 * PX)]),
                ("HoldPosition_quick", "now", 13),
            ],
        )
        self.assertEqual(self.env._client.last_orders, {"attack_baneling": 1, "retreat_baneling": 1, "hold": 1})

    def test_screen_actions_send_nothing(self):
        self.start()
        self.env.step(WARMUP_ACTION.copy())
        self.env.step(np.repeat(WARMUP_ACTION[None], per_unit.MAX_UNITS, axis=0))
        self.assertEqual(self.game.calls, [[], []])

    def test_the_training_loop_plays_an_episode_and_reports_the_orders(self):
        obs = self.start(steps=4)
        policy = per_unit.SC2PerUnitPolicy(weights=per_unit.reference_weights(MIXED))
        result = _run_episode(
            self.env,
            policy,
            obs,
            warmup_action=WARMUP_ACTION,
            warmup_steps=1,
            reset_info={},
        )
        self.assertEqual(self.game.calls[0], [])  # the warm-up
        self.assertEqual([len(c) for c in self.game.calls[1:]], [3, 3, 3])
        counts = result.info["episode_action_counts"]
        names = result.info["episode_action_name_map"]
        self.assertEqual({names[k]: v for k, v in counts.items()}, {"spread": 6, "attack_baneling": 3})
        # The plots label the ids with the order names, not with a function's.
        labels = {sc2_analytics._action_label(k) for k in counts}
        self.assertEqual(labels, {"spread", "attack_baneling"})

    def test_the_eval_loop_counts_orders(self):
        self.start(steps=3)
        policy = per_unit.SC2PerUnitPolicy(weights=per_unit.reference_weights(MIXED))
        with mock.patch("builtins.print"):
            result = sc2_eval._run_episode(self.env, policy, 1, 1)
            sc2_eval._print_aggregate_summary([result], result["action_counts"])
        self.assertEqual(dict(result["action_counts"]), {"spread": 6, "attack_baneling": 3})
        self.assertEqual(result["substitution_count"], 0)

    def test_a_recording_names_no_function_for_per_unit_orders(self):
        self.start()
        recorder = record_episodes.EpisodeRecorder(self.env, 64)
        self.env.reset()
        self.step(["spread", "spread", "attack_baneling"])
        frame = recorder.frames[0]
        self.assertEqual((frame["action"], frame["sent"], frame["target"]), (-1, -1, None))
        self.assertEqual(record_episodes._function_names(recorder.function_ids), {"-1": "per-unit orders"})

    def test_state_does_not_grow(self):
        self.start()
        for _ in range(50):
            self.step(["attack_nearest"] * 3)
        self.assertEqual(len(self.env._client._per_unit_frame.own_tags), 3)
        self.assertEqual(self.env._client.last_orders, {"attack_nearest": 3})
        self.env.reset()
        self.assertEqual(self.env._client.last_orders, {})
        self.assertEqual(self.env._ep_action_counts, {})

    def test_only_per_unit_asks_pysc2_for_raw_actions(self):
        seen = []

        def make(preset):
            mods = {name: mock.MagicMock() for name in ("pysc2", "pysc2.env", "pysc2.env.sc2_env", "absl")}
            mods["pysc2.lib"] = mock.MagicMock()
            mods["pysc2.env"].sc2_env = mods["pysc2.env.sc2_env"]
            mods["pysc2"].env, mods["pysc2"].lib = mods["pysc2.env"], mods["pysc2.lib"]
            features = mods["pysc2.lib"].features
            features.AgentInterfaceFormat.side_effect = lambda **kwargs: seen.append(kwargs)
            with (
                mock.patch.dict(sys.modules, mods),
                mock.patch("games.sc2.map_access_gate.acquire_map_access_slot"),
            ):
                sc2_client.SC2Client(map_name=MAP, obs_spec_preset=preset)._make_sc2_env()
            return seen[-1]

        with_raw = make("per_unit")
        self.assertTrue(with_raw["use_raw_actions"] and with_raw["use_raw_units"])
        self.assertEqual(with_raw["raw_resolution"], per_unit.RAW_RESOLUTION)
        for preset, slots in ((None, False), ("move_attack_spread", True)):
            kwargs = make(preset)
            self.assertEqual(sorted(kwargs), ["feature_dimensions", "use_feature_units", "use_raw_units"])
            self.assertEqual(kwargs["use_raw_units"], slots)

    def test_unsupported_modes_are_refused(self):
        with self.assertRaisesRegex(ValueError, "per_unit"):
            sc2_client.SC2Client(map_name=MAP, obs_spec_preset="per_unit", self_play=True)
        with self.assertRaisesRegex(ValueError, "per_unit"):
            sc2_client.SC2Client(map_name="Simple64", obs_spec_preset="per_unit")
        with self.assertRaisesRegex(ValueError, "per_unit"):
            SC2Env(map_name=MAP, obs_spec_preset="per_unit", max_apm=100)


class TestTrainers(_FakeGameCase):
    def cmaes(self, weights_file, re_initialize=False, **params):
        params = {"population_size": 6, "initial_sigma": 0.3, **params}
        return SC2CMAESPolicy.make(
            obs_spec=SPEC,
            head_names=None,
            discrete_actions=None,
            weights_file=weights_file,
            policy_params=params,
            re_initialize=re_initialize,
        )

    def test_cmaes_starts_from_the_reference_saves_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = os.path.join(tmp, "policy_weights.yaml")
            policy = self.cmaes(weights, initial_weights="nearest")
            np.testing.assert_array_equal(policy._mean, per_unit.reference_weights("nearest").ravel())
            offspring = policy.sample_population()
            self.assertEqual({type(c) for c in offspring}, {per_unit.SC2PerUnitPolicy})
            policy.update_distribution([float(i) for i in range(len(offspring))])
            policy.save(weights)
            policy.save_trainer_state(trainer_state_path(weights))
            again = self.cmaes(weights, initial_weights="nearest")
            np.testing.assert_allclose(again._mean, policy._mean)
            np.testing.assert_array_equal(again._champion.to_flat(), offspring[-1].to_flat())
            loaded = play._load_champion_policy(weights, MAP, {"obs_spec_preset": "per_unit"})
            np.testing.assert_array_equal(loaded.to_flat(), offspring[-1].to_flat())
            # The parallel evaluator rebuilds candidates from the template.
            template = pickle.loads(pickle.dumps(again._template))
            self.assertEqual(template.with_flat(offspring[0].to_flat())(observe(SQUAD)[0]).shape[1], 1)

    def test_genetic_saves_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = os.path.join(tmp, "policy_weights.yaml")

            def make():
                return SC2GeneticPolicy.make(
                    obs_spec=SPEC,
                    head_names=None,
                    discrete_actions=None,
                    weights_file=weights,
                    policy_params={"population_size": 4, "elite_k": 2, "initial_weights": "nearest"},
                    re_initialize=False,
                )

            policy = make()
            np.testing.assert_array_equal(policy.population[0].to_flat(), per_unit.reference_weights("nearest").ravel())
            policy.evaluate_and_evolve([1.0, 4.0, 2.0, 3.0])
            policy.save(weights)
            np.testing.assert_allclose(make()._champion.to_flat(), policy._champion.to_flat())

    def test_keys_of_the_other_action_head_are_refused(self):
        with self.assertRaisesRegex(ValueError, "fn_subset"):
            SC2CMAESPolicy(SPEC, fn_subset="minigame_move")
        with self.assertRaisesRegex(ValueError, "initial_weights"):
            SC2CMAESPolicy(get_spec(MAP, preset="move_attack"), initial_weights="nearest")


class TestLongRunConfig(unittest.TestCase):
    def test_it_is_one_combination_that_starts_from_its_reference(self):
        path = os.path.join("games", "sc2", "config", "long_cmaes_dzb_per_unit.yaml")
        with open(path) as handle:
            raw = yaml.safe_load(handle)
        for section in ("training_params", "reward_params"):
            for key, value in raw[section].items():
                self.assertNotIsInstance(value, list, key)  # scripts/long_run.py needs one combination
        _, game, _, training, reward, _, _ = grid_search._load_grid_config(path)
        combos, _ = grid_search._expand_grid(training, reward)
        self.assertEqual((game, len(combos)), ("sc2", 1))
        params = combos[0]["training_params"]
        spec = get_spec(params["map_name"], preset=params["obs_spec_preset"])
        policy = SC2CMAESPolicy(spec, population_size=4, initial_weights=params["policy_params"]["initial_weights"])
        policy.initialize_random()
        name = params["policy_params"]["initial_weights"]
        np.testing.assert_array_equal(policy._mean, per_unit.reference_weights(name).ravel())


class TestAdapter(unittest.TestCase):
    def build(self, map_name=MAP, **training):
        params = {"in_game_episode_s": 60.0, "obs_spec_preset": "per_unit", "policy_type": "sc2_cmaes", **training}
        with tempfile.TemporaryDirectory() as tmp:
            reward = os.path.join(tmp, "reward_config.yaml")
            with open(reward, "w") as f:
                yaml.safe_dump({}, f)
            adapter = sc2_adapter.make_adapter()
            return adapter.build_game_spec(
                "x", tmp, os.path.join(tmp, "w.yaml"), reward, {"map_name": map_name, **params}, None
            )

    def test_builds_for_the_combat_maps(self):
        for map_name in sorted(per_unit.MAPS):
            self.assertEqual(self.build(map_name).obs_spec.dim, 21)

    def test_refuses_what_cannot_work(self):
        with self.assertRaisesRegex(ValueError, "not CollectMineralShards"):
            self.build("CollectMineralShards")
        for policy_type in ("sc2_reinforce", "sc2_lstm", "sc2_neural_net", "sc2_neural_dqn"):
            with self.assertRaisesRegex(ValueError, "sc2_genetic and sc2_cmaes only"):
                self.build(policy_type=policy_type)
            with self.assertRaisesRegex(ValueError, "cannot use fn_subset"):
                self.build(policy_type=policy_type, obs_spec_preset=None, policy_params={"fn_subset": "minigame_split"})
        with self.assertRaisesRegex(ValueError, "enable_belief"):
            self.build(enable_belief=True)


if __name__ == "__main__":
    unittest.main()
