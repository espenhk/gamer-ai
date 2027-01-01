"""Tests for the SC2 linear policies' configurable function subset (issue #578)."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
import yaml

from games.sc2.actions import FUNCTION_IDS, resolve_fn_subset
from games.sc2.obs_spec import SC2_MINIGAME_OBS_SPEC as OBS_SPEC
from games.sc2.sc2_policies import (
    N_FUNCTION_IDS,
    SC2CMAESPolicy,
    SC2GeneticPolicy,
    SC2MultiHeadLinearPolicy,
)

SUBSET = (0, 1, 2, 3)
N_SUBSET_PARAMS = (len(SUBSET) + 2) * OBS_SPEC.dim  # 90
N_FULL_PARAMS = (N_FUNCTION_IDS + 2) * OBS_SPEC.dim


def _obs() -> np.ndarray:
    return np.ones(OBS_SPEC.dim, dtype=np.float32) * OBS_SPEC.scales


def _cmaes(weights_file: str, re_initialize: bool = False, **params):
    return SC2CMAESPolicy._construct_or_resume(
        obs_spec=OBS_SPEC,
        head_names=[],
        discrete_actions=None,
        weights_file=weights_file,
        policy_params={"population_size": 4, **params},
        re_initialize=re_initialize,
    )


class TestResolveFnSubset(unittest.TestCase):
    def test_default_and_all_mean_every_function(self):
        self.assertEqual(resolve_fn_subset(None), tuple(sorted(FUNCTION_IDS)))
        self.assertEqual(resolve_fn_subset("all"), tuple(sorted(FUNCTION_IDS)))

    def test_preset_names_and_ids_are_sorted(self):
        self.assertEqual(resolve_fn_subset("minigame_move"), SUBSET)
        self.assertEqual(resolve_fn_subset(["Attack_screen", 0, "select_army", 2]), SUBSET)

    def test_bad_values_are_rejected(self):
        for value in ("nope", [], 3, ["Move_screen", 2], [999], ["Fly_screen"], [True]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                resolve_fn_subset(value)


class TestLinearPolicySubset(unittest.TestCase):
    def test_parameter_count_and_flat_round_trip(self):
        policy = SC2MultiHeadLinearPolicy(OBS_SPEC, fn_ids="minigame_move")
        flat = policy.to_flat()
        self.assertEqual(flat.size, N_SUBSET_PARAMS)
        np.testing.assert_array_equal(policy.with_flat(flat * 2).to_flat(), flat * 2)

    def test_emits_the_function_id_of_the_winning_row(self):
        flat = np.zeros(N_SUBSET_PARAMS, dtype=np.float32)
        flat[2 * OBS_SPEC.dim : 3 * OBS_SPEC.dim] = 1.0  # third row = fn id 5
        policy = SC2MultiHeadLinearPolicy(OBS_SPEC, fn_ids=[0, 1, 5, 7]).with_flat(flat)
        self.assertEqual(int(policy(_obs())[0]), 5)

    def test_unavailable_rows_are_masked(self):
        flat = np.zeros(N_SUBSET_PARAMS, dtype=np.float32)
        flat[2 * OBS_SPEC.dim : 3 * OBS_SPEC.dim] = 1.0
        policy = SC2MultiHeadLinearPolicy(OBS_SPEC, fn_ids=SUBSET).with_flat(flat)
        policy.on_episode_start(info={"available_fn_ids": {1, 3, 14}})
        self.assertIn(int(policy(_obs())[0]), (1, 3))

    def test_nothing_available_falls_back_to_no_op(self):
        policy = SC2MultiHeadLinearPolicy(OBS_SPEC, fn_ids=[2, 3])
        policy.on_episode_start(info={"available_fn_ids": {14}})
        self.assertEqual(int(policy(_obs())[0]), 0)

    def test_wrong_weight_shape_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "fn_subset"):
            SC2MultiHeadLinearPolicy(OBS_SPEC, fn_weights=np.zeros((N_FUNCTION_IDS, OBS_SPEC.dim)), fn_ids=SUBSET)


class TestWeightFiles(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = os.path.join(self._tmp.name, "policy_weights.yaml")

    def test_default_file_is_unchanged(self):
        """Without fn_subset the file holds exactly the pre-#578 keys, in order."""
        flat = np.random.default_rng(0).standard_normal(N_FULL_PARAMS).astype(np.float32)
        policy = SC2MultiHeadLinearPolicy(OBS_SPEC).with_flat(flat)
        rows = [f"fn_idx_{i}" for i in range(N_FUNCTION_IDS)] + ["x", "y"]
        matrix = flat.reshape(len(rows), OBS_SPEC.dim)
        expected = {
            f"{row}_weights": {n: float(matrix[i, j]) for j, n in enumerate(OBS_SPEC.names)}
            for i, row in enumerate(rows)
        }
        policy.save(self.path)
        with open(self.path) as f:
            self.assertEqual(f.read(), yaml.dump(expected, default_flow_style=False, sort_keys=False))
        np.testing.assert_array_equal(SC2MultiHeadLinearPolicy.load(self.path, OBS_SPEC).to_flat(), flat)

    def test_subset_save_load(self):
        policy = SC2MultiHeadLinearPolicy(OBS_SPEC, fn_ids=SUBSET)
        policy.save(self.path)
        loaded = SC2MultiHeadLinearPolicy.load(self.path, OBS_SPEC, fn_ids="minigame_move")
        np.testing.assert_allclose(loaded.to_flat(), policy.to_flat(), rtol=1e-6)

    def test_mismatches_fail_in_both_directions(self):
        for saved, configured in ((SUBSET, None), (None, SUBSET), (SUBSET, [0, 1, 2, 4])):
            SC2MultiHeadLinearPolicy(OBS_SPEC, fn_ids=saved).save(self.path)
            with self.subTest(saved=saved, configured=configured):
                with self.assertRaisesRegex(ValueError, "fn_subset"):
                    SC2MultiHeadLinearPolicy.load(self.path, OBS_SPEC, fn_ids=configured)

    def test_play_loader_follows_the_file(self):
        from games.sc2.play import _load_champion_policy

        SC2MultiHeadLinearPolicy(OBS_SPEC, fn_ids=[2, 3]).save(self.path)
        policy = _load_champion_policy(self.path, "MoveToBeacon", {})
        self.assertEqual(policy.to_flat().size, 4 * OBS_SPEC.dim)

    def test_benchmark_loader_follows_training_params(self):
        from games.sc2.benchmark import _load_champion

        SC2MultiHeadLinearPolicy(OBS_SPEC, fn_ids=SUBSET).save(self.path)
        params = {"map_name": "MoveToBeacon", "policy_type": "sc2_cmaes", "obs_spec_preset": "minigame"}
        with self.assertRaisesRegex(ValueError, "fn_subset"):
            _load_champion(self.path, params)
        params["policy_params"] = {"fn_subset": "minigame_move"}
        self.assertEqual(_load_champion(self.path, params).to_flat().size, N_SUBSET_PARAMS)


class TestCMAESSubset(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = os.path.join(self._tmp.name, "policy_weights.yaml")

    def _train_one_generation(self, **params):
        policy = _cmaes(self.path, re_initialize=True, **params)
        policy.sample_population()
        policy.update_distribution([1.0, 2.0, 3.0, 4.0])
        policy.save(self.path)
        policy.save_trainer_state(os.path.join(self._tmp.name, "trainer_state.npz"))
        return policy

    def test_dimension_follows_subset_and_resumes(self):
        policy = self._train_one_generation(fn_subset="minigame_move")
        self.assertEqual(policy._n, N_SUBSET_PARAMS)
        self.assertEqual(policy.to_cfg()["fn_subset"], list(SUBSET))
        for candidate in policy.sample_population():
            self.assertEqual(candidate.to_flat().size, N_SUBSET_PARAMS)
        # Parallel workers rebuild candidates from the template.
        self.assertEqual(policy._template.with_flat(np.zeros(N_SUBSET_PARAMS)).to_flat().size, N_SUBSET_PARAMS)
        resumed = _cmaes(self.path, fn_subset="minigame_move")
        self.assertEqual(resumed._gen, 1)

    def test_resume_with_another_subset_fails(self):
        self._train_one_generation(fn_subset="minigame_move")
        with self.assertRaisesRegex(ValueError, "fn_subset"):
            _cmaes(self.path)

    def test_trainer_state_of_the_wrong_size_fails(self):
        self._train_one_generation(fn_subset=[0, 1])
        SC2MultiHeadLinearPolicy(OBS_SPEC, fn_ids=SUBSET).save(self.path)
        with self.assertRaisesRegex(ValueError, "trainer_state.*fn_subset"):
            _cmaes(self.path, fn_subset=list(SUBSET))

    def test_champion_of_another_subset_is_rejected(self):
        policy = SC2CMAESPolicy(obs_spec=OBS_SPEC, fn_subset=SUBSET)
        with self.assertRaisesRegex(ValueError, "fn_subset"):
            policy.initialize_from_champion(SC2MultiHeadLinearPolicy(OBS_SPEC))


class TestGeneticSubset(unittest.TestCase):
    def test_population_evolves_within_subset(self):
        policy = SC2GeneticPolicy(obs_spec=OBS_SPEC, population_size=4, elite_k=2, fn_subset="minigame_move")
        policy.initialize_random()
        policy.evaluate_and_evolve([1.0, 2.0, 3.0, 4.0])
        self.assertEqual({p.to_flat().size for p in policy.population}, {N_SUBSET_PARAMS})
        restored = SC2GeneticPolicy.from_cfg(policy.to_cfg(), obs_spec=OBS_SPEC)
        np.testing.assert_allclose(restored._champion.to_flat(), policy._champion.to_flat(), rtol=1e-6)

    def test_resume_from_full_weights_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "policy_weights.yaml")
            SC2MultiHeadLinearPolicy(OBS_SPEC).save(path)
            with self.assertRaisesRegex(ValueError, "fn_subset"):
                SC2GeneticPolicy._construct_or_resume(
                    obs_spec=OBS_SPEC,
                    head_names=[],
                    discrete_actions=None,
                    weights_file=path,
                    policy_params={"fn_subset": "minigame_move"},
                    re_initialize=False,
                )


class TestSilentMisconfiguration(unittest.TestCase):
    def test_top_level_fn_subset_is_rejected(self):
        from games.sc2.adapter import SC2Adapter

        for value in ("minigame_move", 2):  # 2: one combo of a list expanded as a grid axis
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "policy_params"):
                SC2Adapter().build_game_spec("x", "x", "w.yaml", "r.yaml", {"fn_subset": value}, None)

    def test_subset_without_a_function_for_the_race_is_rejected(self):
        protoss_only = ["no_op", "Build_Nexus_screen"]
        for cls in (SC2CMAESPolicy, SC2GeneticPolicy):
            with self.subTest(cls=cls.__name__):
                with self.assertRaisesRegex(ValueError, "no_op"):
                    cls(obs_spec=OBS_SPEC, race="terran", fn_subset=protoss_only)
                cls(obs_spec=OBS_SPEC, race="protoss", fn_subset=protoss_only)
                cls(obs_spec=OBS_SPEC, race="random", fn_subset=protoss_only)


class TestBehaviourCloningSubset(unittest.TestCase):
    def test_fit_follows_subset_and_drops_other_functions(self):
        from games.sc2.replay_bc import fit_bc

        rng = np.random.default_rng(0)
        actions = np.zeros((20, 4), dtype=np.float32)
        actions[:, 0] = [2, 3, 14, 1] * 5  # 14 is outside the subset
        actions[:, 1:3] = 0.5
        dataset = {"obs": rng.random((20, OBS_SPEC.dim)).astype(np.float32), "actions": actions}
        for target in ("sc2_genetic", "sc2_cmaes"):
            with self.subTest(target=target):
                policy, _ = fit_bc(dataset, OBS_SPEC, target=target, fn_subset="minigame_move")
                champion = getattr(policy, "_champion", policy)
                self.assertEqual(champion.to_flat().size, N_SUBSET_PARAMS)
        with self.assertRaisesRegex(ValueError, "fn_subset"):
            fit_bc(dataset, OBS_SPEC, target="sc2_genetic", fn_subset=[5])


class TestLongRunConfigs(unittest.TestCase):
    def test_move_to_beacon_long_runs_use_the_preset(self):
        from grid_search import _build_policy_params, _expand_grid, _load_grid_config

        for name in ("long_cmaes_mtb", "long_genetic_mtb"):
            with self.subTest(config=name):
                _, _, _, training, reward, _, _ = _load_grid_config(f"games/sc2/config/{name}.yaml")
                combos, _ = _expand_grid(training, reward)
                self.assertEqual(len(combos), 1)
                params = _build_policy_params(combos[0]["training_params"])
                self.assertEqual(params["fn_subset"], "minigame_move")


if __name__ == "__main__":
    unittest.main()
