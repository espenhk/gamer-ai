"""Pure-math tests for CMAESDistribution in framework/cmaes.py."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from framework.cmaes import CMAESDistribution, _cgroup_memory_limit_bytes, _memory_limit_bytes


def _make(n=5, lam=10, sigma=0.3, seed=0) -> CMAESDistribution:
    return CMAESDistribution(n, population_size=lam, initial_sigma=sigma, seed=seed)


class TestCovarianceMemoryLimit(unittest.TestCase):
    def _limit(self, value):
        return mock.patch("framework.cmaes._memory_limit_bytes", return_value=value)

    def test_too_many_weights_are_refused_before_allocating(self):
        with self._limit(16 * 2**30), mock.patch("numpy.eye") as eye:
            with self.assertRaisesRegex(ValueError, r"400,610 weights needs 10,761\.\d GiB .* 16\.0 GiB"):
                _make(n=400_610)
        eye.assert_not_called()

    def test_the_message_names_the_diagonal_setting(self):
        with self._limit(2**20):
            with self.assertRaisesRegex(ValueError, r"policy_params: \{covariance: diagonal\}"):
                _make(n=200)

    def test_counts_the_working_memory_not_only_three_matrices(self):
        three_matrices = 3 * 8 * 200**2
        with self._limit(2 * three_matrices), self.assertRaisesRegex(ValueError, "covariance matrices"):
            _make(n=200)
        with self._limit(9 * 8 * 200**2):
            self.assertEqual(_make(n=200)._n, 200)

    def test_unknown_memory_size_is_not_checked(self):
        with self._limit(None):
            self.assertEqual(_make(n=7)._n, 7)

    def test_the_lower_of_installed_memory_and_cgroup_limit_counts(self):
        for installed, cgroup, expected in [(100, 40, 40), (30, 40, 30), (100, None, 100), (None, None, None)]:
            with (
                mock.patch("framework.cmaes._physical_memory_bytes", return_value=installed),
                mock.patch("framework.cmaes._cgroup_memory_limit_bytes", return_value=cgroup),
            ):
                self.assertEqual(_memory_limit_bytes(), expected)


class TestCgroupMemoryLimit(unittest.TestCase):
    """Fake /proc/self/cgroup and /sys/fs/cgroup trees."""

    V1_NO_LIMIT = "9223372036854771712"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name, "cgroup")
        self.proc = Path(tmp.name, "proc_cgroup")

    def _limit(self, proc: str, files: dict[str, str]):
        self.proc.write_text(proc)
        for name, content in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content + "\n")
        return _cgroup_memory_limit_bytes(str(self.proc), str(self.root))

    def test_v1_follows_the_process_path(self):
        proc = "5:devices:/\n4:memory:/api/box/shell\n0::/\n"
        files = {
            "memory/memory.limit_in_bytes": self.V1_NO_LIMIT,
            "memory/api/memory.limit_in_bytes": self.V1_NO_LIMIT,
            "memory/api/box/shell/memory.limit_in_bytes": "14338285568",
        }
        self.assertEqual(self._limit(proc, files), 14338285568)

    def test_v1_controller_listed_with_others(self):
        files = {"memory/a/memory.limit_in_bytes": "5000"}
        self.assertEqual(self._limit("4:cpu,memory:/a\n", files), 5000)

    def test_v2(self):
        files = {"user.slice/run.scope/memory.max": "2000000"}
        self.assertEqual(self._limit("0::/user.slice/run.scope\n", files), 2000000)

    def test_nested_takes_the_tightest_level(self):
        files = {"a/memory.max": "3000", "a/b/memory.max": "9000", "a/b/c/memory.max": "max"}
        self.assertEqual(self._limit("0::/a/b/c\n", files), 3000)

    def test_path_not_visible_in_a_container_falls_back_to_the_mount_point(self):
        files = {"memory/memory.limit_in_bytes": "7000"}
        self.assertEqual(self._limit("4:memory:/docker/0123\n", files), 7000)

    def test_path_outside_the_namespace_reads_only_the_mount_point(self):
        files = {"memory.max": "8000"}
        self.assertEqual(self._limit("0::/../sibling\n", files), 8000)

    def test_unlimited(self):
        files = {"memory/x/memory.limit_in_bytes": self.V1_NO_LIMIT, "x/memory.max": "max"}
        self.assertIsNone(self._limit("4:memory:/x\n0::/x\n", files))

    def test_missing_and_unreadable_files(self):
        self.assertIsNone(_cgroup_memory_limit_bytes(str(self.proc), str(self.root)))  # no /proc file
        self.assertIsNone(self._limit("4:memory:/gone\n0::/gone\n", {}))
        (self.root / "memory.max").mkdir(parents=True)  # reading a directory fails
        self.assertIsNone(self._limit("0::/\nnot a cgroup line\n", {"memory/memory.limit_in_bytes": "garbage"}))

    @unittest.skipIf(_cgroup_memory_limit_bytes() is None, "no cgroup memory limit applies to this process")
    def test_this_machine(self):
        limit = _cgroup_memory_limit_bytes()
        self.assertGreater(limit, 2**20)
        self.assertLessEqual(_memory_limit_bytes(), limit)


class TestCMAESDistributionInit(unittest.TestCase):
    def test_n_stored(self):
        d = _make(n=7)
        self.assertEqual(d._n, 7)

    def test_lam_stored(self):
        d = _make(lam=12)
        self.assertEqual(d._lam, 12)

    def test_mu_is_half_lambda(self):
        d = _make(lam=20)
        self.assertEqual(d._mu, 10)

    def test_recombination_weights_sum_to_one(self):
        d = _make(lam=16)
        self.assertAlmostEqual(float(d._weights.sum()), 1.0, places=10)

    def test_recombination_weights_positive_decreasing(self):
        d = _make(lam=10)
        w = d._weights
        for i in range(len(w) - 1):
            self.assertGreater(float(w[i]), float(w[i + 1]))

    def test_initial_sigma_stored(self):
        d = _make(sigma=0.7)
        self.assertAlmostEqual(d._sigma, 0.7)

    def test_covariance_is_identity(self):
        d = _make(n=4)
        np.testing.assert_array_almost_equal(d._C, np.eye(4))

    def test_ps_and_pc_are_zero(self):
        d = _make(n=6)
        np.testing.assert_array_equal(d._ps, np.zeros(6))
        np.testing.assert_array_equal(d._pc, np.zeros(6))

    def test_generation_starts_at_zero(self):
        d = _make()
        self.assertEqual(d._gen, 0)

    def test_mu_eff_positive(self):
        d = _make(lam=20)
        self.assertGreater(d._mu_eff, 1.0)


class TestCMAESDistributionInitializeRandom(unittest.TestCase):
    def test_mean_is_zero_after_initialize(self):
        d = _make(n=5)
        d.initialize_random()
        np.testing.assert_array_equal(d._mean, np.zeros(5))


class TestCMAESDistributionSample(unittest.TestCase):
    def test_sample_returns_lambda_vectors(self):
        d = _make(n=4, lam=8)
        pop = d.sample()
        self.assertEqual(len(pop), 8)

    def test_sample_vector_shape(self):
        d = _make(n=6, lam=5)
        pop = d.sample()
        for x in pop:
            self.assertEqual(x.shape, (6,))

    def test_sample_vectors_are_distinct(self):
        d = _make(n=4, lam=6, seed=1)
        pop = d.sample()
        for i in range(len(pop)):
            for j in range(i + 1, len(pop)):
                self.assertFalse(np.allclose(pop[i], pop[j]))

    def test_sample_fills_pop_xs_and_pop_ys(self):
        d = _make(n=4, lam=6)
        d.sample()
        self.assertEqual(len(d._pop_xs), 6)
        self.assertEqual(len(d._pop_ys), 6)

    def test_sample_reproducible_with_same_seed(self):
        d1 = _make(n=4, lam=5, seed=7)
        d2 = _make(n=4, lam=5, seed=7)
        pop1 = d1.sample()
        pop2 = d2.sample()
        for x1, x2 in zip(pop1, pop2):
            np.testing.assert_array_equal(x1, x2)


class TestCMAESDistributionUpdate(unittest.TestCase):
    def _sample_and_update(self, d, rewards=None):
        d.sample()
        if rewards is None:
            rewards = [float(i) for i in range(d._lam)]
        return d.update(rewards)

    def test_update_returns_tuple(self):
        d = _make(n=3, lam=6)
        result = self._sample_and_update(d)
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)

    def test_update_returns_best_reward(self):
        d = _make(n=3, lam=6)
        d.sample()
        rewards = [1.0, 5.0, 2.0, 3.0, 0.5, 4.0]
        best_r, _ = d.update(rewards)
        self.assertAlmostEqual(best_r, 5.0)

    def test_update_returns_best_index(self):
        d = _make(n=3, lam=6, seed=0)
        d.sample()
        rewards = [1.0, 5.0, 2.0, 3.0, 0.5, 4.0]
        _, best_idx = d.update(rewards)
        self.assertEqual(best_idx, 1)

    def test_generation_increments_after_update(self):
        d = _make(n=3, lam=6)
        self._sample_and_update(d)
        self.assertEqual(d._gen, 1)

    def test_mean_changes_after_update(self):
        d = _make(n=5, lam=8, seed=0)
        old_mean = d._mean.copy()
        self._sample_and_update(d)
        self.assertFalse(np.allclose(d._mean, old_mean))

    def test_wrong_reward_count_raises(self):
        d = _make(n=3, lam=6)
        d.sample()
        with self.assertRaises(ValueError):
            d.update([1.0] * 5)

    def test_update_without_sample_raises(self):
        d = _make(n=3, lam=6)
        # Never called sample() — _pop_xs/_pop_ys are empty
        with self.assertRaises(RuntimeError):
            d.update([1.0] * 6)

    def test_sigma_positive_after_update(self):
        d = _make(n=4, lam=8)
        self._sample_and_update(d)
        self.assertGreater(d._sigma, 0.0)

    def test_covariance_symmetric_after_update(self):
        d = _make(n=5, lam=10)
        self._sample_and_update(d)
        np.testing.assert_array_almost_equal(d._C, d._C.T, decimal=12)

    def test_covariance_positive_definite_after_update(self):
        d = _make(n=5, lam=10)
        for _ in range(3):
            self._sample_and_update(d)
        eigvals = np.linalg.eigvalsh(d._C)
        self.assertTrue(np.all(eigvals > 0))

    def test_multiple_generations_change_mean(self):
        d = _make(n=4, lam=8)
        mean_after = []
        for _ in range(5):
            self._sample_and_update(d)
            mean_after.append(d._mean.copy())
        for i in range(len(mean_after) - 1):
            self.assertFalse(np.allclose(mean_after[i], mean_after[i + 1]))


class TestCMAESDistributionConvergence(unittest.TestCase):
    def test_converges_toward_quadratic_minimum(self):
        """After 30 generations the mean should be closer to zero than at start."""
        n = 5
        lam = 20
        d = CMAESDistribution(n, population_size=lam, initial_sigma=1.0, seed=0)
        # Force a known non-zero starting mean
        d._mean = np.array([3.0, -2.0, 1.5, -1.0, 2.5])
        target = np.zeros(n)

        initial_dist = float(np.linalg.norm(d._mean - target))

        for _ in range(30):
            xs = d.sample()
            rewards = [-float(np.sum(x**2)) for x in xs]
            d.update(rewards)

        final_dist = float(np.linalg.norm(d._mean - target))
        self.assertLess(
            final_dist, initial_dist, f"CMA-ES failed to converge: initial={initial_dist:.3f}, final={final_dist:.3f}"
        )


class TestCMAESDistributionSaveLoad(unittest.TestCase):
    def test_save_load_preserves_mean(self):
        d = _make(n=4, lam=8, seed=5)
        for _ in range(3):
            d.sample()
            d.update([float(i) for i in range(8)])

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            path = f.name
        try:
            d.save_state(path)
            d2 = _make(n=4, lam=8)
            d2.load_state(path)
            np.testing.assert_array_equal(d._mean, d2._mean)
        finally:
            os.unlink(path)

    def test_save_load_preserves_sigma(self):
        d = _make(n=4, lam=8, seed=3)
        d.sample()
        d.update([float(i) for i in range(8)])

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            path = f.name
        try:
            d.save_state(path)
            d2 = _make(n=4, lam=8)
            d2.load_state(path)
            self.assertAlmostEqual(d._sigma, d2._sigma, places=12)
        finally:
            os.unlink(path)

    def test_save_load_preserves_covariance(self):
        d = _make(n=4, lam=8, seed=2)
        for _ in range(5):
            d.sample()
            d.update([float(i) for i in range(8)])

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            path = f.name
        try:
            d.save_state(path)
            d2 = _make(n=4, lam=8)
            d2.load_state(path)
            np.testing.assert_array_almost_equal(d._C, d2._C, decimal=12)
        finally:
            os.unlink(path)

    def test_save_load_preserves_generation(self):
        d = _make(n=4, lam=8)
        for _ in range(7):
            d.sample()
            d.update([float(i) for i in range(8)])

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            path = f.name
        try:
            d.save_state(path)
            d2 = _make(n=4, lam=8)
            d2.load_state(path)
            self.assertEqual(d._gen, d2._gen)
        finally:
            os.unlink(path)

    def test_load_wrong_dimension_raises(self):
        d = _make(n=4, lam=8)
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            path = f.name
        try:
            d.save_state(path)
            d2 = _make(n=7, lam=8)
            with self.assertRaises(ValueError):
                d2.load_state(path)
        finally:
            os.unlink(path)

    def test_evolution_continues_after_load(self):
        """After loading state, evolution should continue from the loaded mean."""
        d = _make(n=4, lam=8, seed=9)
        for _ in range(5):
            d.sample()
            d.update([float(i) for i in range(8)])

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            path = f.name
        try:
            d.save_state(path)

            d2 = CMAESDistribution(4, population_size=8, seed=99)
            d2.load_state(path)

            # Verify the loaded mean matches
            np.testing.assert_array_equal(d._mean, d2._mean)

            # Verify evolution continues from the loaded state (mean shifts)
            prev_mean = d2._mean.copy()
            d2.sample()
            d2.update([float(i) for i in range(8)])
            self.assertFalse(
                np.allclose(d2._mean, prev_mean), "Mean did not change after continuing evolution from loaded state"
            )
        finally:
            os.unlink(path)


def _trained(n=30, lam=12, gens=40, seed=4) -> CMAESDistribution:
    """A distribution whose C is dense and far from the identity."""
    d = _make(n=n, lam=lam, seed=seed)
    for _ in range(gens):
        d.update([-float(np.sum(x**2)) for x in d.sample()])
    return d


def _save_old_format(d: CMAESDistribution, path: str) -> None:
    np.savez(
        path,
        mean=d._mean,
        sigma=np.float64(d._sigma),
        C=d._C,
        B=d._B,
        D=d._D,
        invsqrtC=d._invsqrtC,
        ps=d._ps,
        pc=d._pc,
        gen=np.int64(d._gen),
        n=np.int64(d._n),
    )


class TestCMAESDistributionStateFormat(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "trainer_state.npz")

    def _assert_same_next_samples(self, d, d2):
        d._rng = np.random.default_rng(123)
        d2._rng = np.random.default_rng(123)
        np.testing.assert_array_equal(np.stack(d.sample()), np.stack(d2.sample()))

    def test_only_compact_keys_are_stored(self):
        _trained().save_state(self.path)
        with np.load(self.path) as data:
            self.assertEqual(set(data.files), {"mean", "sigma", "C_triu", "ps", "pc", "gen", "n"})
            self.assertEqual(data["C_triu"].shape, (30 * 31 // 2,))

    def test_round_trip_reproduces_samples_with_current_decomposition(self):
        d = _trained()
        d._update_eigen()
        d.save_state(self.path)
        d2 = _make(n=30, lam=12, seed=99)
        d2.load_state(self.path)
        np.testing.assert_array_equal(d._C, d2._C)
        self.assertEqual(d2._eigengen, d._gen)
        self._assert_same_next_samples(d, d2)

    def test_round_trip_after_update_matches_uninterrupted_run(self):
        """The training loop saves after update(), before the eigen refresh."""
        d = _trained()
        d.save_state(self.path)
        d2 = _make(n=30, lam=12, seed=99)
        d2.load_state(self.path)
        self._assert_same_next_samples(d, d2)
        rewards = [float(i) for i in range(12)]
        d.update(rewards)
        d2.update(rewards)
        np.testing.assert_array_equal(d._mean, d2._mean)
        np.testing.assert_array_equal(d._ps, d2._ps)
        self.assertEqual(d._sigma, d2._sigma)

    def test_old_format_file_still_loads(self):
        d = _trained()
        _save_old_format(d, self.path)
        d2 = _make(n=30, lam=12, seed=99)
        d2.load_state(self.path)
        for name in ("_mean", "_C", "_B", "_D", "_invsqrtC", "_ps", "_pc"):
            np.testing.assert_array_equal(getattr(d, name), getattr(d2, name), err_msg=name)
        self.assertEqual((d._sigma, d._gen), (d2._sigma, d2._gen))
        self._assert_same_next_samples(d, d2)

    def test_old_format_wrong_dimension_raises(self):
        _save_old_format(_trained(), self.path)
        with self.assertRaises(ValueError):
            _make(n=31).load_state(self.path)

    def test_file_is_much_smaller_than_old_format(self):
        d = _trained(n=200, lam=20, gens=15)
        old_path = self.path + ".old.npz"
        _save_old_format(d, old_path)
        d.save_state(self.path)
        self.assertLess(os.path.getsize(self.path), 0.4 * os.path.getsize(old_path))


if __name__ == "__main__":
    unittest.main(verbosity=2)
