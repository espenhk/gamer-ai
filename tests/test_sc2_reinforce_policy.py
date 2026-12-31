"""Tests for SC2REINFORCEPolicy in games/sc2/sc2_policies.py.

Covers:
  - Two-head forward pass shapes (fn head / spatial head).
  - Masked fn sampling never selects an unavailable function.
  - Gradients flow to both heads and the trunk after on_episode_end().
  - Analytic gradients of both heads match numerical ones (issue #652).
  - The Gaussian spatial head learns to click a target given in the observation.
  - Sampling versus mean (play / eval), and weights saved without spatial_std.
  - Multi-step episodes learn at the default gamma with the value head (issue #658).
  - Entropy term produces different updates than entropy_coeff=0.
  - Serialisation round-trip (to_cfg / from_cfg, save / load, trainer state).
  - available_fn_ids caching via update() kwargs.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from framework.obs_spec import ObsDim, ObsSpec
from framework.reinforce import TwoHeadREINFORCEPolicy
from games.sc2.obs_spec import SC2_LADDER_OBS_SPEC, SC2_MINIGAME_OBS_SPEC
from games.sc2.sc2_policies import (
    N_FUNCTION_IDS,
    N_GRID_CELLS,
    SC2REINFORCEPolicy,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_policy(
    obs_spec=None,
    hidden_sizes: list[int] | None = None,
    learning_rate: float = 0.001,
    gamma: float = 0.99,
    entropy_coeff: float = 0.01,
    baseline: str = "running_mean",
    seed: int = 0,
) -> SC2REINFORCEPolicy:
    spec = obs_spec or SC2_MINIGAME_OBS_SPEC
    return SC2REINFORCEPolicy(
        obs_spec=spec,
        hidden_sizes=hidden_sizes or [16, 8],
        learning_rate=learning_rate,
        gamma=gamma,
        entropy_coeff=entropy_coeff,
        baseline=baseline,
        seed=seed,
    )


def _rand_obs(obs_spec=None, seed: int = 42) -> np.ndarray:
    spec = obs_spec or SC2_MINIGAME_OBS_SPEC
    return np.random.default_rng(seed).standard_normal(spec.dim).astype(np.float32)


# ---------------------------------------------------------------------------
# Forward pass shape tests
# ---------------------------------------------------------------------------


class TestSC2REINFORCEForwardShapes(unittest.TestCase):
    def setUp(self):
        self.policy = _make_policy(seed=0)

    def test_call_returns_4_vector(self):
        obs = _rand_obs()
        act = self.policy(obs)
        self.assertEqual(act.shape, (4,))

    def test_fn_idx_in_valid_range(self):
        obs = _rand_obs()
        for _ in range(30):
            act = self.policy(obs)
            self.assertGreaterEqual(int(act[0]), 0)
            self.assertLess(int(act[0]), N_FUNCTION_IDS)

    def test_spatial_coords_in_unit_range(self):
        obs = _rand_obs()
        for _ in range(30):
            act = self.policy(obs)
            self.assertGreaterEqual(float(act[1]), 0.0)
            self.assertLessEqual(float(act[1]), 1.0)
            self.assertGreaterEqual(float(act[2]), 0.0)
            self.assertLessEqual(float(act[2]), 1.0)

    def test_queue_is_zero(self):
        obs = _rand_obs()
        for _ in range(10):
            act = self.policy(obs)
            self.assertEqual(float(act[3]), 0.0)

    def test_spatial_coords_vary_continuously(self):
        """(x, y) from the sigmoid head must vary over multiple observations."""
        xs, ys = [], []
        for seed in range(20):
            obs = _rand_obs(seed=seed)
            act = self.policy(obs)
            xs.append(float(act[1]))
            ys.append(float(act[2]))
        # Sigmoid of different logits produces different values — not all identical.
        self.assertGreater(max(xs) - min(xs), 0.0, "x coords all identical")
        self.assertGreater(max(ys) - min(ys), 0.0, "y coords all identical")

    def test_ladder_obs_spec(self):
        p = _make_policy(obs_spec=SC2_LADDER_OBS_SPEC)
        obs = _rand_obs(obs_spec=SC2_LADDER_OBS_SPEC)
        act = p(obs)
        self.assertEqual(act.shape, (4,))

    def test_trunk_weights_shape(self):
        p = _make_policy(hidden_sizes=[32, 16])
        obs_dim = SC2_MINIGAME_OBS_SPEC.dim
        # trunk layers: obs_dim→32, 32→16
        self.assertEqual(p._trunk_w[0].shape, (32, obs_dim))
        self.assertEqual(p._trunk_w[1].shape, (16, 32))

    def test_fn_head_weight_shape(self):
        p = _make_policy(hidden_sizes=[16])
        self.assertEqual(p._fn_w.shape, (N_FUNCTION_IDS, 16))

    def test_spatial_head_weight_shape(self):
        p = _make_policy(hidden_sizes=[16])
        self.assertEqual(p._sp_w.shape, (N_GRID_CELLS, 16))

    def test_empty_hidden_sizes_uses_obs_dim_directly(self):
        """With hidden_sizes=[], heads connect directly to obs."""
        obs_dim = SC2_MINIGAME_OBS_SPEC.dim
        p = SC2REINFORCEPolicy(obs_spec=SC2_MINIGAME_OBS_SPEC, hidden_sizes=[])
        self.assertEqual(p._fn_w.shape, (N_FUNCTION_IDS, obs_dim))
        self.assertEqual(p._sp_w.shape, (N_GRID_CELLS, obs_dim))
        obs = _rand_obs()
        act = p(obs)
        self.assertEqual(act.shape, (4,))


# ---------------------------------------------------------------------------
# Available-actions masking tests
# ---------------------------------------------------------------------------


class TestSC2REINFORCEMasking(unittest.TestCase):
    def test_masking_never_selects_unavailable_fn(self):
        """When only fn_idx=2 is available, policy must always select it."""
        policy = _make_policy(seed=1)
        obs = _rand_obs(seed=5)
        # Manually cache available_fn_ids = {2}
        policy._available_fn_ids = {2}
        for _ in range(50):
            act = policy(obs)
            self.assertEqual(int(act[0]), 2, f"Expected fn_idx=2 but got {int(act[0])}")

    def test_masking_with_subset_of_fns(self):
        """With only {0, 1} available, fn_idx must be in {0, 1}."""
        policy = _make_policy(seed=2)
        obs = _rand_obs(seed=9)
        policy._available_fn_ids = {0, 1}
        for _ in range(50):
            act = policy(obs)
            self.assertIn(int(act[0]), {0, 1})

    def test_no_masking_when_available_fn_ids_none(self):
        """With no masking, all fn_idx values are possible over many samples."""
        policy = _make_policy(seed=3)
        obs = _rand_obs(seed=11)
        policy._available_fn_ids = None
        seen = set()
        for _ in range(300):
            act = policy(obs)
            seen.add(int(act[0]))
        # With random weights and 300 samples, at least 2 distinct fn_idx expected.
        self.assertGreater(len(seen), 1)

    def test_fallback_to_no_op_when_all_masked(self):
        """If the available set is empty, policy falls back to fn_idx=0 (no_op)."""
        policy = _make_policy(seed=4)
        obs = _rand_obs(seed=7)
        policy._available_fn_ids = set()  # empty → _build_fn_mask forces mask[0]=True
        for _ in range(20):
            act = policy(obs)
            self.assertEqual(int(act[0]), 0)

    def test_update_caches_available_fn_ids(self):
        """update() with info dict should cache available_fn_ids for next call."""
        policy = _make_policy()
        obs = _rand_obs()
        policy(obs)
        policy.update(obs, np.zeros(4), 1.0, obs, False, info={"available_fn_ids": {1, 3}})
        self.assertEqual(policy._available_fn_ids, {1, 3})

    def test_update_without_info_leaves_cache_unchanged(self):
        """update() without info kwarg must not alter existing cache."""
        policy = _make_policy()
        policy._available_fn_ids = {0, 2}
        obs = _rand_obs()
        policy(obs)
        policy.update(obs, np.zeros(4), 1.0, obs, False)
        self.assertEqual(policy._available_fn_ids, {0, 2})

    def test_update_with_none_available_fn_ids_does_not_cache(self):
        """info["available_fn_ids"] = None should not overwrite existing cache."""
        policy = _make_policy()
        policy._available_fn_ids = {1}
        obs = _rand_obs()
        policy(obs)
        policy.update(obs, np.zeros(4), 1.0, obs, False, info={"available_fn_ids": None})
        # available is None in info → condition `if available is not None` fails
        self.assertEqual(policy._available_fn_ids, {1})


# ---------------------------------------------------------------------------
# Episode buffer tests
# ---------------------------------------------------------------------------


class TestSC2REINFORCEBuffers(unittest.TestCase):
    def test_episode_buffers_fill_on_call(self):
        policy = _make_policy()
        obs = _rand_obs()
        for _ in range(5):
            policy(obs)
            policy.update(obs, np.zeros(4), 1.0, obs, False)
        self.assertEqual(len(policy._ep_grads), 5)
        self.assertEqual(len(policy._ep_rewards), 5)

    def test_episode_buffers_clear_after_on_episode_end(self):
        policy = _make_policy()
        obs = _rand_obs()
        policy(obs)
        policy.update(obs, np.zeros(4), 1.0, obs, True)
        policy.on_episode_end()
        self.assertEqual(len(policy._ep_grads), 0)
        self.assertEqual(len(policy._ep_rewards), 0)

    def test_on_episode_end_empty_buffer_is_noop(self):
        policy = _make_policy()
        policy.on_episode_end()  # should not raise

    def test_on_episode_start_clears_buffers(self):
        policy = _make_policy()
        obs = _rand_obs()
        policy(obs)
        policy.update(obs, np.zeros(4), 0.5, obs, False)
        policy.on_episode_start()
        self.assertEqual(len(policy._ep_grads), 0)
        self.assertEqual(len(policy._ep_rewards), 0)

    def test_on_episode_start_primes_available_fn_ids_from_reset_info(self):
        """on_episode_start(info={...}) with available_fn_ids primes the mask."""
        policy = _make_policy()
        policy.on_episode_start(info={"available_fn_ids": {0, 2}})
        self.assertEqual(policy._available_fn_ids, {0, 2})

    def test_on_episode_start_clears_stale_mask_when_no_reset_info(self):
        """on_episode_start() without info resets the mask to None (no masking)."""
        policy = _make_policy()
        policy._available_fn_ids = {1, 3}  # simulate stale terminal-state mask
        policy.on_episode_start()  # no info kwarg
        self.assertIsNone(policy._available_fn_ids)

    def test_on_episode_start_clears_stale_mask_when_info_has_none_fn_ids(self):
        """on_episode_start(info={"available_fn_ids": None}) clears the mask."""
        policy = _make_policy()
        policy._available_fn_ids = {1}
        policy.on_episode_start(info={"available_fn_ids": None})
        self.assertIsNone(policy._available_fn_ids)


# ---------------------------------------------------------------------------
# Gradient / weight update tests
# ---------------------------------------------------------------------------


class TestSC2REINFORCEGradients(unittest.TestCase):
    def _run_episode(self, policy, obs, reward=1.0) -> SC2REINFORCEPolicy:
        policy(obs)
        policy.update(obs, np.zeros(4), reward, obs, True)
        policy.on_episode_end()
        return policy

    def test_trunk_weights_change_after_update(self):
        policy = _make_policy(learning_rate=1.0, entropy_coeff=0.0, seed=10)
        obs = _rand_obs(seed=20)
        w_before = [w.copy() for w in policy._trunk_w]
        self._run_episode(policy, obs, reward=10.0)
        changed = any(not np.allclose(wb, wa) for wb, wa in zip(w_before, policy._trunk_w))
        self.assertTrue(changed, "Trunk weights unchanged after gradient step")

    def test_fn_head_weights_change_after_update(self):
        policy = _make_policy(learning_rate=1.0, entropy_coeff=0.0, seed=11)
        obs = _rand_obs(seed=21)
        fn_before = policy._fn_w.copy()
        self._run_episode(policy, obs, reward=10.0)
        self.assertFalse(np.allclose(fn_before, policy._fn_w), "fn_head weights unchanged after gradient step")

    def test_spatial_head_weights_change_after_update(self):
        policy = _make_policy(learning_rate=1.0, entropy_coeff=0.0, seed=12)
        obs = _rand_obs(seed=22)
        sp_before = policy._sp_w.copy()
        self._run_episode(policy, obs, reward=10.0)
        self.assertFalse(np.allclose(sp_before, policy._sp_w), "spatial_head weights unchanged after gradient step")

    def test_entropy_coeff_changes_gradient(self):
        """Entropy term should produce different weight updates than entropy=0."""
        obs = _rand_obs(seed=30)

        def _weights_after(entropy_coeff):
            p = _make_policy(learning_rate=0.5, entropy_coeff=entropy_coeff, seed=5)
            p(obs)
            p.update(obs, np.zeros(4), 1.0, obs, True)
            p.on_episode_end()
            return np.concatenate([w.ravel() for w in p._trunk_w] + [p._fn_w.ravel(), p._sp_w.ravel()])

        w_no_ent = _weights_after(0.0)
        w_with_ent = _weights_after(1.0)
        self.assertFalse(np.allclose(w_no_ent, w_with_ent), "Entropy coeff should change gradient direction")

    def test_masking_excludes_unavailable_from_gradient(self):
        """With only fn_idx=0 available, fn_head gradient for idx≥1 must be 0."""
        policy = _make_policy(learning_rate=1.0, entropy_coeff=0.0, seed=7)
        policy._available_fn_ids = {0}
        obs = _rand_obs(seed=8)
        fn_before = policy._fn_w.copy()
        policy(obs)
        policy.update(obs, np.zeros(4), 5.0, obs, True)
        policy.on_episode_end()
        # Rows 1–5 should not have changed (zero gradient for unavailable).
        np.testing.assert_array_equal(
            fn_before[1:],
            policy._fn_w[1:],
            err_msg="Unavailable fn rows changed after masked gradient step",
        )

    def test_gradient_direction_increases_selected_fn_prob(self):
        """After training with reward, the selected fn_idx prob should increase."""
        np.random.seed(99)
        policy = _make_policy(
            hidden_sizes=[32],
            learning_rate=0.5,
            gamma=1.0,
            entropy_coeff=0.0,
            baseline="none",
            seed=0,
        )
        obs = _rand_obs(seed=5)

        # Force fn_idx=1 always by overriding grads after each call.
        target_fn = 1

        def _prob_fn1():
            obs_norm = obs / policy._scales
            h_last, _, _ = policy._trunk_forward(obs_norm)
            fn_logits = policy._fn_w @ h_last + policy._fn_b
            probs = policy._softmax(fn_logits)
            return float(probs[target_fn])

        prob_before = _prob_fn1()

        for _ in range(50):
            policy(obs)
            # Override the cached fn_idx to always be target_fn.
            entry = policy._ep_grads[-1]
            policy._ep_grads[-1] = entry._replace(fn_idx=target_fn)
            policy.update(obs, np.zeros(4), 10.0, obs, True)
            policy.on_episode_end()

        prob_after = _prob_fn1()
        self.assertGreater(prob_after, prob_before, "REINFORCE did not increase prob of rewarded fn_idx")


# ---------------------------------------------------------------------------
# Serialisation tests
# ---------------------------------------------------------------------------


class TestSC2REINFORCESerialization(unittest.TestCase):
    def test_to_cfg_contains_required_keys(self):
        policy = _make_policy()
        cfg = policy.to_cfg()
        for key in (
            "policy_type",
            "hidden_sizes",
            "learning_rate",
            "gamma",
            "entropy_coeff",
            "baseline",
            "trunk_weights",
            "trunk_biases",
            "fn_weights",
            "fn_biases",
            "sp_weights",
            "sp_biases",
        ):
            self.assertIn(key, cfg)

    def test_policy_type_string(self):
        policy = _make_policy()
        self.assertEqual(policy.to_cfg()["policy_type"], "sc2_reinforce")

    def test_from_cfg_restores_trunk_weights(self):
        p1 = _make_policy(seed=1)
        cfg = p1.to_cfg()
        p2 = SC2REINFORCEPolicy.from_cfg(cfg, SC2_MINIGAME_OBS_SPEC)
        for w1, w2 in zip(p1._trunk_w, p2._trunk_w):
            np.testing.assert_array_equal(w1, w2)
        for b1, b2 in zip(p1._trunk_b, p2._trunk_b):
            np.testing.assert_array_equal(b1, b2)

    def test_from_cfg_restores_fn_head(self):
        p1 = _make_policy(seed=2)
        cfg = p1.to_cfg()
        p2 = SC2REINFORCEPolicy.from_cfg(cfg, SC2_MINIGAME_OBS_SPEC)
        np.testing.assert_array_equal(p1._fn_w, p2._fn_w)
        np.testing.assert_array_equal(p1._fn_b, p2._fn_b)

    def test_from_cfg_restores_spatial_head(self):
        p1 = _make_policy(seed=3)
        cfg = p1.to_cfg()
        p2 = SC2REINFORCEPolicy.from_cfg(cfg, SC2_MINIGAME_OBS_SPEC)
        np.testing.assert_array_equal(p1._sp_w, p2._sp_w)
        np.testing.assert_array_equal(p1._sp_b, p2._sp_b)

    def test_from_cfg_restores_hyperparams(self):
        p1 = _make_policy(
            hidden_sizes=[32],
            learning_rate=0.0005,
            gamma=0.98,
            entropy_coeff=0.1,
            baseline="none",
        )
        cfg = p1.to_cfg()
        p2 = SC2REINFORCEPolicy.from_cfg(cfg, SC2_MINIGAME_OBS_SPEC)
        self.assertEqual(p2._hidden, [32])
        self.assertAlmostEqual(p2._lr, 0.0005)
        self.assertAlmostEqual(p2._gamma, 0.98)
        self.assertAlmostEqual(p2._entropy_coeff, 0.1)
        self.assertEqual(p2._baseline_type, "none")

    def test_yaml_round_trip(self):
        p1 = _make_policy(seed=4)
        with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False) as f:
            path = f.name
        try:
            p1.save(path)
            import yaml

            with open(path) as f:
                cfg = yaml.safe_load(f)
            p2 = SC2REINFORCEPolicy.from_cfg(cfg, SC2_MINIGAME_OBS_SPEC)
        finally:
            os.unlink(path)
        for w1, w2 in zip(p1._trunk_w, p2._trunk_w):
            np.testing.assert_array_almost_equal(w1, w2, decimal=5)
        np.testing.assert_array_almost_equal(p1._fn_w, p2._fn_w, decimal=5)
        np.testing.assert_array_almost_equal(p1._sp_w, p2._sp_w, decimal=5)

    def test_trainer_state_round_trip(self):
        policy = _make_policy()
        obs = _rand_obs()
        # Run a few episodes to shift the baseline.
        for _ in range(3):
            policy(obs)
            policy.update(obs, np.zeros(4), 5.0, obs, True)
            policy.on_episode_end()
        self.assertNotEqual(policy._baseline_val, 0.0, "Expected baseline_val to change after training")
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            path = f.name
        try:
            policy.save_trainer_state(path)
            p2 = _make_policy()
            p2.load_trainer_state(path)
            self.assertAlmostEqual(policy._baseline_val, p2._baseline_val, places=10)
        finally:
            os.unlink(path)

    def test_trainer_state_obs_dim_mismatch_raises(self):
        p1 = _make_policy(obs_spec=SC2_MINIGAME_OBS_SPEC)
        p2 = _make_policy(obs_spec=SC2_LADDER_OBS_SPEC)
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            path = f.name
        try:
            p1.save_trainer_state(path)
            with self.assertRaises(ValueError):
                p2.load_trainer_state(path)
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# Race mask tests
# ---------------------------------------------------------------------------


class TestSC2REINFORCERaceMask(unittest.TestCase):
    """Permanent race filter via overridden _build_fn_mask."""

    def test_default_race_allows_all_fn_ids(self):
        p = _make_policy()
        mask = p._build_fn_mask(None)
        # All function IDs should be unmasked for race="random".
        self.assertTrue(mask.all())

    def test_terran_race_blocks_zerg_fn_ids(self):
        from games.sc2.actions import _ZERG_FN_IDS

        p = SC2REINFORCEPolicy(obs_spec=SC2_MINIGAME_OBS_SPEC, race="terran")
        mask = p._build_fn_mask(None)
        for i in _ZERG_FN_IDS:
            self.assertFalse(mask[i], f"fn_idx={i} should be masked for terran")

    def test_terran_race_allows_terran_fn_ids(self):
        from games.sc2.actions import _TERRAN_FN_IDS

        p = SC2REINFORCEPolicy(obs_spec=SC2_MINIGAME_OBS_SPEC, race="terran")
        mask = p._build_fn_mask(None)
        for i in _TERRAN_FN_IDS:
            self.assertTrue(mask[i], f"fn_idx={i} should be allowed for terran")

    def test_race_and_available_combined(self):
        """Race mask and per-step mask are both applied."""
        p = SC2REINFORCEPolicy(obs_spec=SC2_MINIGAME_OBS_SPEC, race="terran")
        # Only fn_idx=0 available per step; 0 is also in Terran race.
        mask = p._build_fn_mask({0})
        self.assertTrue(mask[0])
        for i in range(1, N_FUNCTION_IDS):
            self.assertFalse(mask[i])

    def test_from_cfg_restores_race(self):
        p = SC2REINFORCEPolicy(obs_spec=SC2_MINIGAME_OBS_SPEC, race="terran")
        cfg = p.to_cfg()
        p2 = SC2REINFORCEPolicy.from_cfg(cfg, SC2_MINIGAME_OBS_SPEC)
        from games.sc2.actions import fn_ids_for_race

        self.assertEqual(p2._race_fn_ids, fn_ids_for_race("terran"))

    def test_construct_or_resume_reads_agent_race(self):
        p = SC2REINFORCEPolicy._construct_or_resume(
            obs_spec=SC2_MINIGAME_OBS_SPEC,
            head_names=["fn_idx", "x", "y", "queue"],
            discrete_actions=None,
            weights_file="/nonexistent/path.yaml",
            policy_params={"_agent_race": "terran"},
            re_initialize=True,
        )
        from games.sc2.actions import fn_ids_for_race

        self.assertEqual(p._race_fn_ids, fn_ids_for_race("terran"))


# ---------------------------------------------------------------------------
# Gaussian spatial head (issue #652)
# ---------------------------------------------------------------------------

_XY_SPEC = ObsSpec([ObsDim("target_x", 1.0, ""), ObsDim("target_y", 1.0, "")])
_MOVE_ONLY = {"available_fn_ids": {2}}  # Move_screen


class TestGradientCheck(unittest.TestCase):
    """Numerical against analytic gradient on a tiny float64 instance."""

    ENTROPY = 0.3
    STD = 0.2

    def setUp(self):
        self.policy = TwoHeadREINFORCEPolicy(
            _XY_SPEC,
            n_fn_ids=3,
            n_spatial=2,
            action_fn=lambda fn, xy: np.array([fn, *xy]),
            hidden_sizes=[4, 3],
            entropy_coeff=self.ENTROPY,
            spatial_std=self.STD,
            spatial_fn_ids={1, 2},
            seed=3,
        )
        p = self.policy
        p._trunk_w = [w.astype(np.float64) for w in p._trunk_w]
        p._trunk_b = [b.astype(np.float64) + 0.1 for b in p._trunk_b]
        p._fn_w, p._fn_b = p._fn_w.astype(np.float64), p._fn_b.astype(np.float64)
        p._sp_w, p._sp_b = p._sp_w.astype(np.float64), p._sp_b.astype(np.float64)

        rng = np.random.default_rng(5)
        self.obs = rng.uniform(0.2, 1.0, (12, 2)).astype(np.float32)
        for o in self.obs:
            p(o)
        self.advantages = rng.standard_normal(len(self.obs))
        used = [e.sp_used for e in p._ep_grads]
        self.assertEqual(used, [e.fn_idx != 0 for e in p._ep_grads])
        self.assertTrue(any(used) and not all(used), "need steps with and without a coordinate")

    def _objective(self) -> float:
        p = self.policy
        total = 0.0
        for o, e, adv in zip(self.obs, p._ep_grads, self.advantages):
            h = p._trunk_forward(o / p._scales)[0]
            probs = p._softmax(p._fn_w @ h + p._fn_b)
            logp = np.log(probs[e.fn_idx])
            if e.fn_idx != 0:
                mu = 1.0 / (1.0 + np.exp(-(p._sp_w @ h + p._sp_b)))
                logp += -0.5 * np.sum(((e.sp_sample - mu) / self.STD) ** 2)
            total += adv * logp - self.ENTROPY * np.sum(probs * np.log(probs))
        return float(total)

    def _numerical(self, param: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        grad = np.zeros_like(param)
        for idx in np.ndindex(param.shape):
            old = param[idx]
            param[idx] = old + eps
            up = self._objective()
            param[idx] = old - eps
            down = self._objective()
            param[idx] = old
            grad[idx] = (up - down) / (2 * eps)
        return grad

    def test_both_heads_and_trunk(self):
        p = self.policy
        dW_trunk, dB_trunk, dW_fn, dB_fn, dW_sp, dB_sp = p._episode_gradients(self.advantages)
        pairs = [(p._fn_w, dW_fn), (p._fn_b, dB_fn), (p._sp_w, dW_sp), (p._sp_b, dB_sp)]
        pairs += list(zip(p._trunk_w, dW_trunk)) + list(zip(p._trunk_b, dB_trunk))
        for param, analytic in pairs:
            np.testing.assert_allclose(analytic, self._numerical(param), rtol=1e-4, atol=1e-5)
        self.assertGreater(float(np.abs(dW_sp).max()), 1e-2)


class TestSpatialHeadLearns(unittest.TestCase):
    """One-step task: reward is minus the distance from the click to a target in the obs."""

    def test_click_moves_to_the_target(self):
        policy = SC2REINFORCEPolicy(_XY_SPEC, hidden_sizes=[32], learning_rate=0.01, entropy_coeff=0.0, seed=0)
        eval_targets = np.random.default_rng(999).uniform(0.2, 0.8, (200, 2)).astype(np.float32)

        def _mean_click_error() -> float:
            policy.spatial_sampling = False
            policy.on_episode_start(info=_MOVE_ONLY)
            errors = [np.linalg.norm(policy(o)[1:3] - o) for o in eval_targets]
            policy.on_episode_start(info=_MOVE_ONLY)  # drop the evaluation steps
            policy.spatial_sampling = True
            return float(np.mean(errors))

        before = _mean_click_error()
        rng = np.random.default_rng(100)
        for _ in range(6000):
            target = rng.uniform(0.2, 0.8, 2).astype(np.float32)
            policy.on_episode_start(info=_MOVE_ONLY)
            action = policy(target)
            reward = -float(np.linalg.norm(action[1:3] - target))
            policy.update(target, action, reward, target, True, info=_MOVE_ONLY)
            policy.on_episode_end()

        self.assertGreater(before, 0.2)
        self.assertLess(_mean_click_error(), 0.08)


def _train_multistep(seed: int, steps: int = 60, episodes: int = 1000, **params) -> tuple[float, float]:
    """Per-click reward for closeness to a target in the obs; returns mean click error before and after."""
    policy = SC2REINFORCEPolicy(_XY_SPEC, learning_rate=0.01, entropy_coeff=0.0, seed=seed, **params)
    eval_targets = np.random.default_rng(999).uniform(0.2, 0.8, (200, 2)).astype(np.float32)

    def _error() -> float:
        policy.spatial_sampling = False
        policy.on_episode_start(info=_MOVE_ONLY)
        errors = [np.linalg.norm(policy(o)[1:3] - o) for o in eval_targets]
        policy.on_episode_start(info=_MOVE_ONLY)  # drop the evaluation steps
        policy.spatial_sampling = True
        return float(np.mean(errors))

    before = _error()
    rng = np.random.default_rng(100 + seed)
    for _ in range(episodes):
        observations = rng.uniform(0.2, 0.8, (steps + 1, 2)).astype(np.float32)
        policy.on_episode_start(info=_MOVE_ONLY)
        for t in range(steps):
            action = policy(observations[t])
            reward = -float(np.linalg.norm(action[1:3] - observations[t]))
            policy.update(observations[t], action, reward, observations[t + 1], t == steps - 1, info=_MOVE_ONLY)
        policy.on_episode_end()
    return before, _error()


class TestMultiStepLearning(unittest.TestCase):
    """60-step episodes at the default gamma, 0.995 (issue #658)."""

    def test_click_learns_at_the_default_gamma(self):
        before, after = _train_multistep(seed=0)
        self.assertGreater(before, 0.25)
        self.assertLess(after, 0.12)


class TestValueBaseline(unittest.TestCase):
    def _episode(self, policy, rewards, info=None) -> None:
        obs = np.full(2, 0.5, dtype=np.float32)
        policy.on_episode_start(info=_MOVE_ONLY)
        for t, reward in enumerate(rewards):
            action = policy(obs)
            done = t == len(rewards) - 1
            step_info = {**_MOVE_ONLY, **(info or {})} if done else _MOVE_ONLY
            policy.update(obs, action, reward, obs, done, info=step_info)
        policy.on_episode_end()

    def test_value_head_learns_the_return(self):
        # Reward 1 forever is worth 1 / (1 - gamma); a time limit does not cut that off.
        policy = SC2REINFORCEPolicy(_XY_SPEC, hidden_sizes=[4], learning_rate=0.0, gamma=0.9, seed=0)
        for _ in range(300):
            self._episode(policy, [1.0] * 20)
        h = policy._trunk_forward(np.full(2, 0.5, dtype=np.float32))[0]
        self.assertAlmostEqual(float(np.append(h, 1.0) @ policy._value_w), 10.0, delta=0.5)

    def _advantages(self, rewards, info=None, **params) -> list[float]:
        """Advantages of one episode when every state is worth 10, as given to the gradient."""
        policy = SC2REINFORCEPolicy(_XY_SPEC, hidden_sizes=[], learning_rate=0.0, gamma=0.5, seed=0, **params)
        policy._value_w[-1] = 10.0
        policy._value_reward_max = 100.0  # the clip is out of the way
        with patch.object(policy, "_episode_gradients", wraps=policy._episode_gradients) as gradients:
            self._episode(policy, rewards, info=info)
        return [float(a) for a in gradients.call_args[0][0]]

    def test_a_decided_game_has_no_future(self):
        self.assertEqual(self._advantages([0.0], {"player_outcome": 0.0}), [-5.0])
        self.assertEqual(self._advantages([0.0], {"player_outcome": 1.0}), [-10.0])

    def test_death_has_no_future_and_a_time_limit_does(self):
        def units(army, pixels):
            return {"player_outcome": None, "army_count": army, "screen_self_count": pixels}

        self.assertEqual(self._advantages([0.0], units(0.0, 0.0)), [-10.0])
        self.assertEqual(self._advantages([0.0], units(9.0, 80.0)), [-5.0])
        # Marines off screen are alive; an economy map has no army but its base.
        self.assertEqual(self._advantages([0.0], units(9.0, 0.0)), [-5.0])
        self.assertEqual(self._advantages([0.0], units(0.0, 400.0)), [-5.0])

    def test_gae_lambda_weights_later_steps(self):
        # Every state 10, gamma 0.5: deltas are r - 5 = -4, -3, -2.
        for lam, expected in (
            (0.0, [-4.0, -3.0, -2.0]),
            (0.5, [-4.875, -3.5, -2.0]),
            (1.0, [-6.0, -4.0, -2.0]),
        ):
            with self.subTest(gae_lambda=lam):
                raw = np.array(expected)
                normalised = (raw - raw.mean()) / (raw.std() + 1e-8)
                np.testing.assert_allclose(self._advantages([1.0, 2.0, 3.0], gae_lambda=lam), normalised)

    def test_values_cannot_exceed_the_largest_possible_return(self):
        policy = SC2REINFORCEPolicy(_XY_SPEC, hidden_sizes=[], learning_rate=0.0, gamma=0.5, seed=0)
        policy._value_w[-1] = 1e9
        with patch.object(policy, "_fit_value", wraps=policy._fit_value) as fit:
            self._episode(policy, [1.0, -3.0])
        # Bound 3 / (1 - 0.5) = 6 on the prediction, so no target passes 3 + 0.5 * 6.
        self.assertLessEqual(float(np.abs(fit.call_args[0][1]).max()), 6.0)
        self.assertEqual(policy._value_reward_max, 3.0)

    def test_resuming_an_older_baseline_warns(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "policy_weights.yaml")
            _make_policy().save(path)  # running_mean

            def resume(params):
                return SC2REINFORCEPolicy._construct_or_resume(
                    obs_spec=SC2_MINIGAME_OBS_SPEC,
                    head_names=[],
                    discrete_actions=None,
                    weights_file=path,
                    policy_params=params,
                    re_initialize=False,
                )

            for params in ({}, {"baseline": "value"}):
                with self.assertLogs("games.sc2.sc2_policies", "WARNING") as logs:
                    resume(params)
                self.assertIn("running_mean", logs.output[0])
            with self.assertNoLogs("games.sc2.sc2_policies", "WARNING"):
                resume({"baseline": "running_mean"})

    def test_episode_buffers_are_cleared(self):
        policy = _make_policy(baseline="value")
        obs = _rand_obs()
        for _ in range(3):
            policy(obs)
            policy.update(obs, np.zeros(4), 1.0, obs, True)
            policy.on_episode_end()
        self.assertEqual((policy._ep_grads, policy._ep_rewards, policy._last_next_obs), ([], [], None))

    def test_value_head_round_trips(self):
        saved = _make_policy(baseline="value", seed=6)
        saved._gae_lambda = 0.8
        obs = _rand_obs()
        saved(obs)
        saved.update(obs, np.zeros(4), 1.0, obs, True)
        saved.on_episode_end()
        self.assertTrue(saved._value_w.any())
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "policy_weights.yaml")
            state = os.path.join(d, "trainer_state.npz")
            saved.save(path)
            saved.save_trainer_state(state)
            with open(path) as f:
                loaded = SC2REINFORCEPolicy.from_cfg(yaml.safe_load(f), SC2_MINIGAME_OBS_SPEC)
            loaded.load_trainer_state(state)
        self.assertEqual((loaded._baseline_type, loaded._gae_lambda), ("value", 0.8))
        np.testing.assert_array_equal(saved._value_w, loaded._value_w)
        np.testing.assert_array_equal(saved._value_a, loaded._value_a)
        np.testing.assert_array_equal(saved._value_b, loaded._value_b)
        self.assertEqual(loaded._value_reward_max, 1.0)

    def test_files_from_before_the_value_head_keep_their_baseline(self):
        cfg = _make_policy().to_cfg()
        del cfg["value_weights"], cfg["gae_lambda"]
        loaded = SC2REINFORCEPolicy.from_cfg(cfg, SC2_MINIGAME_OBS_SPEC)
        self.assertEqual(loaded._baseline_type, "running_mean")
        self.assertFalse(loaded._value_w.any())

    def test_new_policy_uses_the_value_head(self):
        self.assertEqual(SC2REINFORCEPolicy(SC2_MINIGAME_OBS_SPEC)._baseline_type, "value")

    def test_gae_lambda_outside_unit_interval_is_rejected(self):
        with self.assertRaises(ValueError):
            SC2REINFORCEPolicy(SC2_MINIGAME_OBS_SPEC, gae_lambda=1.5)


class TestSpatialSampling(unittest.TestCase):
    def test_clicks_are_sampled_and_clipped(self):
        policy = _make_policy()
        policy._sp_b[:] = 10.0  # mean at the screen edge
        obs = _rand_obs()
        clicks = np.array([policy(obs)[1:3] for _ in range(100)])
        self.assertGreater(float(clicks.std()), 0.01)
        self.assertLessEqual(float(clicks.max()), 1.0)
        # The unclipped sample is what the gradient uses.
        self.assertGreater(max(float(e.sp_sample.max()) for e in policy._ep_grads), 1.0)

    def test_mean_without_sampling(self):
        policy = _make_policy(seed=4)
        policy.spatial_sampling = False
        obs = _rand_obs()
        h = policy._trunk_forward(obs / policy._scales)[0]
        mean = 1.0 / (1.0 + np.exp(-(policy._sp_w @ h + policy._sp_b)))
        for _ in range(5):
            np.testing.assert_allclose(policy(obs)[1:3], mean, rtol=1e-6)

    def test_step_without_coordinate_leaves_spatial_head_alone(self):
        policy = _make_policy(learning_rate=1.0)
        policy._available_fn_ids = {1}  # select_army
        sp_w, sp_b, fn_w = policy._sp_w.copy(), policy._sp_b.copy(), policy._fn_w.copy()
        policy._available_fn_ids = {0, 1}
        obs = _rand_obs()
        policy(obs)
        policy.update(obs, np.zeros(4), 5.0, obs, True)
        policy.on_episode_end()
        self.assertFalse(np.array_equal(fn_w, policy._fn_w))
        np.testing.assert_array_equal(sp_w, policy._sp_w)
        np.testing.assert_array_equal(sp_b, policy._sp_b)

    def test_mean_steps_leave_spatial_head_alone(self):
        policy = _make_policy(learning_rate=1.0)
        policy.spatial_sampling = False
        policy._available_fn_ids = {2}
        sp_w = policy._sp_w.copy()
        obs = _rand_obs()
        policy(obs)
        policy.update(obs, np.zeros(4), 5.0, obs, True)
        policy.on_episode_end()
        np.testing.assert_array_equal(sp_w, policy._sp_w)

    def test_non_positive_std_is_rejected(self):
        with self.assertRaises(ValueError):
            SC2REINFORCEPolicy(SC2_MINIGAME_OBS_SPEC, spatial_std=0.0)


class TestSpatialStdSerialization(unittest.TestCase):
    def _resume(self, cfg: dict, policy_params: dict) -> SC2REINFORCEPolicy:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "policy_weights.yaml")
            with open(path, "w") as f:
                yaml.safe_dump(cfg, f)
            return SC2REINFORCEPolicy._construct_or_resume(
                obs_spec=SC2_MINIGAME_OBS_SPEC,
                head_names=[],
                discrete_actions=None,
                weights_file=path,
                policy_params=policy_params,
                re_initialize=False,
            )

    def test_round_trip(self):
        saved = _make_policy(seed=6)
        saved._spatial_std = 0.25
        loaded = self._resume(saved.to_cfg(), {"spatial_std": 0.5})
        self.assertEqual(loaded._spatial_std, 0.25)
        np.testing.assert_array_equal(saved._sp_w, loaded._sp_w)
        self.assertEqual(loaded._spatial_fn_ids, saved._spatial_fn_ids)

    def test_weights_without_spatial_std_load(self):
        saved = _make_policy(seed=6)
        cfg = saved.to_cfg()
        del cfg["spatial_std"]
        for params, expected in (({}, 0.1), ({"spatial_std": 0.03}, 0.03)):
            loaded = self._resume(dict(cfg), params)
            self.assertEqual(loaded._spatial_std, expected)
            np.testing.assert_array_equal(saved._sp_w, loaded._sp_w)
            np.testing.assert_array_equal(saved._fn_w, loaded._fn_w)

    def test_new_policy_takes_std_from_params(self):
        with tempfile.TemporaryDirectory() as d:
            policy = SC2REINFORCEPolicy._construct_or_resume(
                obs_spec=SC2_MINIGAME_OBS_SPEC,
                head_names=[],
                discrete_actions=None,
                weights_file=os.path.join(d, "policy_weights.yaml"),
                policy_params={"spatial_std": 0.07},
                re_initialize=False,
            )
        self.assertEqual(policy._spatial_std, 0.07)


class TestGridTemplateLearningRate(unittest.TestCase):
    """The shipped grid template must not push clicks to the screen edge on noise alone (#658)."""

    def test_clicks_stay_off_the_edge(self):
        # Each seed catches some unsafe rates the other misses.
        for seed in (0, 4):
            with self.subTest(seed=seed):
                self.assertLess(self._share_at_edge(seed), 0.05)

    def _share_at_edge(self, seed: int) -> float:
        from grid_search import _build_policy_params, _expand_grid, _load_grid_config

        template = Path(__file__).parents[1] / "games/sc2/config/gs_reinforce_template.yaml"
        training_spec, reward_spec = _load_grid_config(str(template))[3:5]
        combos, _ = _expand_grid(training_spec, reward_spec)
        params = _build_policy_params(combos[0]["training_params"])
        keys = SC2REINFORCEPolicy.VALID_POLICY_PARAMS
        policy = SC2REINFORCEPolicy(SC2_MINIGAME_OBS_SPEC, seed=seed, **{k: v for k, v in params.items() if k in keys})

        # 60 episodes of 120 steps, random observations, sparse rewards unrelated to the click.
        rng = np.random.default_rng(1000 + seed)
        scales = SC2_MINIGAME_OBS_SPEC.scales
        info = {"available_fn_ids": {0, 1, 2, 3}}  # no_op, select_army, Move_screen, Attack_screen
        for _ in range(60):
            observations = rng.random((120, SC2_MINIGAME_OBS_SPEC.dim)).astype(np.float32) * scales
            rewards = (rng.random(120) < 0.02).astype(float)
            policy.on_episode_start(info=info)
            for obs, reward in zip(observations, rewards):
                action = policy(obs)
                policy.update(obs, action, float(reward), obs, False, info=info)
            policy.on_episode_end()

        policy.spatial_sampling = False
        policy.on_episode_start(info=info)
        observations = np.random.default_rng(7).random((500, SC2_MINIGAME_OBS_SPEC.dim)).astype(np.float32) * scales
        clicks = np.array([policy(o)[1:3] for o in observations])
        return float(np.mean((np.minimum(clicks, 1.0 - clicks) < 0.02).any(axis=1)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
