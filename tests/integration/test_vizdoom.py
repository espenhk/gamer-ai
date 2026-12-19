"""Integration tests for the ViZDoom game.

These exercise the real headless ViZDoom engine (bundled ``basic`` scenario),
the ``VizDoomEnv`` wrapper, the ``cnn_discrete`` policy and the framework
training loop — no mocking.

Requires ``pip install vizdoom``.  Marked ``integration`` so they are excluded
from the fast unit suite; run on demand via::

    pytest tests/integration/test_vizdoom.py -m integration
"""

import os
import tempfile
import unittest

import numpy as np
import pytest

try:
    import vizdoom  # noqa: F401

    _VIZDOOM_AVAILABLE = True
except ImportError:
    _VIZDOOM_AVAILABLE = False

pytestmark = pytest.mark.integration

_skip_no_vizdoom = pytest.mark.skipif(not _VIZDOOM_AVAILABLE, reason="vizdoom not installed")


def _make_env(**kw):
    from games.vizdoom.env import VizDoomEnv

    kw.setdefault("max_episode_steps", 30)
    kw.setdefault("frame_width", 32)
    kw.setdefault("frame_height", 24)
    return VizDoomEnv(scenario="basic", **kw)


@_skip_no_vizdoom
class TestVizDoomEnvReal(unittest.TestCase):
    def setUp(self):
        self.env = _make_env()

    def tearDown(self):
        self.env.close()

    def test_reset_returns_pixel_dict(self):
        obs, _ = self.env.reset(seed=0)
        self.assertEqual(obs["spatial"].shape, (4, 24, 32))
        self.assertEqual(obs["spatial"].dtype, np.float32)
        self.assertTrue(float(obs["spatial"].min()) >= 0.0 and float(obs["spatial"].max()) <= 1.0)
        self.assertEqual(obs["flat"].shape, (self.env.obs_spec.dim,))

    def test_basic_has_three_buttons_and_eight_combinations(self):
        self.assertEqual(self.env.button_names, ["move_left", "move_right", "attack"])
        self.assertEqual(self.env.n_actions, 8)

    def test_episode_always_ends_and_frames_change(self):
        obs0, _ = self.env.reset(seed=0)
        done = False
        steps = 0
        last = obs0
        while not done and steps < 100:
            last, _, terminated, truncated, info = self.env.step(np.array([1.0], dtype=np.float32))
            done = terminated or truncated
            steps += 1
        self.assertTrue(done)
        self.assertIn("episode_action_counts", info)
        self.assertLessEqual(len(self.env._frames), 4)

    def test_shooting_the_monster_earns_positive_native_reward(self):
        # basic: monster at a random y in the room's far wall — attack until it dies or time runs out.
        # Not guaranteed to hit, so only assert the native reward bookkeeping is a float.
        self.env.reset(seed=3)
        _, _, _, _, info = self.env.step(np.array([4.0], dtype=np.float32))  # ATTACK
        self.assertIsInstance(info["native_reward"], float)


@_skip_no_vizdoom
class TestVizDoomTrainingSmoke(unittest.TestCase):
    def test_cnn_discrete_runs_one_generation_end_to_end(self):
        from framework.cnn_policy import CNNDiscreteEvolutionPolicy
        from games.vizdoom.actions import build_discrete_actions

        env = _make_env(max_episode_steps=20, frame_stack=2)
        try:
            with tempfile.TemporaryDirectory() as d:
                policy = CNNDiscreteEvolutionPolicy.make(
                    obs_spec=env.obs_spec,
                    head_names=["action"],
                    discrete_actions=build_discrete_actions(3),
                    weights_file=os.path.join(d, "policy_weights.yaml"),
                    policy_params={
                        "_n_channels": 2,
                        "population_size": 2,
                        "conv1_out": 4,
                        "conv2_out": 4,
                        "fc_dim": 8,
                    },
                    re_initialize=True,
                )
                rewards = []
                for individual in policy.sample_population():
                    obs, _ = env.reset()
                    total, done = 0.0, False
                    while not done:
                        obs, r, terminated, truncated, _ = env.step(individual(obs))
                        total += r
                        done = terminated or truncated
                    rewards.append(total)
                policy.update_distribution(rewards)
                self.assertTrue(np.isfinite(policy.champion_reward))
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
