"""Tests for the ViZDoom game adapter (engine mocked via scenario_info)."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from framework.game_adapter import GAME_ADAPTERS


class TestVizDoomAdapter(unittest.TestCase):
    def _adapter(self):
        return GAME_ADAPTERS["vizdoom"]()

    def test_name_and_config_dir(self):
        a = self._adapter()
        self.assertEqual(a.name, "vizdoom")
        self.assertEqual(a.config_dir, "games/vizdoom/config")

    def test_experiment_dir_embeds_policy_and_scenario(self):
        a = self._adapter()
        d = a.experiment_dir("run1", {"map_name": "basic", "policy_type": "cnn_discrete"}, None)
        self.assertEqual(d, "experiments/vizdoom/cnn_discrete/basic/run1")
        self.assertEqual(a.experiment_dir_root({"map_name": "basic"}, None), "experiments/vizdoom/cnn_discrete/basic")

    def test_track_override_and_sanitising(self):
        a = self._adapter()
        self.assertEqual(a.track_label({"map_name": "basic"}, "defend_the_center"), "defend_the_center")
        self.assertNotIn("/", a.track_label({"map_name": "a/b c"}, None))
        self.assertEqual(a.track_label({}, None), "basic")

    def test_probe_and_warmup_disabled(self):
        a = self._adapter()
        self.assertIsNone(a.build_probe({}))
        self.assertIsNone(a.build_warmup({}))

    def _spec(self, tp, **extra):
        a = self._adapter()
        with patch("games.vizdoom.adapter.scenario_info", return_value=(["l", "r", "a"], ["ammo2", "health"])):
            return a.build_game_spec("x", "exp", "w.yaml", "r.yaml", tp, None)

    def test_build_game_spec_shapes_and_injects_channels(self):
        tp = {"policy_type": "cnn_discrete", "in_game_episode_s": 10.0, "frame_stack": 3}
        spec = self._spec(tp)
        self.assertEqual(spec.game_name, "vizdoom")
        self.assertEqual(spec.head_names, ["action"])
        self.assertEqual(spec.discrete_actions.shape, (8, 1))
        self.assertEqual(spec.obs_spec.names, ["time_frac", "ammo2", "health"])
        self.assertEqual(tp["policy_params"]["_n_channels"], 3)

    def test_single_action_mode(self):
        spec = self._spec({"in_game_episode_s": 10.0, "action_mode": "single"})
        self.assertEqual(spec.discrete_actions.shape, (4, 1))
        np.testing.assert_array_equal(spec.discrete_actions[:, 0], np.arange(4))

    def test_non_cnn_policy_rejected_with_hint(self):
        with self.assertRaises(ValueError) as ctx:
            self._spec({"policy_type": "genetic", "in_game_episode_s": 10.0})
        self.assertIn("cnn_discrete", str(ctx.exception))

    def test_cnn_discrete_registered_for_vizdoom(self):
        import framework.policies as pol  # noqa: PLC0415

        ok, _ = pol.POLICY_REGISTRY["cnn_discrete"].compatible_with("vizdoom")
        self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()
