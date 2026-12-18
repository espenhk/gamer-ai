"""Tests for the ViZDoom reward calculator."""

from __future__ import annotations

import os
import tempfile
import unittest

import yaml

from games.vizdoom.reward import VizDoomRewardCalculator, VizDoomRewardConfig


def _calc(**kw) -> VizDoomRewardCalculator:
    return VizDoomRewardCalculator(VizDoomRewardConfig(**kw))


class TestVizDoomRewardConfig(unittest.TestCase):
    def test_defaults(self):
        cfg = VizDoomRewardConfig()
        self.assertEqual(cfg.native_reward_scale, 1.0)
        self.assertFalse(cfg.clip_sign)
        self.assertEqual(cfg.step_penalty, 0.0)
        self.assertEqual(cfg.terminal_bonus, 0.0)
        self.assertEqual(cfg.death_penalty, 0.0)

    def test_from_yaml_ignores_unknown_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "reward.yaml")
            with open(path, "w") as f:
                yaml.dump({"terminal_bonus": 50.0, "bogus": 1}, f)
            cfg = VizDoomRewardConfig.from_yaml(path)
            self.assertEqual(cfg.terminal_bonus, 50.0)

    def test_master_yaml_keys_match_dataclass(self):
        path = os.path.join(os.path.dirname(__file__), "..", "games", "vizdoom", "config", "reward_config.yaml")
        with open(path) as f:
            keys = set(yaml.safe_load(f))
        self.assertEqual(keys, set(VizDoomRewardConfig.__dataclass_fields__))


class TestVizDoomRewardCalculator(unittest.TestCase):
    def test_native_passthrough_and_scale(self):
        self.assertEqual(_calc().compute(None, None, False, 0.0, {"native_reward": 3.0}), 3.0)
        self.assertEqual(_calc(native_reward_scale=0.5).compute(None, None, False, 0.0, {"native_reward": 4.0}), 2.0)

    def test_clip_sign(self):
        c = _calc(clip_sign=True)
        self.assertEqual(c.compute(None, None, False, 0.0, {"native_reward": 101.0}), 1.0)
        self.assertEqual(c.compute(None, None, False, 0.0, {"native_reward": -5.0}), -1.0)
        self.assertEqual(c.compute(None, None, False, 0.0, {"native_reward": 0.0}), 0.0)

    def test_step_penalty(self):
        self.assertAlmostEqual(_calc(step_penalty=-0.1).compute(None, None, False, 0.0, {"native_reward": 1.0}), 0.9)

    def test_terminal_bonus_only_on_successful_finish(self):
        c = _calc(terminal_bonus=10.0, death_penalty=-20.0)
        self.assertEqual(c.compute(None, None, True, 1.0, {"native_reward": 0.0}), 10.0)
        self.assertEqual(c.compute(None, None, False, 1.0, {"native_reward": 0.0}), 0.0)
        # timed-out episode: no bonus
        self.assertEqual(c.compute(None, None, True, 1.0, {"native_reward": 0.0, "timed_out": True}), 0.0)

    def test_death_penalty(self):
        c = _calc(terminal_bonus=10.0, death_penalty=-20.0)
        self.assertEqual(c.compute(None, None, True, 1.0, {"native_reward": 0.0, "player_dead": True}), -20.0)

    def test_missing_native_reward_is_zero(self):
        self.assertEqual(_calc().compute(None, None, False, 0.0, {}), 0.0)


if __name__ == "__main__":
    unittest.main()
