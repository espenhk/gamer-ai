"""Tests for gym_mujoco reward config + calculator and the shipped master YAML."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from games.gym_mujoco.reward import GymMujocoRewardCalculator, GymMujocoRewardConfig

_MASTER = Path(__file__).resolve().parents[1] / "games/gym_mujoco/config/reward_config.yaml"


def test_defaults_are_pure_native_reward():
    cfg = GymMujocoRewardConfig()
    assert (cfg.native_reward_scale, cfg.step_penalty, cfg.finish_bonus, cfg.crash_penalty) == (1.0, 0.0, 0.0, 0.0)


def test_master_yaml_covers_every_field_and_matches_defaults():
    cfg = GymMujocoRewardConfig.from_yaml(str(_MASTER))
    assert cfg == GymMujocoRewardConfig()
    import yaml

    keys = set(yaml.safe_load(_MASTER.read_text()))
    assert keys == {f.name for f in dataclasses.fields(GymMujocoRewardConfig)}


def test_unknown_key_in_yaml_is_rejected(tmp_path):
    p = tmp_path / "reward_config.yaml"
    p.write_text("native_reward_scale: 1.0\nnot_a_knob: 3\n")
    with pytest.raises(ValueError, match="not_a_knob"):
        GymMujocoRewardConfig.from_yaml(str(p))


def test_native_scale_and_step_penalty():
    calc = GymMujocoRewardCalculator(GymMujocoRewardConfig(native_reward_scale=0.1, step_penalty=-0.5))
    assert calc.compute(None, None, False, 0.0, {"native_reward": 10.0}) == pytest.approx(0.5)


def test_finish_bonus_only_when_finished():
    calc = GymMujocoRewardCalculator(GymMujocoRewardConfig(finish_bonus=100.0))
    assert calc.compute(None, None, True, 0.0, {"native_reward": -1.0}) == pytest.approx(99.0)
    assert calc.compute(None, None, False, 0.0, {"native_reward": -1.0}) == pytest.approx(-1.0)


def test_crash_penalty_keyed_on_termination_reason():
    calc = GymMujocoRewardCalculator(GymMujocoRewardConfig(crash_penalty=-50.0))
    assert calc.compute(None, None, False, 0.0, {"native_reward": 1.0, "termination_reason": "crash"}) == -49.0
    assert calc.compute(None, None, False, 0.0, {"native_reward": 1.0, "termination_reason": "timeout"}) == 1.0


def test_missing_native_reward_counts_as_zero():
    assert GymMujocoRewardCalculator(GymMujocoRewardConfig()).compute(None, None, False, 0.0, {}) == 0.0
