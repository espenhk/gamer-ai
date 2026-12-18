"""ViZDoom reward configuration and calculator.

ViZDoom scenarios report a native per-step reward (the scenario's own
shaping, e.g. ``basic``: +101 kill, −5 per shot, −1 per living tic).  Knobs:

* ``native_reward_scale`` — multiplier on the native per-step reward.
* ``clip_sign`` — clip the scaled native reward to ``{-1, 0, 1}``.
* ``step_penalty`` — flat per-env-step cost.
* ``terminal_bonus`` — one-time bonus when the scenario ends the episode
  while the player is alive and the step budget is not exhausted (success).
* ``death_penalty`` — one-time penalty when the player dies.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import yaml


@dataclasses.dataclass
class VizDoomRewardConfig:
    """Reward hyperparameters for ViZDoom training."""

    native_reward_scale: float = 1.0
    clip_sign: bool = False
    step_penalty: float = 0.0
    terminal_bonus: float = 0.0
    death_penalty: float = 0.0

    @classmethod
    def from_yaml(cls, path: str) -> "VizDoomRewardConfig":
        with open(path) as f:
            d = yaml.safe_load(f) or {}
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class VizDoomRewardCalculator:
    """Stateless reward shaper for ViZDoom episodes.

    Reads ``native_reward`` (float), ``player_dead`` and ``timed_out`` (bool)
    from the step *info* dict; *finished* means the scenario ended the episode.
    """

    def __init__(self, config: VizDoomRewardConfig) -> None:
        self._cfg = config

    def reset(self) -> None:
        pass

    def compute(
        self,
        prev_state: Any,
        curr_state: Any,
        finished: bool,
        elapsed_s: float,
        info: dict,
    ) -> float:
        native = float(info.get("native_reward", 0.0)) * self._cfg.native_reward_scale
        if self._cfg.clip_sign and native != 0.0:
            native = float(np.sign(native))
        reward = native + self._cfg.step_penalty
        if finished:
            if info.get("player_dead", False):
                reward += self._cfg.death_penalty
            elif not info.get("timed_out", False):
                reward += self._cfg.terminal_bonus
        return float(reward)
