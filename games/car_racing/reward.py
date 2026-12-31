"""CarRacing reward configuration and calculator."""

from __future__ import annotations

import dataclasses
from typing import Any

import yaml

#: Gymnasium CarRacing-v3 charges ``self.reward -= 0.1`` on every step
#: (``CarRacing.step``), and a step that visits no new tile earns exactly that.
NATIVE_STEP_REWARD = -0.1

#: Episode length (steps at 50 per second) of the published CarRacing score.
STANDARD_EPISODE_STEPS = 1000


def episode_length_note(training_params: dict) -> str | None:
    """A warning when ``in_game_episode_s`` makes scores incomparable with published ones."""
    seconds = training_params.get("in_game_episode_s")
    if seconds is None or int(float(seconds) * 50) == STANDARD_EPISODE_STEPS:
        return None
    return (
        f"Episodes are {int(float(seconds) * 50)} steps, not the standard {STANDARD_EPISODE_STEPS} "
        "(in_game_episode_s: 20): these scores are not comparable with published ones or the 900 line."
    )


@dataclasses.dataclass
class CarRacingRewardConfig:
    """Reward hyperparameters for CarRacing training.

    CarRacing-v2 provides its own dense reward signal (tiles visited per step).
    This config adds optional shaping on top of the native reward.
    """

    native_reward_scale: float = 1.0
    step_penalty: float = -0.1
    finish_bonus: float = 100.0
    crash_threshold_m: float = 25.0
    off_track_patience_steps: int = 25

    @classmethod
    def from_yaml(cls, path: str) -> CarRacingRewardConfig:
        with open(path) as f:
            d = yaml.safe_load(f) or {}
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class CarRacingRewardCalculator:
    """Stateful reward calculator for CarRacing episodes."""

    def __init__(self, config: CarRacingRewardConfig) -> None:
        self._cfg = config

    def reset(self) -> None:
        pass

    def grass_step_reward(self) -> float:
        """Reward of a step that visits no new tile (e.g. idling on the grass)."""
        return float(self._cfg.native_reward_scale * NATIVE_STEP_REWARD + self._cfg.step_penalty)

    def compute(
        self,
        prev_state: Any,
        curr_state: Any,
        finished: bool,
        elapsed_s: float,
        info: dict,
    ) -> float:
        reward = self._cfg.native_reward_scale * info.get("native_reward", 0.0)
        reward += self._cfg.step_penalty
        if finished:
            reward += self._cfg.finish_bonus
        # Off-track termination: charge the time cost of the steps the episode no
        # longer runs, so a crash scores what idling on the grass to the step cap
        # would have (ending early is never the better-scoring choice).
        remaining = int(info.get("off_track_remaining_steps", 0))
        if remaining > 0:
            reward += remaining * self.grass_step_reward()
        return float(reward)
