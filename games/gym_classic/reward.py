"""Reward configuration and calculator for the Gymnasium classic-control suite.

The environment's own reward is the primary signal.  The four knobs (native
scale, per-step penalty, finish bonus, crash penalty) live in
:mod:`framework.gym_support` so every Gymnasium-backed game shares them.
"""

from __future__ import annotations

import dataclasses

from framework.gym_support import GymRewardCalculator, GymRewardConfig


@dataclasses.dataclass
class GymClassicRewardConfig(GymRewardConfig):
    """Reward hyperparameters for gym_classic (see ``games/gym_classic/README.md``)."""


class GymClassicRewardCalculator(GymRewardCalculator):
    """Stateless reward shaper for gym_classic episodes."""
