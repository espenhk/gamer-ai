"""Reward configuration and calculator for the Gymnasium MuJoCo suite.

The environment's own reward (forward progress + healthy bonus - control cost)
is the primary signal.  The four knobs (native scale, per-step penalty, finish
bonus, crash penalty) live in :mod:`framework.gym_support` so every
Gymnasium-backed game shares them.  ``crash_penalty`` fires when the robot falls
(the env terminates as unhealthy); ``finish_bonus`` never fires (no goal state).
"""

from __future__ import annotations

import dataclasses

from framework.gym_support import GymRewardCalculator, GymRewardConfig


@dataclasses.dataclass
class GymMujocoRewardConfig(GymRewardConfig):
    """Reward hyperparameters for gym_mujoco (see ``games/gym_mujoco/README.md``)."""


class GymMujocoRewardCalculator(GymRewardCalculator):
    """Stateless reward shaper for gym_mujoco episodes."""
