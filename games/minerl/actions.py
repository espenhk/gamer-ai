"""MineRL discrete action definitions.

Nine discrete actions cover the primary navigation and gathering behaviours.
Policies drive them with one value in [-1, 1], split into nine equal-width
bins (:class:`framework.gym_support.GymActionCodec`, as for the Gymnasium
games); ``DISCRETE_ACTIONS`` holds the bin centres.  SB3 policies use the
env's ``Discrete(9)`` space and send the row index as an integer.
``games.minerl.env.MineRLEnv`` turns the row into a MineRL action dict.
"""

from __future__ import annotations

import numpy as np
from gymnasium import spaces

from framework.gym_support import GymActionCodec

#: Total number of discrete actions.
N_ACTIONS: int = 9

#: Maps a policy's value in [-1, 1] to a row index.
ACTION_CODEC = GymActionCodec(spaces.Discrete(N_ACTIONS))

#: Table for the tabular / DQN / REINFORCE policies: row ``i`` is the value
#: that decodes to action ``i``; shape (N_ACTIONS, 1), float32.
DISCRETE_ACTIONS: np.ndarray = ACTION_CODEC.discrete_actions

#: Tag for saved weights: raw observations, [-1, 1] action bins (issue #682).
IO_ENCODING = "minerl-bins-rawobs"

#: Human-readable labels for each action index (for debugging / analytics).
ACTION_LABELS: list[str] = [
    "noop",
    "forward",
    "forward+jump",
    "forward+attack",
    "attack",
    "left+forward",
    "right+forward",
    "back",
    "forward+sprint",
]

#: Per-action overrides applied on top of a no-op base dict.
#: Keys follow the MineRL action-space naming convention.
_ACTION_OVERRIDES: list[dict] = [
    {},  # 0: noop
    {"forward": 1},  # 1: forward
    {"forward": 1, "jump": 1},  # 2: forward+jump
    {"forward": 1, "attack": 1},  # 3: forward+attack
    {"attack": 1},  # 4: attack
    {"left": 1, "forward": 1},  # 5: left+forward
    {"right": 1, "forward": 1},  # 6: right+forward
    {"back": 1},  # 7: back
    {"forward": 1, "sprint": 1},  # 8: forward+sprint
]
