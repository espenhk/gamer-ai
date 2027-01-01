"""TORCS-specific action definitions.

DISCRETE_ACTIONS  — 25×3 array covering
                    {full brake, half brake, coast, half accel, full accel}
                    × {full right, half right, straight, half left, full left}
PROBE_ACTIONS     — fixed-action episodes for cold-start evaluation
WARMUP_ACTION     — full-throttle straight used during episode warmup steps

These mirror the TMNF action definitions but are kept separate so TORCS can
diverge if needed (e.g. different steering range, gear control).
"""

from __future__ import annotations

import numpy as np

from framework.run_config import ProbeAction

# ---------------------------------------------------------------------------
# Discrete action set for Q-table policies (EpsilonGreedy, UCBQ)
# ---------------------------------------------------------------------------
# Each row is a (3,) action: [steer, accel, brake]
# Steer values (+1 is left in TORCS): -1 (full right), -0.5 (half right),
#               0 (straight), 0.5 (half left), 1 (full left)
# Throttle states (accel, brake) mutually exclusive:
#   full brake (0, 1), half brake (0, 0.5), coast (0, 0),
#   half accel (0.5, 0), full accel (1, 0)

DISCRETE_ACTIONS = np.array(
    [
        # --- full brake (accel=0, brake=1) ---
        [-1.0, 0.0, 1.0],  #  0: full brake + full right
        [-0.5, 0.0, 1.0],  #  1: full brake + half right
        [0.0, 0.0, 1.0],  #  2: full brake + straight
        [0.5, 0.0, 1.0],  #  3: full brake + half left
        [1.0, 0.0, 1.0],  #  4: full brake + full left
        # --- half brake (accel=0, brake=0.5) ---
        [-1.0, 0.0, 0.5],  #  5: half brake + full right
        [-0.5, 0.0, 0.5],  #  6: half brake + half right
        [0.0, 0.0, 0.5],  #  7: half brake + straight
        [0.5, 0.0, 0.5],  #  8: half brake + half left
        [1.0, 0.0, 0.5],  #  9: half brake + full left
        # --- coast (accel=0, brake=0) ---
        [-1.0, 0.0, 0.0],  # 10: coast + full right
        [-0.5, 0.0, 0.0],  # 11: coast + half right
        [0.0, 0.0, 0.0],  # 12: coast + straight
        [0.5, 0.0, 0.0],  # 13: coast + half left
        [1.0, 0.0, 0.0],  # 14: coast + full left
        # --- half accel (accel=0.5, brake=0) ---
        [-1.0, 0.5, 0.0],  # 15: half accel + full right
        [-0.5, 0.5, 0.0],  # 16: half accel + half right
        [0.0, 0.5, 0.0],  # 17: half accel + straight
        [0.5, 0.5, 0.0],  # 18: half accel + half left
        [1.0, 0.5, 0.0],  # 19: half accel + full left
        # --- full accel (accel=1, brake=0) ---
        [-1.0, 1.0, 0.0],  # 20: full accel + full right
        [-0.5, 1.0, 0.0],  # 21: full accel + half right
        [0.0, 1.0, 0.0],  # 22: full accel + straight
        [0.5, 1.0, 0.0],  # 23: full accel + half left
        [1.0, 1.0, 0.0],  # 24: full accel + full left
    ],
    dtype=np.float32,
)


# ---------------------------------------------------------------------------
# Probe actions — fixed action vectors for cold-start evaluation.
# Each entry is (action_array, description_string).
# ---------------------------------------------------------------------------

PROBE_ACTIONS: list[ProbeAction] = [
    ProbeAction(np.array([-1.0, 0.0, 1.0], dtype=np.float32), "brake right"),
    ProbeAction(np.array([0.0, 0.0, 1.0], dtype=np.float32), "brake"),
    ProbeAction(np.array([1.0, 0.0, 1.0], dtype=np.float32), "brake left"),
    ProbeAction(np.array([-1.0, 1.0, 0.0], dtype=np.float32), "accel right"),
    ProbeAction(np.array([0.0, 1.0, 0.0], dtype=np.float32), "accel"),
    ProbeAction(np.array([1.0, 1.0, 0.0], dtype=np.float32), "accel left"),
]

# Forced action used during episode warmup (first N steps): full throttle, straight.
WARMUP_ACTION = np.array([0.0, 1.0, 0.0], dtype=np.float32)
