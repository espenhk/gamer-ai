"""Rocket League action definitions.

Action space
------------
``Box([-1, -1, -1, -1, -1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1], shape=(8,))``

  [0] throttle  — forward/reverse throttle in [-1, 1]
  [1] steer     — left/right steering in [-1, 1]
  [2] pitch     — nose up/down in [-1, 1]
  [3] yaw       — left/right rotation (air only) in [-1, 1]
  [4] roll      — barrel-roll (air only) in [-1, 1]
  [5] jump      — jump button [0, 1]; thresholded at 0.5 → bool
  [6] boost     — boost button [0, 1]; thresholded at 0.5 → bool
  [7] handbrake — powerslide/handbrake button [0, 1]; thresholded at 0.5 → bool

Policy heads
------------
``hill_climbing`` / ``neural_net`` / ``genetic`` / ``cmaes`` give one value in
[-1, 1] on their first head and only values in [0, 1] on the others, so they
drive :data:`POLICY_HEADS`: throttle first, then a positive and a negative
head for each other signed control, then the three buttons.
:func:`decode_action` turns that into the eight-value action above.

DISCRETE_ACTIONS
----------------
A 21×8 array of common control combinations, as game actions.
``epsilon_greedy``, ``ucb_q``, ``neural_dqn`` and ``reinforce`` pick its rows,
written as policy heads (``DISCRETE_HEAD_ACTIONS``).
"""

from __future__ import annotations

import numpy as np

from framework.run_config import ProbeAction

# ---------------------------------------------------------------------------
# Continuous action bounds
# ---------------------------------------------------------------------------

ACTION_LOW = np.array([-1.0, -1.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0], dtype=np.float32)
ACTION_HIGH = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)

# ---------------------------------------------------------------------------
# Policy heads (what linear / MLP policies output)
# ---------------------------------------------------------------------------

POLICY_HEADS: list[str] = [
    "throttle",
    "steer_right",
    "steer_left",
    "pitch_up",
    "pitch_down",
    "yaw_right",
    "yaw_left",
    "roll_right",
    "roll_left",
    "jump",
    "boost",
    "handbrake",
]

#: Tag for saved weights: the heads and the discrete table above (issue #682) and
#: the observation of ``games.rocket_league.obs_builder`` (issue #690).
IO_ENCODING = "rocket_league-raw-obs"


def decode_action(action: np.ndarray) -> np.ndarray:
    """Turn :data:`POLICY_HEADS` outputs into the eight-value game action.

    Works on one action or a row per agent.  Eight-value input is already the
    game action and is returned unchanged.  Each signed control is its
    positive head minus its negative head (continuous with
    ``proportional_pedals``, else -1, 0 or 1); a button is down above 0.5.
    """
    action = np.asarray(action, dtype=np.float32)
    if action.shape[-1] == len(ACTION_LOW):
        return action
    if action.shape[-1] != len(POLICY_HEADS):
        raise ValueError(f"Rocket League action has {action.shape[-1]} values, expected 8 or {len(POLICY_HEADS)}")
    pairs = np.clip(action[..., 1:9], 0.0, 1.0)
    out = np.zeros((*action.shape[:-1], len(ACTION_LOW)), dtype=np.float32)
    out[..., 0] = np.clip(action[..., 0], -1.0, 1.0)
    out[..., 1:5] = pairs[..., 0::2] - pairs[..., 1::2]
    out[..., 5:8] = action[..., 9:12] > 0.5
    return out


# ---------------------------------------------------------------------------
# Discrete action set (for tabular / epsilon-greedy policies)
# ---------------------------------------------------------------------------
# Each row: [throttle, steer, pitch, yaw, roll, jump, boost, handbrake]

DISCRETE_ACTIONS = np.array(
    [
        # throttle -1 (reverse)
        [-1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  #  0: reverse + steer left
        [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  #  1: reverse + straight
        [-1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  #  2: reverse + steer right
        # throttle 0 (coast)
        [0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  #  3: coast + steer left
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  #  4: coast + straight (no-op)
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  #  5: coast + steer right
        # throttle +1 (full throttle)
        [1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  #  6: throttle + steer left
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  #  7: throttle + straight
        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  #  8: throttle + steer right
        # With boost
        [1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  #  9: boost + steer left
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # 10: boost + straight
        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # 11: boost + steer right
        # Jump (single frame)
        [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],  # 12: throttle + jump
        # Handbrake (powerslide)
        [1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # 13: throttle + left + handbrake
        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # 14: throttle + right + handbrake
        # Air control (new rows go last so that earlier indices keep their meaning)
        [1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # 15: pitch down
        [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # 16: pitch up
        [1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0],  # 17: yaw left
        [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # 18: yaw right
        [1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0],  # 19: roll left
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # 20: roll right
    ],
    dtype=np.float32,
)


def encode_action(action: np.ndarray) -> np.ndarray:
    """Inverse of :func:`decode_action` for game actions with buttons 0 or 1."""
    action = np.asarray(action, dtype=np.float32)
    out = np.zeros((*action.shape[:-1], len(POLICY_HEADS)), dtype=np.float32)
    out[..., 0] = action[..., 0]
    out[..., 1:9:2] = np.clip(action[..., 1:5], 0.0, None)
    out[..., 2:9:2] = np.clip(-action[..., 1:5], 0.0, None)
    out[..., 9:12] = action[..., 5:8]
    return out


#: :data:`DISCRETE_ACTIONS` as policy heads, so that every policy of this game
#: emits the same layout.
DISCRETE_HEAD_ACTIONS: np.ndarray = encode_action(DISCRETE_ACTIONS)

# ---------------------------------------------------------------------------
# Probe actions — fixed-action episodes for cold-start evaluation.
# ---------------------------------------------------------------------------

PROBE_ACTIONS: list[ProbeAction] = [
    ProbeAction(np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), "reverse"),
    ProbeAction(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), "coast"),
    ProbeAction(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), "throttle"),
    ProbeAction(np.array([1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), "throttle left"),
    ProbeAction(np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), "throttle right"),
    ProbeAction(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32), "boost straight"),
]

# Warmup action: full throttle straight, no boost/jump.
WARMUP_ACTION = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
