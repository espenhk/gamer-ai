"""Atari action definitions.

Atari games expose a discrete action set of variable size (typically 4–18
depending on the title).  The largest valid set is the 18-action full
Atari space; per-game minimal sets are a subset of these indices.

The framework needs a fixed ``discrete_actions`` ndarray at adapter
build-time, before the env is created.  We use the full 18-action grid:
games with smaller legal sets clamp out-of-range indices to a NOOP in
``AtariEnv.step``.

Two kinds of policy drive the env, and the value alone cannot tell them apart
(``1.0`` is both row 1 and the top of [-1, 1]), so the env is told which kind
it has (issue #688):

* the policies in ``ROW_POLICY_TYPES`` emit a row of ``DISCRETE_ACTIONS``, which
  holds the action index itself;
* every other policy emits one value in [-1, 1], split into one equal-width bin
  per legal action of the game
  (:class:`framework.gym_support.GymActionCodec`).
"""

from __future__ import annotations

import numpy as np

#: Full Atari action space size (ALE base set).
N_ACTIONS_FULL: int = 18

#: One-dimensional discrete action grid, shape ``(N_ACTIONS_FULL, 1)``.
#: Each row holds the integer action index as a float so the array is
#: compatible with the framework's ``np.ndarray`` action contract.
DISCRETE_ACTIONS: np.ndarray = np.arange(N_ACTIONS_FULL, dtype=np.float32).reshape(-1, 1)

#: Policies whose action is a row of ``DISCRETE_ACTIONS``.
ROW_POLICY_TYPES: frozenset[str] = frozenset({"epsilon_greedy", "ucb_q", "neural_dqn", "reinforce", "qr_dqn"})

#: Tag for saved weights of the other policies: [-1, 1] action bins (issue #688).
#: Runs of ``ROW_POLICY_TYPES`` behave as before and stay untagged.
IO_ENCODING = "atari-action-bins"


def io_encoding_for(policy_type: str) -> str | None:
    """The tag saved weights of *policy_type* must carry (None: no tag needed)."""
    return None if policy_type in ROW_POLICY_TYPES else IO_ENCODING
