"""Score head: how a vector-output policy chooses among a game's N discrete actions.

``hill_climbing``, ``genetic``, ``cmaes``, ``neural_net`` and ``lstm`` normally
emit values that the game reads directly (a steering value, pedal switches, or
one value in [-1, 1] cut into action bins).  Their sums of weighted features are
often far outside [-1, 1], so on an action set of more than a few entries they
mostly reach only the first and last one.

A game asks for a score head instead by wrapping ``GameSpec.discrete_actions``
in :class:`ScoredActions`, one row per action it accepts.  The policy then has
one output per row and returns the row with the highest output, as
``cnn_discrete`` does.  ``GameSpec.head_names`` is not used by these policies in
that case; their heads are :func:`action_head_names`.  Policies that already pick
rows themselves (the Q-learning, DQN and REINFORCE ones) treat the table as any
other ``discrete_actions``.

Saved weights differ in shape between the two forms, so a game that switches
must also set a new ``GameSpec.io_encoding``.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class ScoredActions(np.ndarray):
    """A ``(N, D)`` action table that vector-output policies choose from by argmax."""

    def __new__(cls, table: Any) -> ScoredActions:
        arr = np.array(table, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 2:
            raise ValueError(f"ScoredActions needs an (N>=2, D) table, got shape {arr.shape}")
        return arr.view(cls)


def scored_table(discrete_actions: Any) -> np.ndarray | None:
    """The plain table to choose from if *discrete_actions* asks for a score head, else None."""
    return np.array(discrete_actions) if isinstance(discrete_actions, ScoredActions) else None


def action_head_names(actions: np.ndarray) -> list[str]:
    """``action_0`` ... ``action_<N-1>``: the head names of a score head."""
    return [f"action_{i}" for i in range(len(actions))]


def pick_action(actions: np.ndarray, scores: Any) -> np.ndarray:
    """A copy of the row of *actions* with the highest score (first one on a tie)."""
    return actions[int(np.argmax(scores))].copy()
